# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This class has start and reset methods to capture the state of the hostengine
# modules that are loaded so they can be restored to the state set by
# decorators amortized over multiple tests after every test run.
#

import dcgm_agent
import dcgm_agent_internal
import dcgm_structs
import fast_run_utils
import logger
import threading

# Manage Field Policy states across hostengine handle disconnects.
#


class FieldPolicy:
    class Manager(fast_run_utils.StateManager):
        def __init__(self):
            self.policies = {}
            self.policyLock = threading.RLock()  # lock for above

        def Add(self, fieldId, policyId):
            with self.policyLock:
                self.policies[fieldId] = policyId
                logger.debug(f"FieldPolicy added ({fieldId}, {policyId})")

        def AddMany(self, policies):
            with self.policyLock:
                for policy in policies:
                    self.policies[policy.fieldId] = policy.policyId
                    logger.debug(
                        f"FieldPolicy added ({policy.fieldId}, {policy.policyId})")

        def Del(self, handle, fieldId):
            with self.policyLock:
                if fieldId not in self.policies:
                    policyId = None
                else:
                    policyId = self.policies[fieldId]
                    del self.policies[fieldId]

            if policyId is None:
                logger.debug(
                    f"FieldPolicy did not find ({fieldId}, {policyId})")
                return dcgm_structs.DCGM_ST_OK
            else:
                logger.debug(f"FieldPolicy deleted ({fieldId}, {policyId})")
                return dcgm_agent.dcgmPolicyDelete(handle,
                                                   fieldId,
                                                   policyId
                                                   )

        def clear(self):
            with self.policyLock:
                self.policies = {}

            logger.debug("FieldPolicy clear")

        def reset(self, kwargs, itemKwargs):
            logger.debug("FieldPolicy reset")

            with self.policyLock:
                self.policies = {}

            handle = kwargs['handle']

            try:
                dcgm_agent.dcgmPolicyDelete(handle, deleteAll=True)
            except dcgm_structs.DCGMError_ModuleNotLoaded:
                # In case policy module was never used.
                pass

            logger.debug(f"FieldPolicy reset {handle} exit")

        def start(self, kwargs, itemKwargs):
            logger.debug("FieldPolicy start")

            handle = kwargs['handle']

            # We have to get the list of loaded modules because
            # dcgmPolicyDelete might load the Policy module, and we'd
            # have to reset that, so we invert it.
            moduleMask = dcgm_agent_internal.dcgmMarkModulesReloadable(
                handle, 0)
            moduleMask = (~moduleMask) & 0xFFFFFFFF

            try:
                self.reset(kwargs, itemKwargs)
            finally:
                # Reset loaded modules list.
                dcgm_agent_internal.dcgmMarkModulesReloadable(
                    handle, moduleMask)

            logger.debug(f"FieldPolicy start {handle} exit")

    manager = Manager()

    def __init__(self,
                 handle,
                 fieldId,
                 threshold,
                 name,
                 policyOperator,
                 entities=None,
                 channelMask=dcgm_structs.DCGM_POLICY_CHANNEL_CALLBACK,
                 enabled=1,
                 rateLimitSec=0,
                 kwargs=[]):

        self.handle = handle
        self.fieldId = fieldId
        self.policyId = None

        logger.debug(f"FieldPolicy create {fieldId}")

        # This can race, so we try/catch on a
        # dcgm_structs.DCGMError_DuplicateKey
        try:
            self.policyId = dcgm_agent.dcgmPolicyCreate(self.handle,
                                                        self.fieldId,
                                                        name,
                                                        threshold,
                                                        policyOperator,
                                                        entities,
                                                        channelMask,
                                                        enabled,
                                                        rateLimitSec)
        except dcgm_structs.DCGMError_DuplicateKey:
            self.policyId = None
            return

        self.GetManager().Add(self.fieldId, self.policyId)

    def FieldId(self):
        return self.fieldId

    def PolicyId(self):
        return self.policyId

    @classmethod
    def GetManager(cls):
        return cls.manager

    def Modify(self, policy):
        return dcgm_agent.dcgmPolicyModify(self.handle, policy)

    def Delete(self, deleteAll=False):
        if deleteAll:
            ret = dcgm_structs.DCGM_ST_OK
            self.__class__.manager.reset({'handle': self.handle}, {})
        else:
            ret = self.__class__.manager.Del(self.handle, self.fieldId)

        self.policyId = None

        return ret

    def Enable(self):
        return dcgm_agent.dcgmPolicyEnable(self.handle,
                                           self.fieldId,
                                           self.policyId
                                           )

    def Disable(self):
        return dcgm_agent.dcgmPolicyDisable(self.handle,
                                            self.fieldId,
                                            self.policyId
                                            )

    def GetOne(self):
        return dcgm_agent.dcgmPolicyGetOne(self.handle,
                                           self.fieldId,
                                           self.policyId
                                           )

    @classmethod
    def GetAll(cls, handle, maxPolicies=dcgm_structs.DCGM_POLICY_MAX_POLICIES):
        return dcgm_agent.dcgmPolicyGetAll(handle, maxPolicies)

    @classmethod
    def Import(cls, handle, path):
        ret = dcgm_agent.dcgmPolicyImport(handle, path)
        policies = cls.GetAll(handle)

        # Ensure they are reflected locally.

        manager = cls.GetManager()
        manager.clear()
        manager.AddMany(policies)

        # We return a tuple to avoid having to call GetAll after this just to
        # get the policies imported, since we had to do that anyway to load them
        # in the local cache.
        return (ret, policies)

    def GetViolations(self,
                      sinceTimestamp=0,
                      maxViolations=dcgm_structs.DCGM_POLICY_MAX_VIOLATIONS
                      ):
        return dcgm_agent.dcgmPolicyGetViolations(self.handle,
                                                  sinceTimestamp,
                                                  maxViolations
                                                  )

    def Register_v3(self, callback, userData):
        return dcgm_agent.dcgmPolicyRegister_v3(self.handle,
                                                self.fieldId,
                                                self.policyId,
                                                callback,
                                                userData
                                                )

    def Unregister_v3(self):
        return dcgm_agent.dcgmPolicyUnregister_v3(self.handle,
                                                  self.fieldId,
                                                  self.policyId
                                                  )

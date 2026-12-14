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
import dcgm_structs
import fast_run_utils
import logger
import threading

# Manage deprecated Group Policy states across hostengine handle disconnects.
#


class GroupPolicy:
    class Manager(fast_run_utils.StateManager):
        class Record:
            def __init__(self, policyArray, dirty=False):
                self.policyArray = policyArray
                self.dirty = dirty

            def PolicyArray(self):
                return self.policyArray

            def MarkDirty(self):
                self.dirty = True

            def IsDirty(self):
                return self.dirty

        def __init__(self):
            self.policies = {}
            self.policyLock = threading.RLock()  # lock for above

        def Add(self, groupId, policyArray):
            with self.policyLock:
                if groupId not in self.policies:
                    self.policies[groupId] = self.Record(policyArray)
                    logger.debug(f"GroupPolicy added {groupId}")
                else:
                    logger.debug(f"GroupPolicy found {groupId}")

        def MarkDirty(self, groupId):
            with self.policyLock:
                if groupId in self.policies:
                    self.policies[groupId].MarkDirty()
                    logger.debug(f"GroupPolicy marked {groupId} dirty")
                else:
                    logger.debug(f"GroupPolicy did not mark {groupId} dirty")

        def Del(self, handle, groupId):
            policy = None

            with self.policyLock:
                if groupId in self.policies:
                    policy = self.policies[groupId]
                else:
                    logger.debug(f"GroupPolicy did not delete {groupId}")

            if policy is not None and policy.IsDirty():
                logger.debug(f"GroupPolicy {groupId} was dirty")

                statusHandle = None

                ret = dcgm_agent.dcgmPolicySet(handle,
                                               groupId,
                                               policy.PolicyArray(),
                                               statusHandle
                                               )

                if ret == dcgm_structs.DCGM_ST_OK:
                    with self.policyLock:
                        del self.policies[groupId]

                    logger.debug(f"GroupPolicy deleted {groupId}")

            else:
                logger.debug(f"GroupPolicy {groupId} was not dirty")

        def clear(self):
            with self.policyLock:
                self.policies = {}

        def start(self, kwargs, itemKwargs):
            pass

        def reset(self, kwargs, itemKwargs):
            handle = kwargs['handle']

            for groupId in list(self.policies.keys()):
                self.Del(handle, groupId)

    manager = Manager()

    def __init__(self,
                 handle,
                 groupId,
                 count=dcgm_structs.DCGM_POLICY_MAX_POLICIES,
                 statusHandle=0
                 ):

        # We could look into cls.policies for a cached version, but as this
        # is supposed to wrap hostengine calls, we don't want to short-circuit
        # that process.

        self.handle = handle
        self.groupId = groupId

        self.policyArray = dcgm_agent.dcgmPolicyGet(handle,
                                                    groupId,
                                                    count,
                                                    statusHandle
                                                    )

        self.__class__.manager.Add(groupId, self.policyArray)

    def __del__(self):
        self.__class__.manager.Del(self.handle, self.groupId)

    def GroupId(self):
        return self.groupId

    def PolicyArray(self):
        return self.policyArray

    @classmethod
    def GetManager(cls):
        return cls.manager

    @classmethod
    def Get(cls, handle, groupId, count, statusHandle):
        return GroupPolicy(handle, groupId, count, statusHandle)

    def Set(self, policy, statusHandle):
        # We can't set a policy without getting it first, so a clean copy
        # will be cached. We'd have to get it anyway to have a clean copy
        # to restore, so this forces the process to be visible in the caller
        # rather than hiding it.
        self.__class__.manager.MarkDirty(self.groupId)

        return dcgm_agent.dcgmPolicySet(self.handle,
                                        self.groupId,
                                        policy,
                                        statusHandle
                                        )

    def Register_v2(self, condition, callback, userData):
        return dcgm_agent.dcgmPolicyRegister_v2(self.handle,
                                                self.groupId,
                                                condition,
                                                callback,
                                                userData
                                                )

    def Unregister_v2(self, condition):
        return dcgm_agent.dcgmPolicyUnregister_v2(self.handle,
                                                  self.groupId,
                                                  condition
                                                  )

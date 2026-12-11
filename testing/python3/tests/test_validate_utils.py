# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
'''
Tests written for test_utils.py
'''
import dcgm_agent_internal
import dcgm_fields
import dcgm_structs
import errno
import types
from unittest import mock

import test_utils
import utils


# NO HARDWARE

@test_utils.run_with_standalone_host_engine()
def test_utils_run_with_standalone_host_engine(handle):
    '''
    Sanity test for running with a standalone host engine
    '''
    assert (handle.value != dcgm_agent_internal.DCGM_EMBEDDED_HANDLE.value), \
        "Expected a handle different from the embedded one %s" % \
        hex(dcgm_agent_internal.DCGM_EMBEDDED_HANDLE.value)


# NO HARDWARE

def test_utils_wait_for_pid_to_die_propagates_probe_error():
    with mock.patch("utils.os.kill", side_effect=OSError(errno.EPERM, "Operation not permitted")):
        try:
            utils.wait_for_pid_to_die(1, timeout=0)
        except OSError as error:
            assert error.errno == errno.EPERM
        else:
            assert False, "Expected wait_for_pid_to_die to propagate EPERM"


GPU = dcgm_fields.DCGM_FE_GPU
SWITCH = dcgm_fields.DCGM_FE_SWITCH


def _fake_nvlink_states(states, switchStates=None):
    '''
    Returns the mock patches that make the calls that read and set the NvLink
    link states use states, a {gpuId: [link state of each link]}, and
    switchStates, the same for NvSwitches, and the list of
    (entityGroupId, entityId, linkId, state) that were set.
    '''
    sets = []
    switchStates = {} if switchStates is None else switchStates

    def asEntities(entityStates):
        return [types.SimpleNamespace(entityId=entityId, linkState=list(links))
                for entityId, links in entityStates.items()]

    def getStatus(handle):
        return types.SimpleNamespace(
            numGpus=len(states), gpus=asEntities(states),
            numNvSwitches=len(switchStates), nvSwitches=asEntities(switchStates))

    def setState(handle, entityGroupId, entityId, linkId, state):
        sets.append((entityGroupId, entityId, linkId, state))
        entityStates = states if entityGroupId == dcgm_fields.DCGM_FE_GPU else switchStates
        entityStates[entityId][linkId] = state

    return (mock.patch("dcgm_agent.dcgmGetNvLinkLinkStatus", getStatus),
            mock.patch(
                "dcgm_agent_internal.dcgmSetEntityNvLinkLinkState", setState),
            sets)


# NO HARDWARE

def test_utils_nvlink_state_manager_restores_the_links_a_test_changed_to_their_initial_states():
    up = dcgm_structs.DcgmNvLinkLinkStateUp
    down = dcgm_structs.DcgmNvLinkLinkStateDown
    notSupported = dcgm_structs.DcgmNvLinkLinkStateNotSupported
    states = {1: [up, notSupported, up], 2: [up, up, up]}
    kwargs = {'handle': 7}
    manager = test_utils.RunNvLinkState()
    getPatch, setPatch, sets = _fake_nvlink_states(states)

    with getPatch, setPatch:
        manager.start(kwargs, {})
        states[1][0] = down
        states[1][2] = notSupported
        states[2][1] = down
        manager.reset(kwargs, {})

        assert sorted(sets) == [(GPU, 1, 0, up), (GPU, 1, 2, up), (GPU, 2, 1, up)], \
            "Expected only the 3 links that changed to be set back, got %s" % sets
        assert states == {1: [up, notSupported, up], 2: [up, up, up]}, \
            "Expected the initial states, got %s" % states

        del sets[:]
        manager.reset(kwargs, {})
        assert sets == [], \
            "Expected nothing to be set when no link changed, got %s" % sets


# NO HARDWARE

def test_utils_nvlink_state_manager_ignores_gpus_that_are_gone_and_works_without_a_handle():
    up = dcgm_structs.DcgmNvLinkLinkStateUp
    down = dcgm_structs.DcgmNvLinkLinkStateDown
    states = {1: [up], 2: [up]}
    manager = test_utils.RunNvLinkState()
    getPatch, setPatch, sets = _fake_nvlink_states(states)

    with getPatch, setPatch:
        manager.start({'handle': 7}, {})
        del states[2]
        states[1][0] = down
        manager.reset({'handle': 7}, {})
        assert sets == [(GPU, 1, 0, up)], \
            "Expected only the GPU that is still there to be restored, got %s" % sets

        del sets[:]
        manager.start({}, {})
        manager.reset({}, {})
        assert sets == [], "Expected a reset without a handle to do nothing, got %s" % sets


# NO HARDWARE

def test_utils_nvlink_state_manager_restores_the_nvswitch_links_a_test_changed():
    up = dcgm_structs.DcgmNvLinkLinkStateUp
    down = dcgm_structs.DcgmNvLinkLinkStateDown
    states = {1: [up]}
    switchStates = {0: [up, up], 1: [up, down]}
    kwargs = {'handle': 7}
    manager = test_utils.RunNvLinkState()
    getPatch, setPatch, sets = _fake_nvlink_states(states, switchStates)

    with getPatch, setPatch:
        manager.start(kwargs, {})
        switchStates[0][1] = down
        switchStates[1][1] = up
        del switchStates[1]
        manager.reset(kwargs, {})

        assert sets == [(SWITCH, 0, 1, up)], \
            "Expected only the NvSwitch link that is still there to be set back, got %s" % sets
        assert switchStates == {0: [up, up]}, \
            "Expected the initial NvSwitch states, got %s" % switchStates

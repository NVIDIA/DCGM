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
from dcgm_json import DcgmJson
import dcgm_agent
import dcgm_structs
import test_utils
import json


def helper_test_dcgm_json(handle):
    valid_json = False
    obj = DcgmJson()
    obj.SetHandle(handle)
    return_list = obj.CreateJson()
    obj.Shutdown()

    # we parse every element of list return_list to check that json
    # it contains are valid.
    assert return_list is not None, "Nothing was returned from CreateJson()"

    for x in return_list:
        if x is not None:
            try:
                json.loads(x)  # If json loads fine, it is valid
                valid_json = True
            except ValueError as ex:
                # Exception in loading the json.We exit.
                valid_json = False
                print(('Invalid json: %s' % ex))
                break
        else:
            valid_json = False
            break

    assert valid_json, "Json parsing error. Received incorrect json."


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgm_json_standalone(handle, gpuIds):
    helper_test_dcgm_json(handle)


def helper_dcgm_chip_architecture(handle, gpuIds):
    for gpuId in gpuIds:
        chip_architecture = dcgm_agent.dcgmGetGpuChipArchitecture(
            handle, gpuId)
        assert chip_architecture != dcgm_structs.DCGM_CHIP_ARCH_UNKNOWN, \
            f"GPU {gpuId} returned unknown chip architecture"


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgm_chip_architecture(handle, gpuIds):
    helper_dcgm_chip_architecture(handle, gpuIds)


def test_dcgm_json_encoder_nested_arrays():
    """
    DcgmJSONEncoder must serialize ctypes arrays nested at any depth,
    whether they hold structures or plain values (GitHub issue #107).
    """
    info = dcgm_structs.c_dcgmJobInfo_v3()
    info.version = dcgm_structs.dcgmJobInfo_version3
    info.numGpus = 1
    info.gpus[0].gpuId = 3
    info.gpus[0].smUtilization.average = 42
    info.gpus[0].numXidCriticalErrors = 2
    info.gpus[0].xidCriticalErrorsTs[0] = 1111
    info.gpus[0].xidCriticalErrorsTs[1] = 2222
    info.gpus[0].numComputePids = 1
    info.gpus[0].computePids[0].pid = 4321
    info.gpus[0].systems[1].health = 20

    decoded = json.loads(json.dumps(info, cls=dcgm_structs.DcgmJSONEncoder))

    gpu = decoded['gpus'][0]
    assert len(decoded['gpus']) == dcgm_structs.DCGM_MAX_NUM_DEVICES
    assert gpu['gpuId'] == 3
    assert gpu['smUtilization']['average'] == 42
    assert gpu['xidCriticalErrorsTs'][:2] == [1111, 2222]
    assert len(gpu['xidCriticalErrorsTs']) == 10
    assert gpu['computePids'][0]['pid'] == 4321
    assert gpu['systems'][1]['health'] == 20

    # Character arrays inside an array of structures decode to strings.
    errors = (dcgm_structs.c_dcgmDiagErrorDetail_t * 2)()
    errors[1].msg = b"nested message"
    errors[1].code = 5
    decodedErrors = json.loads(json.dumps(
        errors, cls=dcgm_structs.DcgmJSONEncoder))
    assert decodedErrors[1] == {'msg': "nested message", 'code': 5}

    # A bare array of plain values at the root level must also serialize.
    timestamps = (dcgm_structs.c_int64 * 3)(7, 8, 9)
    assert json.loads(json.dumps(
        timestamps, cls=dcgm_structs.DcgmJSONEncoder)) == [7, 8, 9]

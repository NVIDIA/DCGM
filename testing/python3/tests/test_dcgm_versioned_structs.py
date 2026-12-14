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
##
# APIs that use a versioned structure from dcgm_agent.py:

# dcgmConfigGet
# dcgmConfigSet
# dcgmConnect_v2
# dcgmFieldGroupGetAll - Bug found
# dcgmFieldGroupGetInfo
# dcgmGetDeviceAttributes
# dcgmGetPidInfo - Bug found
# dcgmGroupGetInfo
# dcgmHealthCheck
# dcgmHealthGetSupportedSystems
# dcgmHealthSet_v3
# dcgmIntrospectGetHostengineCpuUtilization
# dcgmIntrospectGetHostengineMemoryUsage
# dcgmJobGetStats
# dcgmPolicyGet
# dcgmRunDiagnostic

# APIs that use a versioned structure from dcgm_agent_internal:

# vtDcgmGetVgpuDeviceAttributes
# dcgmGetVgpuInstanceAttributes
# dcgmVgpuConfigGet
# dcgmVgpuConfigSet
##

# If a new API that uses a versioned structure is added, the corresponding
# test should be added in this file

import apps
import logger
import test_utils
import dcgm_agent
import dcgm_agent_internal
import pydcgm
import dcgm_structs
import dcgm_fields
from ctypes import *
from dcgm_structs import dcgmExceptionClass

# Provides access to functions from dcgm_agent_internal
dcgmFP = dcgm_structs._dcgmGetFunctionPointer


def vtDcgmConnect_v2(ip_address, connectParams, versionTest):
    connectParams = dcgm_structs.c_dcgmConnectV2Params_v1()
    connectParams.version = dcgm_structs.make_dcgm_version(connectParams, 1)
    logger.debug("Structure version: %d" % connectParams.version)
    connectParams.version = versionTest
    dcgm_handle = c_void_p()
    fn = dcgmFP("dcgmConnect_v2")
    ret = fn(ip_address, byref(connectParams), byref(dcgm_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return dcgm_handle


def helper_dcgm_connect_validate(handle, gpuIds):
    """
    Validates structure version
    """
    fieldGroupFieldIds = [dcgm_fields.DCGM_FI_DEV_GPU_TEMP_CELSIUS, ]
    connectParams = dcgm_structs.c_dcgmConnectV2Params_v1()
    connectParams.persistAfterDisconnect = 0

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmConnect_v2(test_utils.hostengine_address('localhost'),
                               connectParams, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmConnect_v2(test_utils.hostengine_address('localhost'),
                               connectParams, versionTest)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgm_connect_validate(handle, gpuIds):
    helper_dcgm_connect_validate(handle, gpuIds)


def vtDcgmGetDeviceAttributes(dcgm_handle, gpuId, versionTest):
    fn = dcgmFP("dcgmGetDeviceAttributes")
    device_values = dcgm_structs.c_dcgmDeviceAttributes_deprecated_v1()
    device_values.version = dcgm_structs.make_dcgm_version(device_values, 1)
    logger.debug("Structure version: %d" % device_values.version)

    device_values.version = versionTest
    ret = fn(dcgm_handle, c_int(gpuId), byref(device_values))
    dcgm_structs._dcgmCheckReturn(ret)
    return device_values


def helper_dcgm_get_device_attributes_validate(handle, gpuIds):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetEmptyGroup("test1")
    # Add first GPU to the group
    groupObj.AddGpu(gpuIds[0])
    gpuIds = groupObj.GetGpuIds()  # Only reference GPUs we are testing against

    # Make sure the device attributes and config fields have updated
    systemObj.UpdateAllFields(1)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmGetDeviceAttributes(handle, gpuIds[0], versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random invalid version
        ret = vtDcgmGetDeviceAttributes(handle, gpuIds[0], versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_as_root()
def test_dcgm_get_device_attributes_validate(handle, gpuIds):
    helper_dcgm_get_device_attributes_validate(handle, gpuIds)


def vtDcgmGroupGetInfo(dcgm_handle, group_id, versionTest):
    fn = dcgmFP("dcgmGroupGetInfo")
    device_values = dcgm_structs.c_dcgmGroupInfo_v3()
    device_values.version = dcgm_structs.make_dcgm_version(device_values, 3)
    logger.debug("Structure version: %d" % device_values.version)

    device_values.version = versionTest
    ret = fn(dcgm_handle, group_id, byref(device_values))
    dcgm_structs._dcgmCheckReturn(ret)
    return device_values


def helper_dcgm_group_get_info_validate(handle):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmGroupGetInfo(handle, groupId, versionTest)
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmGroupGetInfo(handle, groupId, versionTest)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_group_get_info_validate(handle):
    helper_dcgm_group_get_info_validate(handle)


def vtDcgmFieldGroupGetInfo(dcgm_handle, fieldGroupId, versionTest):

    c_fieldGroupInfo = dcgm_structs.c_dcgmFieldGroupInfo_v1()
    c_fieldGroupInfo.version = dcgm_structs.make_dcgm_version(
        c_fieldGroupInfo, 1)
    logger.debug("Structure version: %d" % c_fieldGroupInfo.version)

    c_fieldGroupInfo.version = versionTest
    c_fieldGroupInfo.fieldGroupId = fieldGroupId
    fn = dcgmFP("dcgmFieldGroupGetInfo")
    ret = fn(dcgm_handle, byref(c_fieldGroupInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_fieldGroupInfo


def helper_dcgm_field_group_get_info_validate(handle):
    """
    Validates structure version
    """
    fieldIds = [dcgm_fields.DCGM_FI_SYSTEM_DRIVER_VERSION,
                dcgm_fields.DCGM_FI_DEV_GPU_NAME, dcgm_fields.DCGM_FI_DEV_GPU_BRAND]
    handle = pydcgm.DcgmHandle(handle)
    fieldGroup = pydcgm.DcgmFieldGroup(handle, "mygroup", fieldIds)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmFieldGroupGetInfo(
            handle.handle, fieldGroup.fieldGroupId, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmFieldGroupGetInfo(
            handle.handle, fieldGroup.fieldGroupId, versionTest)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_field_group_get_info_validate(handle):
    helper_dcgm_field_group_get_info_validate(handle)


def vtDcgmFieldGroupGetAll(dcgm_handle, versionTest):
    c_allGroupInfo = dcgm_structs.c_dcgmAllFieldGroup_v1()
    c_allGroupInfo.version = dcgm_structs.make_dcgm_version(c_allGroupInfo, 1)
    logger.debug("Structure version: %d" % c_allGroupInfo.version)

    c_allGroupInfo.version = versionTest
    fn = dcgmFP("dcgmFieldGroupGetAll")
    ret = fn(dcgm_handle, byref(c_allGroupInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_allGroupInfo


def helper_dcgm_field_group_get_all_validate(handle):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuIdList = systemObj.discovery.GetAllGpuIds()
    assert len(
        gpuIdList) >= 0, "Not able to find devices on the node for embedded case"

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        vtDcgmFieldGroupGetAll(handle, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        vtDcgmFieldGroupGetAll(handle, versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_nvml()
def test_dcgm_field_group_get_all_validate(handle):
    helper_dcgm_field_group_get_all_validate(handle)


def vtDcgmConfigSet(
        dcgm_handle,
        group_id,
        configToSet,
        status_handle,
        versionTest):
    fn = dcgmFP("dcgmConfigSet")
    config_values = dcgm_structs.c_dcgmDeviceConfig_v2()
    config_values.version = dcgm_structs.make_dcgm_version(config_values, 2)
    logger.debug("Structure version: %d" % config_values.version)
    configToSet.version = versionTest
    ret = fn(dcgm_handle, group_id, byref(configToSet), status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


def helper_dcgm_config_set_validate(handle):
    """
    Validates structure version
    """

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")
    status_handle = dcgm_agent.dcgmStatusCreate()
    config_values = dcgm_structs.c_dcgmDeviceConfig_v2()

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmConfigSet(handle, groupId, config_values,
                              status_handle, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random invalid version
        ret = vtDcgmConfigSet(handle, groupId, config_values,
                              status_handle, versionTest)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_config_set_validate(handle):
    helper_dcgm_config_set_validate(handle)


def vtDcgmConfigGet(
        dcgm_handle,
        group_id,
        reqCfgType,
        count,
        status_handle,
        versionTest):
    fn = dcgmFP("dcgmConfigGet")

    config_values_array = count * dcgm_structs.c_dcgmDeviceConfig_v2
    c_config_values = config_values_array()

    for index in range(0, count):
        c_config_values[index].version = versionTest

    ret = fn(dcgm_handle, group_id, reqCfgType,
             count, c_config_values, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return list(c_config_values[0:count])


def helper_dcgm_config_get_validate(handle, gpuIds):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuIdList = systemObj.discovery.GetAllGpuIds()
    assert len(
        gpuIdList) >= 0, "Not able to find devices on the node for embedded case"

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")
    groupInfo = dcgm_agent.dcgmGroupGetInfo(handle, groupId)
    status_handle = dcgm_agent.dcgmStatusCreate()

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmConfigGet(
            handle,
            groupId,
            dcgm_structs.DCGM_CONFIG_CURRENT_STATE,
            groupInfo.count,
            status_handle,
            versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmConfigGet(
            handle,
            groupId,
            dcgm_structs.DCGM_CONFIG_CURRENT_STATE,
            groupInfo.count,
            status_handle,
            versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_config_get_validate(handle, gpuIds):
    helper_dcgm_config_get_validate(handle, gpuIds)


def vtDcgmPolicyGet(dcgm_handle, group_id, count, status_handle, versionTest):
    fn = dcgmFP("dcgmPolicyGet")
    policy_array = count * dcgm_structs.c_dcgmPolicy_v1

    c_policy_values = policy_array()

    policy = dcgm_structs.c_dcgmPolicy_v1()
    policy.version = dcgm_structs.make_dcgm_version(policy, 1)
    logger.debug("Structure version: %d" % policy.version)

    policyCallback = dcgm_structs.c_dcgmPolicyCallbackResponse_v2()
    policyCallback.version = dcgm_structs.make_dcgm_version(policyCallback, 1)
    logger.debug("Structure version: %d" % policyCallback.version)

    for index in range(0, count):
        c_policy_values[index].version = versionTest

    ret = fn(dcgm_handle, group_id, count, c_policy_values, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return c_policy_values[0:count]


def helper_dcgm_policy_get_validate(handle):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuIdList = systemObj.discovery.GetAllGpuIds()
    assert len(
        gpuIdList) >= 0, "Not able to find devices on the node for embedded case"

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")
    status_handle = dcgm_agent.dcgmStatusCreate()
    count = 1

    diagLevel = dcgm_structs.DCGM_DIAG_LVL_SHORT

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmPolicyGet(handle, groupId, count,
                              status_handle, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmPolicyGet(handle, groupId, count,
                              status_handle, versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_nvml()
def test_dcgm_policy_get_validate(handle):
    helper_dcgm_policy_get_validate(handle)


def vtDcgmHealthCheck(dcgm_handle, groupId, versionTest):
    c_results = dcgm_structs.c_dcgmHealthResponse_v5()
    c_results.version = dcgm_structs.make_dcgm_version(c_results, 5)
    logger.debug("Structure version: %d" % c_results.version)

    c_results.version = versionTest
    fn = dcgmFP("dcgmHealthCheck")
    ret = fn(dcgm_handle, groupId, byref(c_results))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_results


def helper_dcgm_health_check_validate(handle):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmHealthCheck(handle, groupId, versionTest)
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmHealthCheck(handle, groupId, versionTest)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_health_check_validate(handle):
    helper_dcgm_health_check_validate(handle)


def vtDcgmHealthGetSupportedSystems(dcgm_handle, versionTest):
    supported = dcgm_structs.c_dcgmHealthSupportedSystems_v1()
    supported.version = versionTest
    fn = dcgmFP("dcgmHealthGetSupportedSystems")
    ret = fn(dcgm_handle, byref(supported))
    dcgm_structs._dcgmCheckReturn(ret)
    return supported


def vtDcgmHealthSet_v3(dcgm_handle, groupId, versionTest):
    params = dcgm_structs.c_dcgmHealthSetParams_v2()
    params.version = versionTest
    params.groupId = groupId
    fn = dcgmFP("dcgmHealthSet_v3")
    ret = fn(dcgm_handle, byref(params))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@test_utils.run_with_embedded_host_engine()
def test_dcgm_health_capability_versions(handle):
    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_EMPTY, "health-capability-versions")

    for versionTest in (0, 50):
        with test_utils.assert_raises(
                dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
            vtDcgmHealthGetSupportedSystems(handle, versionTest)

        with test_utils.assert_raises(
                dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
            vtDcgmHealthSet_v3(handle, groupId, versionTest)


def vtDcgmActionValidate_v2(dcgm_handle, runDiagInfo, versionTest):
    response = dcgm_structs.c_dcgmDiagResponse_v12()
    response.version = dcgm_structs.make_dcgm_version(response, 7)
    logger.debug("Structure version: %d" % response.version)

    runDiagInfo = dcgm_structs.c_dcgmRunDiag_v7()
    runDiagInfo.version = dcgm_structs.dcgmRunDiag_version7
    logger.debug(f"Structure version: {runDiagInfo.version:x}")

    runDiagInfo.version = versionTest
    response.version = versionTest
    fn = dcgmFP("dcgmActionValidate_v2")
    ret = fn(dcgm_handle, byref(runDiagInfo), byref(response))
    dcgm_structs._dcgmCheckReturn(ret)
    return response


def vtDcgmActionValidate(dcgm_handle, group_id, validate, versionTest):
    response = dcgm_structs.c_dcgmDiagResponse_v12()
    response.version = versionTest

    # Put the group_id and validate into a dcgmRunDiag struct
    runDiagInfo = dcgm_structs.c_dcgmRunDiag_v7()
    runDiagInfo.version = versionTest
    runDiagInfo.validate = validate
    runDiagInfo.groupId = group_id

    fn = dcgmFP("dcgmActionValidate_v2")
    ret = fn(dcgm_handle, byref(runDiagInfo), byref(response))
    dcgm_structs._dcgmCheckReturn(ret)
    return response


def vtDcgmRunDiagnostic(dcgm_handle, group_id, diagLevel, versionTest):
    response = dcgm_structs.c_dcgmDiagResponse_v9()
    response.version = versionTest
    fn = dcgmFP("dcgmRunDiagnostic")
    ret = fn(dcgm_handle, group_id, diagLevel, byref(response))
    dcgm_structs._dcgmCheckReturn(ret)
    return response


def helper_dcgm_run_diagnostic_validate(handle, gpuIds):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuIdList = systemObj.discovery.GetAllGpuIds()
    assert len(
        gpuIdList) >= 0, "Not able to find devices on the node for embedded case"

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")
    groupInfo = dcgm_agent.dcgmGroupGetInfo(handle, groupId)
    status_handle = dcgm_agent.dcgmStatusCreate()

    diagLevel = dcgm_structs.DCGM_DIAG_LVL_SHORT

    gpuIdStr = ""
    for i, gpuId in enumerate(gpuIds):
        if i > 0:
            gpuIdStr += ","
        gpuIdStr += str(gpuId)

    drd = dcgm_structs.c_dcgmRunDiag_t()
    drd.version = dcgm_structs.dcgmRunDiag_version
    drd.validate = dcgm_structs.DCGM_POLICY_VALID_SV_SHORT
    drd.groupId = groupId
    drd.entityIds = gpuIdStr

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmActionValidate_v2(handle, drd, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmActionValidate_v2(handle, drd, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmActionValidate(
            handle, drd.groupId, drd.validate, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmActionValidate(
            handle, drd.groupId, drd.validate, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmRunDiagnostic(handle, drd.groupId, diagLevel, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmRunDiagnostic(handle, drd.groupId, diagLevel, versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
@test_utils.for_all_same_sku_gpus()
@test_utils.run_only_as_root()
@test_utils.run_with_max_power_limit_set()
def test_dcgm_run_diagnostic_validate(handle, gpuIds):
    helper_dcgm_run_diagnostic_validate(handle, gpuIds)


def vtDcgmGetPidInfo(dcgm_handle, groupId, pid, versionTest):
    fn = dcgmFP("dcgmGetPidInfo")
    pidInfo = dcgm_structs.c_dcgmPidInfo_v2()
    pidInfo.version = dcgm_structs.make_dcgm_version(
        dcgm_structs.c_dcgmPidInfo_v2, 2)
    logger.debug("Structure version: %d" % pidInfo.version)

    pidInfo.version = versionTest
    pidInfo.pid = pid

    ret = fn(dcgm_handle, groupId, byref(pidInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return pidInfo


def StartAppOnGpus(handle):
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    allGpuIds = dcgmSystem.discovery.GetAllGpuIds()

    gpuInfoList = []
    addedPids = []

    for gpuId in allGpuIds:
        gpuAttrib = dcgmSystem.discovery.GetGpuAttributes(gpuId)
        gpuInfoList.append((gpuId, gpuAttrib.identifiers.pciBusId))

    for info in gpuInfoList:
        gpuId = info[0]
        busId = info[1]
        appTimeout = int(1000)  # miliseconds

        # Start a cuda app so we have something to accounted
        appParams = ["--ctxCreate", busId,
                     "--busyGpu", busId, str(appTimeout),
                     "--ctxDestroy", busId]
        app = apps.CudaCtxCreateAdvancedApp(
            appParams, env=test_utils.get_cuda_visible_devices_env(
                handle, gpuId))
        app.start(appTimeout * 2)
        pid = app.getpid()
        addedPids.append(pid)
        app.wait()
        app.terminate()
        app.validate()
        logger.info("Started PID %d." % pid)

    return addedPids


def helper_dcgm_get_pid_info_validate(handle, gpuIds):
    """
    Validates structure version
    """

    pidList = StartAppOnGpus(handle)
    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")

    for pid in pidList:
        with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
            versionTest = 0  # invalid version
            ret = vtDcgmGetPidInfo(handle, groupId, pid, versionTest)

        with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
            versionTest = 50  # random number version
            ret = vtDcgmGetPidInfo(handle, groupId, pid, versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_get_pid_info_validate(handle, gpuIds):
    helper_dcgm_get_pid_info_validate(handle, gpuIds)


def vtDcgmJobGetStats(dcgm_handle, jobid, versionTest):
    fn = dcgmFP("dcgmJobGetStats")
    jobInfo = dcgm_structs.c_dcgmJobInfo_v3()
    jobInfo.version = dcgm_structs.make_dcgm_version(jobInfo, 3)
    logger.debug("Structure version: %d" % jobInfo.version)

    jobInfo.version = versionTest

    ret = fn(dcgm_handle, jobid, byref(jobInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return jobInfo


def helper_dcgm_job_get_stats_validate(handle):
    """
    Validates structure version
    """

    jobid = "1"

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmJobGetStats(handle, jobid, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmJobGetStats(handle, jobid, versionTest)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_job_get_stats_validate(handle):
    helper_dcgm_job_get_stats_validate(handle)


def vtDcgmIntrospectGetHostengineMemoryUsage(
        dcgm_handle, versionTest, waitIfNoData=True):
    fn = dcgmFP("dcgmIntrospectGetHostengineMemoryUsage")

    memInfo = dcgm_structs.c_dcgmIntrospectMemory_v1()
    memInfo.version = dcgm_structs.make_dcgm_version(memInfo, 1)
    logger.debug("Structure version: %d" % memInfo.version)

    memInfo.version = versionTest

    ret = fn(dcgm_handle, byref(memInfo), waitIfNoData)
    dcgm_structs._dcgmCheckReturn(ret)
    return memInfo


def helper_dcgm_introspect_get_hostengine_memory_usage_validate(handle):
    """
    Validates structure version
    """

    waitIfNoData = True

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmIntrospectGetHostengineMemoryUsage(
            handle, versionTest, waitIfNoData)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmIntrospectGetHostengineMemoryUsage(
            handle, versionTest, waitIfNoData)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_introspect_get_hostengine_memory_usage_validate(handle):
    helper_dcgm_introspect_get_hostengine_memory_usage_validate(handle)


def vtDcgmIntrospectGetHostengineCpuUtilization(
        dcgm_handle, versionTest, waitIfNoData=True):
    fn = dcgmFP("dcgmIntrospectGetHostengineCpuUtilization")

    cpuUtil = dcgm_structs.c_dcgmIntrospectCpuUtil_v1()
    cpuUtil.version = dcgm_structs.make_dcgm_version(cpuUtil, 1)
    logger.debug("Structure version: %d" % cpuUtil.version)

    cpuUtil.version = versionTest

    ret = fn(dcgm_handle, byref(cpuUtil), waitIfNoData)
    dcgm_structs._dcgmCheckReturn(ret)
    return cpuUtil


def helper_dcgm_introspect_get_hostengine_cpu_utilization_validate(handle):
    """
    Validates structure version
    """

    waitIfNoData = True

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmIntrospectGetHostengineCpuUtilization(
            handle, versionTest, waitIfNoData)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmIntrospectGetHostengineCpuUtilization(
            handle, versionTest, waitIfNoData)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_introspect_get_hostengine_cpu_utilization_validate(handle):
    helper_dcgm_introspect_get_hostengine_cpu_utilization_validate(handle)


########### dcgm_agent_internal.py ###########


def vtDcgmGetVgpuDeviceAttributes(dcgm_handle, gpuId, versionTest):
    fn = dcgm_structs._dcgmGetFunctionPointer("dcgmGetVgpuDeviceAttributes")
    device_values = dcgm_structs.c_dcgmVgpuDeviceAttributes_v6()
    device_values.version = dcgm_structs.make_dcgm_version(device_values, 1)
    logger.debug("Structure version: %d" % device_values.version)

    device_values.version = versionTest
    ret = fn(dcgm_handle, c_int(gpuId), byref(device_values))
    dcgm_structs._dcgmCheckReturn(ret)
    return device_values


def helper_dcgm_get_vgpu_device_attributes_validate(handle, gpuIds):
    """
    Verifies that vGPU attributes are properly queried
    """

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmGetVgpuDeviceAttributes(handle, gpuIds[0], versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmGetVgpuDeviceAttributes(handle, gpuIds[0], versionTest)


@test_utils.run_with_standalone_host_engine(60)
@test_utils.run_only_with_live_gpus()
def test_dcgm_get_vgpu_device_attributes_validate(handle, gpuIds):
    helper_dcgm_get_vgpu_device_attributes_validate(handle, gpuIds)


def vtDcgmGetVgpuInstanceAttributes(dcgm_handle, vgpuId, versionTest):
    fn = dcgm_structs._dcgmGetFunctionPointer("dcgmGetVgpuInstanceAttributes")
    device_values = dcgm_structs.c_dcgmVgpuInstanceAttributes_v1()
    device_values.version = dcgm_structs.make_dcgm_version(device_values, 1)
    logger.debug("Structure version: %d" % device_values.version)

    device_values.version = versionTest
    ret = fn(dcgm_handle, c_int(vgpuId), byref(device_values))
    dcgm_structs._dcgmCheckReturn(ret)
    return device_values


def helper_dcgm_get_vgpu_instance_attributes_validate(handle, gpuIds):
    """
    Verifies that vGPU attributes are properly queried
    """

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmGetVgpuInstanceAttributes(handle, gpuIds[0], versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmGetVgpuInstanceAttributes(handle, gpuIds[0], versionTest)


@test_utils.run_with_standalone_host_engine(60)
@test_utils.run_only_with_live_gpus()
def test_dcgm_get_vgpu_instance_attributes_validate(handle, gpuIds):
    helper_dcgm_get_vgpu_instance_attributes_validate(handle, gpuIds)


def vtDcgmVgpuConfigSet(
        dcgm_handle,
        group_id,
        configToSet,
        status_handle,
        versionTest):
    fn = dcgm_structs._dcgmGetFunctionPointer("dcgmVgpuConfigSet")
    configToSet.version = versionTest
    ret = fn(dcgm_handle, group_id, byref(configToSet), status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


def helper_dcgm_vgpu_config_set_validate(handle):
    """
    Validates structure version
    """

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")
    status_handle = dcgm_agent.dcgmStatusCreate()
    config_values = dcgm_structs.c_dcgmDeviceConfig_v2()

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmVgpuConfigSet(
            handle, groupId, config_values, status_handle, versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random invalid version
        ret = vtDcgmVgpuConfigSet(
            handle, groupId, config_values, status_handle, versionTest)


@test_utils.run_with_embedded_host_engine()
def test_dcgm_vgpu_config_set_validate(handle):
    helper_dcgm_vgpu_config_set_validate(handle)


def vtDcgmVgpuConfigGet(
        dcgm_handle,
        group_id,
        reqCfgType,
        count,
        status_handle,
        versionTest):
    fn = dcgm_structs._dcgmGetFunctionPointer("dcgmVgpuConfigSet")

    vgpu_config_values_array = count * dcgm_structs.c_dcgmDeviceVgpuConfig_v1
    c_config_values = vgpu_config_values_array()

    vgpuConfig = dcgm_structs.c_dcgmDeviceVgpuConfig_v1()
    vgpuConfig.version = dcgm_structs.make_dcgm_version(vgpuConfig, 1)
    logger.debug("Structure version: %d" % vgpuConfig.version)

    for index in range(0, count):
        c_config_values[index].version = versionTest

    ret = fn(dcgm_handle, group_id, c_config_values, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return list(c_config_values[0:count])


def helper_dcgm_vgpu_config_get_validate(handle):
    """
    Validates structure version
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuIdList = systemObj.discovery.GetAllGpuIds()
    assert len(
        gpuIdList) >= 0, "Not able to find devices on the node for embedded case"

    groupId = dcgm_agent.dcgmGroupCreate(
        handle, dcgm_structs.DCGM_GROUP_DEFAULT, "test1")
    groupInfo = dcgm_agent.dcgmGroupGetInfo(handle, groupId)
    status_handle = dcgm_agent.dcgmStatusCreate()

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 0  # invalid version
        ret = vtDcgmVgpuConfigGet(
            handle,
            groupId,
            dcgm_structs.DCGM_CONFIG_CURRENT_STATE,
            groupInfo.count,
            status_handle,
            versionTest)

    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
        versionTest = 50  # random number version
        ret = vtDcgmVgpuConfigGet(
            handle,
            groupId,
            dcgm_structs.DCGM_CONFIG_CURRENT_STATE,
            groupInfo.count,
            status_handle,
            versionTest)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_nvml()
def test_dcgm_vgpu_config_get_validate(handle):
    helper_dcgm_vgpu_config_get_validate(handle)


def test_dcgm_config_wrapper_version_layouts():
    """Config arrays use the selected stride and Set preserves the selected ABI."""
    from unittest.mock import patch

    for version, layout, frequency in (
            (dcgm_structs.dcgmDeviceConfig_version2,
             dcgm_structs.c_dcgmDeviceConfig_v2, 9000),
            (dcgm_structs.dcgmDeviceConfig_version3,
             dcgm_structs.c_dcgmDeviceConfig_v3, 9000000000)):
        def fill(handle, group_id, request_type, count, output, status):
            assert output._type_ is layout
            assert count == 2
            entries = cast(output, POINTER(layout))
            assert addressof(entries[1]) - \
                addressof(entries[0]) == sizeof(layout)
            for index in range(count):
                assert entries[index].version == version
                entries[index].gpuId = index + 5
                entries[index].mPerfState.targetClocks.memClock = frequency + index
                entries[index].mWorkloadPowerProfiles[0] = 31 + index
            return dcgm_structs.DCGM_ST_OK

        with patch.object(dcgm_agent, 'dcgmFP', return_value=fill):
            results = dcgm_agent.dcgmConfigGet(0, 1, 0, 2, 0, version)
        for index, result in enumerate(results):
            assert isinstance(result, layout)
            assert result.gpuId == index + 5
            assert result.mPerfState.targetClocks.memClock == frequency + index
            assert result.mWorkloadPowerProfiles[0] == 31 + index

        def check_set(handle, group_id, output, status):
            assert isinstance(output._obj, layout)
            config = cast(output, POINTER(layout)).contents
            assert config.version == version
            assert config.mPerfState.targetClocks.memClock == frequency
            return dcgm_structs.DCGM_ST_OK

        results[0].version = 0
        with patch.object(dcgm_agent, 'dcgmFP', return_value=check_set):
            assert dcgm_agent.dcgmConfigSet(
                0, 1, results[0], 0) == dcgm_structs.DCGM_ST_OK
        assert results[0].version == version


def test_dcgm_device_attributes_wrapper_version_layouts():
    """The default preserves MiB; explicit v4 preserves 64-bit byte values."""
    from unittest.mock import patch
    import dcgmvalue

    for version, layout, memory_version, values in (
            (dcgm_structs.dcgmDeviceAttributes_version3,
             dcgm_structs.c_dcgmDeviceAttributes_v3,
             dcgm_structs.dcgmDeviceMemoryUsage_version1,
             (8192, 16384, 4096, dcgmvalue.DCGM_INT32_NOT_SUPPORTED)),
            (dcgm_structs.dcgmDeviceAttributes_version4,
             dcgm_structs.c_dcgmDeviceAttributes_v4,
             dcgm_structs.dcgmDeviceMemoryUsage_version2,
             (8192 << 20, 16384 << 20, 4096 << 20, dcgmvalue.DCGM_INT64_NOT_SUPPORTED))):
        fields = ('bar1Total', 'fbTotal', 'fbUsed', 'fbFree')

        def fill_attributes(handle, gpu_id, output):
            assert isinstance(output._obj, layout)
            attributes = cast(output, POINTER(layout)).contents
            assert attributes.version == version
            attributes.memoryUsage.version = memory_version
            for field, value in zip(fields, values):
                setattr(attributes.memoryUsage, field, value)
            attributes.settings.persistenceModeEnabled = 1
            return dcgm_structs.DCGM_ST_OK

        with patch.object(dcgm_agent, 'dcgmFP', return_value=fill_attributes):
            result = dcgm_agent.dcgmGetDeviceAttributes(0, 0, version)
            if version == dcgm_structs.dcgmDeviceAttributes_version3:
                assert isinstance(
                    dcgm_agent.dcgmGetDeviceAttributes(0, 0), layout)
        assert result.memoryUsage.version == memory_version
        assert tuple(getattr(result.memoryUsage, field)
                     for field in fields) == values
        assert result.settings.persistenceModeEnabled == 1

    with patch.object(dcgm_agent, 'dcgmFP') as get_function:
        with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
            dcgm_agent.dcgmGetDeviceAttributes(0, 0, 0)
        get_function.return_value.assert_not_called()


def test_dcgm_pid_info_wrapper_version_layouts():
    """The default preserves legacy units; explicit v3 exposes base units."""
    from unittest.mock import patch
    import dcgmvalue

    assert dcgm_structs.dcgmPidInfo_version2 == 0x02004528
    assert dcgm_structs.dcgmPidInfo_version3 == 0x03004b58
    blanks = (
        (dcgmvalue.DCGM_INT64_BLANK, dcgmvalue.DCGM_FP64_BLANK),
        (dcgmvalue.DCGM_INT64_NOT_FOUND, dcgmvalue.DCGM_FP64_NOT_FOUND),
        (dcgmvalue.DCGM_INT64_NOT_SUPPORTED, dcgmvalue.DCGM_FP64_NOT_SUPPORTED),
        (dcgmvalue.DCGM_INT64_NOT_PERMISSIONED, dcgmvalue.DCGM_FP64_NOT_PERMISSIONED))
    for version, layout, energy, clock, timestamp in (
            (dcgm_structs.dcgmPidInfo_version2, dcgm_structs.c_dcgmPidInfo_v2,
             1250, 5100, 1250000),
            (dcgm_structs.dcgmPidInfo_version3, dcgm_structs.c_dcgmPidInfo_v3,
             1.25, 5100000000, 1.25)):
        is_legacy = version == dcgm_structs.dcgmPidInfo_version2
        for ratio in (0.0, 0.01, 0.29, 0.99, 1.0):
            utilization = ratio * 100 if is_legacy else ratio
            for integer_blank, floating_blank in blanks:
                blank = integer_blank if is_legacy else floating_blank

                def fill_pid_info(handle, group_id, output):
                    assert isinstance(output._obj, layout)
                    info = cast(output, POINTER(layout)).contents
                    assert info.version == version
                    assert info.pid == 123
                    info.numGpus = 1
                    for record in (info.summary, info.gpus[0]):
                        record.energyConsumed = energy
                        record.smClock.average = clock
                        record.smUtilization.average = round(
                            utilization) if is_legacy else utilization
                        record.processUtilization.smUtil = utilization
                        record.startTime = timestamp
                        record.numXidCriticalErrors = 1
                        record.xidCriticalErrorsTs[0] = timestamp
                        record.thermalViolationTime = blank
                        record.maxGpuMemoryUsed = 1 << 40
                    return dcgm_structs.DCGM_ST_OK

                with patch.object(dcgm_agent, 'dcgmFP', return_value=fill_pid_info):
                    result = dcgm_agent.dcgmGetPidInfo(0, 0, 123, version)
                    if is_legacy:
                        assert isinstance(
                            dcgm_agent.dcgmGetPidInfo(0, 0, 123), layout)
                assert result.numGpus == 1
                for record in (result.summary, result.gpus[0]):
                    assert record.energyConsumed == energy
                    assert record.smClock.average == clock
                    assert record.smUtilization.average == (
                        round(utilization) if is_legacy else utilization)
                    assert record.processUtilization.smUtil == utilization
                    assert record.startTime == timestamp
                    assert record.xidCriticalErrorsTs[0] == timestamp
                    assert record.thermalViolationTime == blank
                    assert record.maxGpuMemoryUsed == 1 << 40

        with patch.object(dcgm_agent, 'dcgmFP') as get_function:
            get_function.return_value.return_value = dcgm_structs.DCGM_ST_CONNECTION_NOT_VALID
            with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_CONNECTION_NOT_VALID)):
                dcgm_agent.dcgmGetPidInfo(0, 0, 123, version)

    with patch.object(dcgm_agent, 'dcgmFP') as get_function:
        with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_VER_MISMATCH)):
            dcgm_agent.dcgmGetPidInfo(0, 0, 123, 0)
        get_function.return_value.assert_not_called()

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
# Python bindings for the internal API of DCGM library (dcgm_agent.h)
##

import dcgm_structs
import dcgm_fields
import dcgmvalue
from ctypes import *
import functools

g_latestDiagResponseVer = dcgm_structs.dcgmDiagResponse_version12
g_latestRunDiagVer = dcgm_structs.dcgmRunDiag_version10

# Keep ctypes callbacks and user-data wrappers alive while native policy callbacks are registered.
_policyViolationCallbackUserData = {}


def _policy_violation_callback_key(dcgm_handle, fieldId, policyId):
    handleValue = dcgm_handle.value if hasattr(
        dcgm_handle, "value") else dcgm_handle
    return (handleValue, fieldId, policyId)


def ensure_byte_strings():
    """
    Ensures that we don't call C APIs with unicode strings in the arguments
    every unicode args gets converted to UTF-8 before the function is called
    """
    def convert_result_from_bytes(result):
        if isinstance(result, bytes):
            return result.decode('utf-8')
        if isinstance(result, list):
            return list(map(convert_result_from_bytes, result))
        if isinstance(result, tuple):
            return tuple(map(convert_result_from_bytes, result))
        return result

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            newargs = []
            newkwargs = {}
            for arg in args:
                if isinstance(arg, str):
                    newargs.append(bytes(arg, 'utf-8'))
                else:
                    newargs.append(arg)
            for k, v in kwargs.items():
                if isinstance(v, str):
                    newkwargs[k] = bytes(v, 'utf-8')
                else:
                    newkwargs[k] = v
            newargs = tuple(newargs)
            return fn(*newargs, **newkwargs)
        return wrapper
    return decorator


# Provides access to functions from dcgm_agent_internal
dcgmFP = dcgm_structs._dcgmGetFunctionPointer

# This method is used to initialize DCGM


@ensure_byte_strings()
def dcgmInit():
    dcgm_handle = c_void_p()
    fn = dcgmFP("dcgmInit")
    ret = fn(byref(dcgm_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret

# This method is used to shutdown DCGM Engine


@ensure_byte_strings()
def dcgmShutdown():
    fn = dcgmFP("dcgmShutdown")
    ret = fn()
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmStartEmbedded(opMode):
    dcgm_handle = c_void_p()
    fn = dcgmFP("dcgmStartEmbedded")
    ret = fn(opMode, byref(dcgm_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return dcgm_handle


@ensure_byte_strings()
def dcgmStartEmbedded_v2(
        opMode,
        logFile=None,
        severity=dcgm_structs.DcgmLoggingSeverityUnspecified,
        denyList=None,
        serviceAccount=None):
    denyList = [] if denyList is None else list(denyList)
    if len(denyList) > dcgm_structs.DCGM_MODULE_ID_COUNT_V2:
        raise ValueError("denyList may contain at most %d modules" %
                         dcgm_structs.DCGM_MODULE_ID_COUNT_V2)

    params = dcgm_structs.c_dcgmStartEmbeddedV2Params_v3()
    params.version = dcgm_structs.dcgmStartEmbeddedV2Params_version3
    params.opMode = opMode
    params.logFile = logFile
    params.severity = severity
    params.denyListCount = len(denyList)
    params.serviceAccount = serviceAccount
    for index, moduleId in enumerate(denyList):
        params.denyList[index] = moduleId

    fn = dcgmFP("dcgmStartEmbedded_v2")
    ret = fn(byref(params))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_void_p(params.dcgmHandle)


@ensure_byte_strings()
def dcgmStopEmbedded(dcgm_handle):
    fn = dcgmFP("dcgmStopEmbedded")
    ret = fn(dcgm_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmConnect(ip_address):
    dcgm_handle = c_void_p()
    fn = dcgmFP("dcgmConnect")
    ret = fn(ip_address, byref(dcgm_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return dcgm_handle


@ensure_byte_strings()
def dcgmConnect_v2(
        ip_address,
        connectParams,
        version=dcgm_structs.c_dcgmConnectV2Params_version):
    connectParams.version = version
    dcgm_handle = c_void_p()
    fn = dcgmFP("dcgmConnect_v2")
    ret = fn(ip_address, byref(connectParams), byref(dcgm_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return dcgm_handle


@ensure_byte_strings()
def dcgmConnect_v3(
        connection_string,
        connectParams,
        version=dcgm_structs.c_dcgmConnectV3Params_version):
    connectParams.version = version
    dcgm_handle = c_void_p()
    fn = dcgmFP("dcgmConnect_v3")
    ret = fn(connection_string, byref(connectParams), byref(dcgm_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return dcgm_handle


@ensure_byte_strings()
def dcgmDisconnect(dcgm_handle):
    fn = dcgmFP("dcgmDisconnect")
    ret = fn(dcgm_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGetAllSupportedDevices(dcgm_handle):
    c_count = c_uint()
    gpuid_list = c_uint * dcgm_structs.DCGM_MAX_NUM_DEVICES
    c_gpuid_list = gpuid_list()
    fn = dcgmFP("dcgmGetAllSupportedDevices")
    ret = fn(dcgm_handle, c_gpuid_list, byref(c_count))
    dcgm_structs._dcgmCheckReturn(ret)
    return list(c_gpuid_list[0:int(c_count.value)])


@ensure_byte_strings()
def dcgmGetAllDevices(dcgm_handle):
    c_count = c_uint()
    gpuid_list = c_uint * dcgm_structs.DCGM_MAX_NUM_DEVICES
    c_gpuid_list = gpuid_list()
    fn = dcgmFP("dcgmGetAllDevices")
    ret = fn(dcgm_handle, c_gpuid_list, byref(c_count))
    dcgm_structs._dcgmCheckReturn(ret)
    return list(c_gpuid_list[0:int(c_count.value)])


@ensure_byte_strings()
def dcgmGetDeviceAttributes(
        dcgm_handle,
        gpuId,
        version=dcgm_structs.dcgmDeviceAttributes_version3):
    fn = dcgmFP("dcgmGetDeviceAttributes")
    if version == dcgm_structs.dcgmDeviceAttributes_version3:
        device_values = dcgm_structs.c_dcgmDeviceAttributes_v3()
    elif version == dcgm_structs.dcgmDeviceAttributes_version4:
        device_values = dcgm_structs.c_dcgmDeviceAttributes_v4()
    else:
        raise dcgm_structs.DCGMError(dcgm_structs.DCGM_ST_VER_MISMATCH)

    device_values.version = version
    ret = fn(dcgm_handle, c_int(gpuId), byref(device_values))
    dcgm_structs._dcgmCheckReturn(ret)
    return device_values


@ensure_byte_strings()
def dcgmGetEntityGroupEntities(dcgm_handle, entityGroup, flags):
    capacity = dcgm_structs.DCGM_ENTITY_GROUP_ENTITIES_MAX
    c_count = c_int32(capacity)
    entityIds = c_uint32 * capacity
    c_entityIds = entityIds()
    fn = dcgmFP("dcgmGetEntityGroupEntities")
    ret = fn(dcgm_handle, entityGroup, c_entityIds, byref(c_count), flags)
    dcgm_structs._dcgmCheckReturn(ret)
    return c_entityIds[0:int(c_count.value)]


@ensure_byte_strings()
def dcgmGetNvLinkLinkStatus(dcgm_handle):
    linkStatus = dcgm_structs.c_dcgmNvLinkStatus_v5()
    linkStatus.version = dcgm_structs.dcgmNvLinkStatus_version
    fn = dcgmFP("dcgmGetNvLinkLinkStatus")
    ret = fn(dcgm_handle, byref(linkStatus))
    dcgm_structs._dcgmCheckReturn(ret)
    return linkStatus


@ensure_byte_strings()
def dcgmGetNvLinkP2PStatus(
        dcgm_handle,
        inOutStatus,
        version=dcgm_structs.dcgmNvLinkP2PStatus_version1):
    # inOutStatus should be a dcgm_structs.c_dcgmNvLinkP2PStatus_v1()
    inOutStatus.version = version
    fn = dcgmFP("dcgmGetNvLinkP2PStatus")
    ret = fn(dcgm_handle, byref(inOutStatus))
    dcgm_structs._dcgmCheckReturn(ret)


@ensure_byte_strings()
def dcgmGetGpuStatus(dcgm_handle, gpuId):
    gpuStatus = c_uint()
    fn = dcgmFP("dcgmGetGpuStatus")
    ret = fn(dcgm_handle, gpuId, byref(gpuStatus))
    dcgm_structs._dcgmCheckReturn(ret)
    return gpuStatus.value


@ensure_byte_strings()
def dcgmServerRun(portNumber, socketPath, connectionType):
    fn = dcgmFP("dcgmEngineRun")
    ret = fn(portNumber, socketPath, connectionType)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGetCpuHierarchy(dcgm_handle):
    hierarchy = dcgm_structs.c_dcgmCpuHierarchy_v1()
    hierarchy.version = dcgm_structs.dcgmCpuHierarchy_version1
    fn = dcgmFP("dcgmGetCpuHierarchy")
    ret = fn(dcgm_handle, byref(hierarchy))
    dcgm_structs._dcgmCheckReturn(ret)
    return hierarchy


@ensure_byte_strings()
def dcgmGetCpuHierarchy_v2(dcgm_handle):
    hierarchy = dcgm_structs.c_dcgmCpuHierarchy_v2()
    hierarchy.version = dcgm_structs.dcgmCpuHierarchy_version2
    fn = dcgmFP("dcgmGetCpuHierarchy_v2")
    ret = fn(dcgm_handle, byref(hierarchy))
    dcgm_structs._dcgmCheckReturn(ret)
    return hierarchy


@ensure_byte_strings()
def dcgmCpuHierarchyCpuOwnsCore(core_id, owned_cores):
    fn = dcgmFP("dcgmCpuHierarchyCpuOwnsCore")
    return fn(core_id, byref(owned_cores))


@ensure_byte_strings()
def dcgmGetGpuChipArchitecture(dcgm_handle, gpuId):
    c_chip_architecture = c_int32()
    fn = dcgmFP("dcgmGetGpuChipArchitecture")
    ret = fn(dcgm_handle, gpuId, byref(c_chip_architecture))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_chip_architecture.value


@ensure_byte_strings()
def dcgmGetGpuInstanceHierarchy(dcgm_handle):
    hierarchy = dcgm_structs.c_dcgmMigHierarchy_v2()
    hierarchy.version = dcgm_structs.c_dcgmMigHierarchy_version2
    fn = dcgmFP("dcgmGetGpuInstanceHierarchy")
    ret = fn(dcgm_handle, byref(hierarchy))
    dcgm_structs._dcgmCheckReturn(ret)
    return hierarchy


@ensure_byte_strings()
def dcgmCreateMigEntity(dcgm_handle, parentId, profile, createOption, flags):
    fn = dcgmFP("dcgmCreateMigEntity")
    cme = dcgm_structs.c_dcgmCreateMigEntity_v1()
    cme.version = dcgm_structs.c_dcgmCreateMigEntity_version1
    cme.parentId = parentId
    cme.createOption = createOption
    cme.profile = profile
    cme.flags = flags
    ret = fn(dcgm_handle, byref(cme))
    dcgm_structs._dcgmCheckReturn(ret)


@ensure_byte_strings()
def dcgmDeleteMigEntity(dcgm_handle, entityGroupId, entityId, flags):
    fn = dcgmFP("dcgmDeleteMigEntity")
    dme = dcgm_structs.c_dcgmDeleteMigEntity_v1()
    dme.version = dcgm_structs.c_dcgmDeleteMigEntity_version1
    dme.entityGroupId = entityGroupId
    dme.entityId = entityId
    dme.flags = flags
    ret = fn(dcgm_handle, byref(dme))
    dcgm_structs._dcgmCheckReturn(ret)


@ensure_byte_strings()
def dcgmGroupCreate(dcgm_handle, type, groupName):
    c_group_id = c_void_p()
    fn = dcgmFP("dcgmGroupCreate")
    ret = fn(dcgm_handle, type, groupName, byref(c_group_id))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_group_id


@ensure_byte_strings()
def dcgmGroupDestroy(dcgm_handle, group_id):
    fn = dcgmFP("dcgmGroupDestroy")
    ret = fn(dcgm_handle, group_id)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGroupAddDevice(dcgm_handle, group_id, gpu_id):
    fn = dcgmFP("dcgmGroupAddDevice")
    ret = fn(dcgm_handle, group_id, gpu_id)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGroupAddEntity(dcgm_handle, group_id, entityGroupId, entityId):
    fn = dcgmFP("dcgmGroupAddEntity")
    ret = fn(dcgm_handle, group_id, entityGroupId, entityId)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGroupRemoveDevice(dcgm_handle, group_id, gpu_id):
    fn = dcgmFP("dcgmGroupRemoveDevice")
    ret = fn(dcgm_handle, group_id, gpu_id)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGroupRemoveEntity(dcgm_handle, group_id, entityGroupId, entityId):
    fn = dcgmFP("dcgmGroupRemoveEntity")
    ret = fn(dcgm_handle, group_id, entityGroupId, entityId)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGroupGetInfo(
        dcgm_handle,
        group_id,
        version=dcgm_structs.c_dcgmGroupInfo_version3):
    fn = dcgmFP("dcgmGroupGetInfo")

    # support the old version of the request since the host engine does
    if version == dcgm_structs.c_dcgmGroupInfo_version3:
        device_values = dcgm_structs.c_dcgmGroupInfo_v3()
        device_values.version = dcgm_structs.c_dcgmGroupInfo_version3
    else:
        dcgm_structs._dcgmCheckReturn(dcgm_structs.DCGM_ST_VER_MISMATCH)

    ret = fn(dcgm_handle, group_id, byref(device_values))
    dcgm_structs._dcgmCheckReturn(ret)
    return device_values


@ensure_byte_strings()
def dcgmGroupGetAllIds(dcgmHandle):
    fn = dcgmFP("dcgmGroupGetAllIds")
    c_count = c_uint()
    groupIdList = c_void_p * dcgm_structs.DCGM_MAX_NUM_GROUPS
    c_groupIdList = groupIdList()
    ret = fn(dcgmHandle, c_groupIdList, byref(c_count))
    dcgm_structs._dcgmCheckReturn(ret)
    return list(c_groupIdList[0:int(c_count.value)])


@ensure_byte_strings()
def dcgmFieldGroupCreate(dcgm_handle, fieldIds, fieldGroupName):
    c_field_group_id = c_void_p()
    c_num_field_ids = c_int32(len(fieldIds))
    c_field_ids = (c_uint16 * len(fieldIds))(*fieldIds)
    fn = dcgmFP("dcgmFieldGroupCreate")
    ret = fn(dcgm_handle, c_num_field_ids, byref(c_field_ids),
             fieldGroupName, byref(c_field_group_id))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_field_group_id


@ensure_byte_strings()
def dcgmFieldGroupDestroy(dcgm_handle, fieldGroupId):
    fn = dcgmFP("dcgmFieldGroupDestroy")
    ret = fn(dcgm_handle, fieldGroupId)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmFieldGroupGetInfo(dcgm_handle, fieldGroupId):
    c_fieldGroupInfo = dcgm_structs.c_dcgmFieldGroupInfo_v1()
    c_fieldGroupInfo.version = dcgm_structs.dcgmFieldGroupInfo_version1
    c_fieldGroupInfo.fieldGroupId = fieldGroupId
    fn = dcgmFP("dcgmFieldGroupGetInfo")
    ret = fn(dcgm_handle, byref(c_fieldGroupInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_fieldGroupInfo


@ensure_byte_strings()
def dcgmFieldGroupGetAll(dcgm_handle):
    c_allGroupInfo = dcgm_structs.c_dcgmAllFieldGroup_v1()
    c_allGroupInfo.version = dcgm_structs.dcgmAllFieldGroup_version1
    fn = dcgmFP("dcgmFieldGroupGetAll")
    ret = fn(dcgm_handle, byref(c_allGroupInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_allGroupInfo


@ensure_byte_strings()
def dcgmStatusCreate():
    c_status_handle = c_void_p()
    fn = dcgmFP("dcgmStatusCreate")
    ret = fn(byref(c_status_handle))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_status_handle


@ensure_byte_strings()
def dcgmStatusDestroy(status_handle):
    fn = dcgmFP("dcgmStatusDestroy")
    ret = fn(status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmStatusGetCount(status_handle):
    c_count = c_uint()
    fn = dcgmFP("dcgmStatusGetCount")
    ret = fn(status_handle, byref(c_count))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_count.value


@ensure_byte_strings()
def dcgmStatusPopError(status_handle):
    c_errorInfo = dcgm_structs.c_dcgmErrorInfo_v1()
    fn = dcgmFP("dcgmStatusPopError")
    ret = fn(status_handle, byref(c_errorInfo))
    if ret == dcgm_structs.DCGM_ST_OK:
        return c_errorInfo
    else:
        return None
    return c_errorInfo


@ensure_byte_strings()
def dcgmStatusClear(status_handle):
    fn = dcgmFP("dcgmStatusClear")
    ret = fn(status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmConfigSet(dcgm_handle, group_id, configToSet, status_handle):
    fn = dcgmFP("dcgmConfigSet")
    if isinstance(configToSet, dcgm_structs.c_dcgmDeviceConfig_v3):
        configToSet.version = dcgm_structs.dcgmDeviceConfig_version3
    elif isinstance(configToSet, dcgm_structs.c_dcgmDeviceConfig_v2):
        configToSet.version = dcgm_structs.dcgmDeviceConfig_version2
    else:
        dcgm_structs._dcgmCheckReturn(dcgm_structs.DCGM_ST_VER_MISMATCH)
    ret = fn(dcgm_handle, group_id, byref(configToSet), status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGetDeviceWorkloadPowerProfileInfo(dcgm_handle, gpu_id):
    fn = dcgmFP("dcgmGetDeviceWorkloadPowerProfileInfo")

    profilesInfo = dcgm_structs.c_dcgmWorkloadPowerProfileProfilesInfo_v1()
    profilesStatus = dcgm_structs.c_dcgmDeviceWorkloadPowerProfilesStatus_v1()

    profilesInfo.version = dcgm_structs.dcgmWorkloadPowerProfileProfilesInfo_version1
    profilesStatus.version = dcgm_structs.dcgmDeviceWorkloadPowerProfileStatus_version1

    ret = fn(dcgm_handle, gpu_id, byref(profilesInfo), byref(profilesStatus))
    dcgm_structs._dcgmCheckReturn(ret)
    return (profilesInfo, profilesStatus)


@ensure_byte_strings()
def dcgmConfigGet(dcgm_handle, group_id, reqCfgType, count, status_handle,
                  version=dcgm_structs.dcgmDeviceConfig_version2):
    """Get configuration; request version3 for Hz, retaining MHz by default."""
    fn = dcgmFP("dcgmConfigGet")

    config_types = {
        dcgm_structs.dcgmDeviceConfig_version2: dcgm_structs.c_dcgmDeviceConfig_v2,
        dcgm_structs.dcgmDeviceConfig_version3: dcgm_structs.c_dcgmDeviceConfig_v3,
    }
    if version not in config_types:
        dcgm_structs._dcgmCheckReturn(dcgm_structs.DCGM_ST_VER_MISMATCH)
    config_values_array = count * config_types[version]
    c_config_values = config_values_array()

    for index in range(0, count):
        c_config_values[index].version = version
        c_config_values[index].gpuId = dcgmvalue.DCGM_INT32_BLANK

    ret = fn(dcgm_handle, group_id, reqCfgType,
             count, c_config_values, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return list(c_config_values[0:count])


@ensure_byte_strings()
def dcgmConfigEnforce(dcgm_handle, group_id, status_handle):
    fn = dcgmFP("dcgmConfigEnforce")
    ret = fn(dcgm_handle, group_id, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


def dcgmConfigReset(dcgm_handle, group_id, status_handle):
    fn = dcgmFP("dcgmConfigReset")
    ret = fn(dcgm_handle, group_id, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret

# This method is used to tell the cache manager to update all fields


@ensure_byte_strings()
def dcgmUpdateAllFields(dcgm_handle, waitForUpdate):
    fn = dcgmFP("dcgmUpdateAllFields")
    ret = fn(dcgm_handle, c_int(waitForUpdate))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyGet(dcgm_handle, group_id, count, status_handle):
    """Deprecated. Use dcgmPolicyGetOne() or dcgmPolicyGetAll() for field policies."""
    fn = dcgmFP("dcgmPolicyGet")
    policy_array = count * dcgm_structs.c_dcgmPolicy_v1

    c_policy_values = policy_array()

    for index in range(0, count):
        c_policy_values[index].version = dcgm_structs.dcgmPolicy_version1

    ret = fn(dcgm_handle, group_id, count, c_policy_values, status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return c_policy_values[0:count]


@ensure_byte_strings()
def dcgmPolicySet(dcgm_handle, group_id, policy, status_handle):
    """Deprecated. Use dcgmPolicyCreate() for field-policy threshold monitoring."""
    fn = dcgmFP("dcgmPolicySet")
    ret = fn(dcgm_handle, group_id, byref(policy), status_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyCreate(dcgm_handle,
                     fieldId,
                     name,
                     threshold,
                     policyOperator,
                     entities=None,
                     channelMask=dcgm_structs.DCGM_POLICY_CHANNEL_CALLBACK,
                     enabled=1,
                     rateLimitSec=0):
    fn = dcgmFP("dcgmPolicyCreate")
    if rateLimitSec < 0:
        raise ValueError("rateLimitSec must be non-negative")
    if rateLimitSec > 0xFFFFFFFF:
        raise ValueError("rateLimitSec must fit in an unsigned 32-bit integer")

    entities = [] if entities is None else list(entities)
    entityArray = None
    if len(entities) > 0:
        entityArrayType = dcgm_structs.c_dcgmGroupEntityPair_t * len(entities)
        entityArray = entityArrayType()
        for index, entity in enumerate(entities):
            if isinstance(entity, int):
                entityArray[index].entityGroupId = dcgm_fields.DCGM_FE_GPU
                entityArray[index].entityId = entity
            else:
                if entity.entityGroupId != dcgm_fields.DCGM_FE_GPU:
                    raise ValueError(
                        "Field policies currently support only GPU entities")
                entityArray[index].entityGroupId = entity.entityGroupId
                entityArray[index].entityId = entity.entityId
    policyId = c_uint64()
    ret = fn(dcgm_handle,
             c_ushort(fieldId),
             name,
             c_double(threshold),
             c_int(policyOperator),
             entityArray,
             c_uint(len(entities)),
             c_uint(channelMask),
             c_uint(enabled),
             c_uint(rateLimitSec),
             byref(policyId))
    dcgm_structs._dcgmCheckReturn(ret)
    return policyId.value


@ensure_byte_strings()
def dcgmPolicyModify(dcgm_handle, policy):
    fn = dcgmFP("dcgmPolicyModify")
    ret = fn(dcgm_handle, byref(policy))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyDelete(dcgm_handle, fieldId=0, policyId=0, deleteAll=False):
    fn = dcgmFP("dcgmPolicyDelete")
    ret = fn(dcgm_handle, c_ushort(fieldId), c_uint64(
        policyId), c_uint(1 if deleteAll else 0))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyEnable(dcgm_handle, fieldId, policyId):
    fn = dcgmFP("dcgmPolicyEnable")
    ret = fn(dcgm_handle, c_ushort(fieldId), c_uint64(policyId))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyDisable(dcgm_handle, fieldId, policyId):
    fn = dcgmFP("dcgmPolicyDisable")
    ret = fn(dcgm_handle, c_ushort(fieldId), c_uint64(policyId))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyGetOne(dcgm_handle, fieldId, policyId):
    fn = dcgmFP("dcgmPolicyGetOne")
    policy = dcgm_structs.c_dcgmPolicyInfo_v1()
    policy.version = dcgm_structs.dcgmPolicyInfo_version
    ret = fn(dcgm_handle, c_ushort(fieldId), c_uint64(policyId), byref(policy))
    dcgm_structs._dcgmCheckReturn(ret)
    return policy


@ensure_byte_strings()
def dcgmPolicyGetAll(dcgm_handle, maxPolicies=dcgm_structs.DCGM_POLICY_MAX_POLICIES):
    fn = dcgmFP("dcgmPolicyGetAll")
    policyArrayType = dcgm_structs.c_dcgmPolicyInfo_v1 * maxPolicies
    policies = policyArrayType()
    for policy in policies:
        policy.version = dcgm_structs.dcgmPolicyInfo_version
    count = c_uint(maxPolicies)
    ret = fn(dcgm_handle, policies, byref(count))
    dcgm_structs._dcgmCheckReturn(ret)
    return policies[0:count.value]


@ensure_byte_strings()
def dcgmPolicyImport(dcgm_handle, path):
    fn = dcgmFP("dcgmPolicyImport")
    ret = fn(dcgm_handle, path)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyImport_v2(dcgm_handle, path):
    fn = dcgmFP("dcgmPolicyImport_v2")
    parsedCount = c_uint(0)
    skippedCount = c_uint(0)
    ret = fn(dcgm_handle, path, byref(parsedCount), byref(skippedCount))
    if ret != dcgm_structs.DCGM_ST_OK:
        error = dcgm_structs.DCGMError(ret)
        error.parsedCount = parsedCount.value
        error.skippedCount = skippedCount.value
        raise error
    return ret, parsedCount.value, skippedCount.value


@ensure_byte_strings()
def dcgmPolicyGetViolations(dcgm_handle, sinceTimestamp=0, maxViolations=dcgm_structs.DCGM_POLICY_MAX_VIOLATIONS):
    fn = dcgmFP("dcgmPolicyGetViolations")
    violationArrayType = dcgm_structs.c_dcgm_policy_violation_t * maxViolations
    violations = violationArrayType()
    count = c_uint(maxViolations)
    ret = fn(dcgm_handle, c_int64(sinceTimestamp), violations, byref(count))
    dcgm_structs._dcgmCheckReturn(ret)
    return violations[0:count.value]


@ensure_byte_strings()
def dcgmPolicyRegister_v3(dcgm_handle, fieldId, policyId, callback, userData):
    fn = dcgmFP("dcgmPolicyRegister_v3")
    userDataRef = py_object(userData)
    ret = fn(dcgm_handle, c_ushort(fieldId), c_uint64(
        policyId), callback, userDataRef)
    dcgm_structs._dcgmCheckReturn(ret)
    _policyViolationCallbackUserData[
        _policy_violation_callback_key(dcgm_handle, fieldId, policyId)] = (callback, userDataRef)
    return ret


@ensure_byte_strings()
def dcgmPolicyUnregister_v3(dcgm_handle, fieldId=0, policyId=0):
    fn = dcgmFP("dcgmPolicyUnregister_v3")
    ret = fn(dcgm_handle, c_ushort(fieldId), c_uint64(policyId))
    if ret in (dcgm_structs.DCGM_ST_OK, dcgm_structs.DCGM_ST_NO_DATA):
        _policyViolationCallbackUserData.pop(
            _policy_violation_callback_key(dcgm_handle, fieldId, policyId), None)
        return ret
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


# First parameter below is the return type
dcgmFieldValueEnumeration_f = CFUNCTYPE(c_int32, c_uint32, POINTER(
    dcgm_structs.c_dcgmFieldValue_v1), c_int32, c_void_p)
dcgmFieldValueEntityEnumeration_f = CFUNCTYPE(
    c_int32, c_uint32, c_uint32, POINTER(
        dcgm_structs.c_dcgmFieldValue_v1), c_int32, c_void_p)


@ensure_byte_strings()
def dcgmGetValuesSince(
        dcgm_handle,
        groupId,
        fieldGroupId,
        sinceTimestamp,
        enumCB,
        userData):
    fn = dcgmFP("dcgmGetValuesSince")
    c_nextSinceTimestamp = c_int64()
    ret = fn(dcgm_handle, groupId, fieldGroupId, c_int64(sinceTimestamp),
             byref(c_nextSinceTimestamp), enumCB, py_object(userData))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_nextSinceTimestamp.value


@ensure_byte_strings()
def dcgmGetValuesSince_v2(
        dcgm_handle,
        groupId,
        fieldGroupId,
        sinceTimestamp,
        enumCB,
        userData):
    fn = dcgmFP("dcgmGetValuesSince_v2")
    c_nextSinceTimestamp = c_int64()
    ret = fn(dcgm_handle, groupId, fieldGroupId, c_int64(sinceTimestamp),
             byref(c_nextSinceTimestamp), enumCB, py_object(userData))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_nextSinceTimestamp.value


@ensure_byte_strings()
def dcgmGetLatestValues(dcgm_handle, groupId, fieldGroupId, enumCB, userData):
    fn = dcgmFP("dcgmGetLatestValues")
    ret = fn(dcgm_handle, groupId, fieldGroupId, enumCB, py_object(userData))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGetLatestValues_v2(
        dcgm_handle,
        groupId,
        fieldGroupId,
        enumCB,
        userData):
    fn = dcgmFP("dcgmGetLatestValues_v2")
    ret = fn(dcgm_handle, groupId, fieldGroupId, enumCB, py_object(userData))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmWatchFields(
        dcgm_handle,
        groupId,
        fieldGroupId,
        updateFreq,
        maxKeepAge,
        maxKeepSamples):
    fn = dcgmFP("dcgmWatchFields")
    ret = fn(dcgm_handle, groupId, fieldGroupId, c_int64(
        updateFreq), c_double(maxKeepAge), c_int32(maxKeepSamples))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmUnwatchFields(dcgm_handle, groupId, fieldGroupId):
    fn = dcgmFP("dcgmUnwatchFields")
    ret = fn(dcgm_handle, groupId, fieldGroupId)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmHealthSet(dcgm_handle, groupId, systems):
    fn = dcgmFP("dcgmHealthSet")
    ret = fn(dcgm_handle, groupId, systems)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmHealthSet_v2(
        dcgm_handle,
        groupId,
        systems,
        updateInterval,
        maxKeepAge):
    params = dcgm_structs.c_dcgmHealthSetParams_v2()
    params.version = dcgm_structs.dcgmHealthSetParams_version2
    params.groupId = groupId
    params.systems = systems
    params.updateInterval = updateInterval
    params.maxKeepAge = maxKeepAge

    fn = dcgmFP("dcgmHealthSet_v2")
    ret = fn(dcgm_handle, byref(params))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmHealthSet_v3(
        dcgm_handle,
        groupId,
        systems,
        updateInterval,
        maxKeepAge):
    params = dcgm_structs.c_dcgmHealthSetParams_v2()
    params.version = dcgm_structs.dcgmHealthSetParams_version2
    params.groupId = groupId
    params.systems = systems
    params.updateInterval = updateInterval
    params.maxKeepAge = maxKeepAge

    fn = dcgmFP("dcgmHealthSet_v3")
    ret = fn(dcgm_handle, byref(params))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmHealthGet(dcgm_handle, groupId):
    c_systems = c_int32()
    fn = dcgmFP("dcgmHealthGet")
    ret = fn(dcgm_handle, groupId, byref(c_systems))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_systems.value


@ensure_byte_strings()
def dcgmHealthGetSupportedSystems(dcgm_handle):
    supported_systems = dcgm_structs.c_dcgmHealthSupportedSystems_v1()
    supported_systems.version = dcgm_structs.dcgmHealthSupportedSystems_version

    fn = dcgmFP("dcgmHealthGetSupportedSystems")
    ret = fn(dcgm_handle, byref(supported_systems))
    dcgm_structs._dcgmCheckReturn(ret)
    return supported_systems.systems


@ensure_byte_strings()
def dcgmHealthCheck(
        dcgm_handle,
        groupId,
        version=dcgm_structs.dcgmHealthResponse_version5):
    if version != dcgm_structs.dcgmHealthResponse_version5:
        dcgm_structs._dcgmCheckReturn(dcgm_structs.DCGM_ST_VER_MISMATCH)

    c_results = dcgm_structs.c_dcgmHealthResponse_v5()
    c_results.version = dcgm_structs.dcgmHealthResponse_version5
    fn = dcgmFP("dcgmHealthCheck")
    ret = fn(dcgm_handle, groupId, byref(c_results))
    dcgm_structs._dcgmCheckReturn(ret)
    return c_results


@ensure_byte_strings()
def dcgmPolicyRegister_v2(dcgm_handle, groupId, condition, callback, userData):
    """Deprecated group-policy callback API. Use dcgmPolicyCreate() + dcgmPolicyRegister_v3() for field-policy violations."""
    fn = dcgmFP("dcgmPolicyRegister_v2")
    ret = fn(dcgm_handle, groupId, condition, callback, py_object(userData))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyUnregister(dcgm_handle, groupId, condition):
    """Deprecated group-policy callback API. Use dcgmPolicyUnregister_v3() to unregister a field-policy callback."""
    fn = dcgmFP("dcgmPolicyUnregister")
    ret = fn(dcgm_handle, groupId, condition)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmPolicyTrigger(dcgm_handle):
    """Deprecated. Field-policy callbacks evaluate Cache Manager updates automatically."""
    fn = dcgmFP("dcgmPolicyTrigger")
    ret = fn(dcgm_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret

# For v11 and later


def helperDiagCheckReturn_v2(ret, response):
    assert response.version >= dcgm_structs.dcgmDiagResponse_version11, "Expected version %d or later, got %d" % (
        dcgm_structs.dcgmDiagResponse_version11, response.version)
    try:
        dcgm_structs._dcgmCheckReturn(ret)
    except dcgm_structs.DCGMError as e:
        info = ""
        delim = ""
        for err in filter(lambda curErr: curErr.testId == dcgm_structs.DCGM_DIAG_RESPONSE_SYSTEM_ERROR,
                          response.errors[:min(response.numErrors, dcgm_structs.DCGM_DIAG_RESPONSE_ERRORS_MAX)]):
            info = "%s%s%s" % (info, delim, err.msg)
            delim = ", "
        if info:
            # Add error information to the raised exception.
            e.SetAdditionalInfo(info)
            raise e
        else:
            raise

    return response

# For v10 and earlier


def helperDiagCheckReturn_v1(ret, response):
    assert response.version <= dcgm_structs.dcgmDiagResponse_version10, "Expected version %d or earlier, got %d " % (
        dcgm_structs.dcgmDiagResponse_version10, response.version)
    try:
        dcgm_structs._dcgmCheckReturn(ret)
    except dcgm_structs.DCGMError as e:
        if response.systemError.msg != "":
            # Add systemError information to the raised exception.
            import sys
            info = "%s" % response.systemError.msg
            e.SetAdditionalInfo(info)
            raise e
        else:
            raise

    return response


def helperDiagCheckReturn(ret, response):
    if response.version >= dcgm_structs.dcgmDiagResponse_version11:
        return helperDiagCheckReturn_v2(ret, response)
    else:
        return helperDiagCheckReturn_v1(ret, response)


def helperMnDiagCheckReturn(ret, response):
    assert response.version >= dcgm_structs.dcgmMnDiagResponse_version1, "Expected version %d or later, got %d" % (
        dcgm_structs.dcgmMnDiagResponse_version1, response.version)

    try:
        dcgm_structs._dcgmCheckReturn(ret)
    except dcgm_structs.DCGMError as e:
        info = ""
        delim = ""
        # Iterate through all errors up to numErrors or max array size
        for i in range(min(response.numErrors,
                           dcgm_structs.DCGM_MN_DIAG_RESPONSE_ERRORS_MAX)):
            if response.errors[i].msg:
                info = "%s%s%s" % (info, delim, response.errors[i].msg)
                delim = ", "
        if info:
            # Add error information to the raised exception
            e.SetAdditionalInfo(info)
            raise e
        else:
            raise

    return response


@ensure_byte_strings()
def dcgmActionValidate_v2(
        dcgm_handle,
        runDiagInfo,
        runDiagVersion=dcgm_structs.dcgmRunDiag_version10):
    if runDiagVersion in (dcgm_structs.dcgmRunDiag_version7,
                          dcgm_structs.dcgmRunDiag_version8):
        response = dcgm_structs.c_dcgmDiagResponse_v10()
        response.version = dcgm_structs.dcgmDiagResponse_version10
    else:
        response = dcgm_structs.c_dcgmDiagResponse_v12()
        response.version = dcgm_structs.dcgmDiagResponse_version12

    runDiagInfo.version = runDiagVersion
    fn = dcgmFP("dcgmActionValidate_v2")
    ret = fn(dcgm_handle, byref(runDiagInfo), byref(response))

    return helperDiagCheckReturn(ret, response)


@ensure_byte_strings()
def dcgmActionValidate(dcgm_handle, group_id, validate):
    response = dcgm_structs.c_dcgmDiagResponse_v12()
    response.version = dcgm_structs.dcgmDiagResponse_version12

    # Put the group_id and validate into a dcgmRunDiag struct
    runDiagInfo = dcgm_structs.c_dcgmRunDiag_v10()
    runDiagInfo.version = dcgm_structs.dcgmRunDiag_version10
    runDiagInfo.validate = validate
    runDiagInfo.groupId = group_id

    fn = dcgmFP("dcgmActionValidate_v2")
    ret = fn(dcgm_handle, byref(runDiagInfo), byref(response))

    return helperDiagCheckReturn(ret, response)


@ensure_byte_strings()
def dcgmRunDiagnostic(dcgm_handle, group_id, diagLevel):
    response = dcgm_structs.c_dcgmDiagResponse_v12()
    response.version = dcgm_structs.dcgmDiagResponse_version12
    fn = dcgmFP("dcgmRunDiagnostic")
    ret = fn(dcgm_handle, group_id, diagLevel, byref(response))

    return helperDiagCheckReturn(ret, response)


@ensure_byte_strings()
def dcgmRunMnDiagnostic(
        dcgm_handle,
        runMnDiagInfo,
        runMnDiagVersion=dcgm_structs.dcgmRunMnDiag_version2):
    if runMnDiagVersion == dcgm_structs.dcgmRunMnDiag_version1:
        response = dcgm_structs.c_dcgmMnDiagResponse_v1()
        response.version = dcgm_structs.dcgmMnDiagResponse_version1
    else:
        response = dcgm_structs.c_dcgmMnDiagResponse_v2()
        response.version = dcgm_structs.dcgmMnDiagResponse_version2

    runMnDiagInfo.version = runMnDiagVersion
    fn = dcgmFP("dcgmRunMnDiagnostic")
    ret = fn(dcgm_handle, byref(runMnDiagInfo), byref(response))

    return helperMnDiagCheckReturn(ret, response)


@ensure_byte_strings()
def dcgmStopMnDiagnostic(dcgm_handle):
    fn = dcgmFP("dcgmStopMnDiagnostic")
    ret = fn(dcgm_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmWatchPidFields(
        dcgm_handle,
        groupId,
        updateFreq,
        maxKeepAge,
        maxKeepSamples):
    fn = dcgmFP("dcgmWatchPidFields")
    ret = fn(dcgm_handle, groupId, c_int64(updateFreq),
             c_double(maxKeepAge), c_int32(maxKeepSamples))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmGetPidInfo(dcgm_handle, groupId, pid, version=dcgm_structs.dcgmPidInfo_version2):
    """Return legacy units by default, or base units with version3."""
    fn = dcgmFP("dcgmGetPidInfo")
    if version == dcgm_structs.dcgmPidInfo_version2:
        pidInfo = dcgm_structs.c_dcgmPidInfo_v2()
    elif version == dcgm_structs.dcgmPidInfo_version3:
        pidInfo = dcgm_structs.c_dcgmPidInfo_v3()
    else:
        raise dcgm_structs.DCGMError(dcgm_structs.DCGM_ST_VER_MISMATCH)

    pidInfo.version = version
    pidInfo.pid = pid

    ret = fn(dcgm_handle, groupId, byref(pidInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return pidInfo


@ensure_byte_strings()
def dcgmGetDeviceTopology(dcgm_handle, gpuId):
    devtopo = dcgm_structs.c_dcgmDeviceTopology_v2()
    devtopo.version = dcgm_structs.dcgmDeviceTopology_version2
    fn = dcgmFP("dcgmGetDeviceTopology")
    ret = fn(dcgm_handle, gpuId, byref(devtopo))
    dcgm_structs._dcgmCheckReturn(ret)
    return devtopo


@ensure_byte_strings()
def dcgmGetGroupTopology(dcgm_handle, groupId):
    grouptopo = dcgm_structs.c_dcgmGroupTopology_v2()
    grouptopo.version = dcgm_structs.dcgmGroupTopology_version2
    fn = dcgmFP("dcgmGetGroupTopology")
    ret = fn(dcgm_handle, groupId, byref(grouptopo))
    dcgm_structs._dcgmCheckReturn(ret)
    return grouptopo


@ensure_byte_strings()
def dcgmWatchJobFields(
        dcgm_handle,
        groupId,
        updateFreq,
        maxKeepAge,
        maxKeepSamples):
    fn = dcgmFP("dcgmWatchJobFields")
    ret = fn(dcgm_handle, groupId, c_int64(updateFreq),
             c_double(maxKeepAge), c_int32(maxKeepSamples))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmJobStartStats(dcgm_handle, groupId, jobid):
    fn = dcgmFP("dcgmJobStartStats")
    ret = fn(dcgm_handle, groupId, jobid)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmJobStopStats(dcgm_handle, jobid):
    fn = dcgmFP("dcgmJobStopStats")
    ret = fn(dcgm_handle, jobid)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmJobGetStats(dcgm_handle, jobid):
    fn = dcgmFP("dcgmJobGetStats")
    jobInfo = dcgm_structs.c_dcgmJobInfo_v3()

    jobInfo.version = dcgm_structs.dcgmJobInfo_version3

    ret = fn(dcgm_handle, jobid, byref(jobInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return jobInfo


@ensure_byte_strings()
def dcgmJobRemove(dcgm_handle, jobid):
    fn = dcgmFP("dcgmJobRemove")
    ret = fn(dcgm_handle, jobid)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmJobRemoveAll(dcgm_handle):
    fn = dcgmFP("dcgmJobRemoveAll")
    ret = fn(dcgm_handle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmIntrospectGetHostengineMemoryUsage(dcgm_handle, waitIfNoData=True):
    fn = dcgmFP("dcgmIntrospectGetHostengineMemoryUsage")

    memInfo = dcgm_structs.c_dcgmIntrospectMemory_v1()
    memInfo.version = dcgm_structs.dcgmIntrospectMemory_version1

    ret = fn(dcgm_handle, byref(memInfo), waitIfNoData)
    dcgm_structs._dcgmCheckReturn(ret)
    return memInfo


@ensure_byte_strings()
def dcgmIntrospectGetHostengineCpuUtilization(dcgm_handle, waitIfNoData=True):
    fn = dcgmFP("dcgmIntrospectGetHostengineCpuUtilization")

    cpuUtil = dcgm_structs.c_dcgmIntrospectCpuUtil_v1()
    cpuUtil.version = dcgm_structs.dcgmIntrospectCpuUtil_version1

    ret = fn(dcgm_handle, byref(cpuUtil), waitIfNoData)
    dcgm_structs._dcgmCheckReturn(ret)
    return cpuUtil


@ensure_byte_strings()
def dcgmEntityGetLatestValues(dcgmHandle, entityGroup, entityId, fieldIds):
    fn = dcgmFP("dcgmEntityGetLatestValues")
    field_values = (dcgm_structs.c_dcgmFieldValue_v1 * len(fieldIds))()
    id_values = (c_uint16 * len(fieldIds))(*fieldIds)
    ret = fn(dcgmHandle, c_uint(entityGroup), dcgm_fields.c_dcgm_field_eid_t(
        entityId), id_values, c_uint(len(fieldIds)), field_values)
    dcgm_structs._dcgmCheckReturn(ret)
    return field_values


@ensure_byte_strings()
def dcgmEntitiesGetLatestValues(dcgmHandle, entities, fieldIds, flags):
    fn = dcgmFP("dcgmEntitiesGetLatestValues")
    numFvs = len(fieldIds) * len(entities)
    field_values = (dcgm_structs.c_dcgmFieldValue_v2 * numFvs)()
    entities_values = (dcgm_structs.c_dcgmGroupEntityPair_t *
                       len(entities))(*entities)
    field_id_values = (c_uint16 * len(fieldIds))(*fieldIds)
    ret = fn(dcgmHandle, entities_values, c_uint(len(entities)),
             field_id_values, c_uint(len(fieldIds)), flags, field_values)
    dcgm_structs._dcgmCheckReturn(ret)
    return field_values


@ensure_byte_strings()
def dcgmSelectGpusByTopology(dcgmHandle, inputGpuIds, numGpus, hintFlags):
    fn = dcgmFP("dcgmSelectGpusByTopology")
    outputGpuIds = c_int64()
    ret = fn(dcgmHandle, c_uint64(inputGpuIds), c_uint32(
        numGpus), byref(outputGpuIds), c_uint64(hintFlags))
    dcgm_structs._dcgmCheckReturn(ret)
    return outputGpuIds


@ensure_byte_strings()
def dcgmGetFieldSummary(
        dcgmHandle,
        fieldId,
        entityGroupType,
        entityId,
        summaryMask,
        startTime,
        endTime):
    fn = dcgmFP("dcgmGetFieldSummary")
    request = dcgm_structs.c_dcgmFieldSummaryRequest_v1()
    request.version = dcgm_structs.dcgmFieldSummaryRequest_version1
    request.fieldId = fieldId
    request.entityGroupType = entityGroupType
    request.entityId = entityId
    request.summaryTypeMask = summaryMask
    request.startTime = startTime
    request.endTime = endTime
    ret = fn(dcgmHandle, byref(request))
    dcgm_structs._dcgmCheckReturn(ret)
    return request


@ensure_byte_strings()
def dcgmModuleDenylist(dcgmHandle, moduleId):
    fn = dcgmFP("dcgmModuleDenylist")
    ret = fn(dcgmHandle, c_uint32(moduleId))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmModuleGetStatuses(dcgmHandle):
    moduleStatuses = dcgm_structs.c_dcgmModuleGetStatuses_v1()
    moduleStatuses.version = dcgm_structs.dcgmModuleGetStatuses_version1
    fn = dcgmFP("dcgmModuleGetStatuses")
    ret = fn(dcgmHandle, byref(moduleStatuses))
    dcgm_structs._dcgmCheckReturn(ret)
    return moduleStatuses


@ensure_byte_strings()
def dcgmModuleIdToName(moduleId):
    """
    Map a dcgmModuleId_t to its string name.
    """
    fn = dcgmFP("dcgmModuleIdToName")
    namePtr = c_char_p()
    ret = fn(c_uint32(moduleId), byref(namePtr))
    dcgm_structs._dcgmCheckReturn(ret)

    if not bool(namePtr):
        raise RuntimeError(f"No name found for module id {moduleId}")

    return namePtr.value.decode('utf-8')


@ensure_byte_strings()
def dcgmProfGetSupportedMetricGroups(dcgmHandle, gpuId):
    msg = dcgm_structs.c_dcgmProfGetMetricGroups_v3()
    msg.version = dcgm_structs.dcgmProfGetMetricGroups_version3
    msg.gpuId = gpuId
    fn = dcgmFP("dcgmProfGetSupportedMetricGroups")
    ret = fn(dcgmHandle, byref(msg))
    dcgm_structs._dcgmCheckReturn(ret)
    return msg


@ensure_byte_strings()
def dcgmProfPause(dcgmHandle):
    fn = dcgmFP("dcgmProfPause")
    ret = fn(dcgmHandle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmProfResume(dcgmHandle):
    fn = dcgmFP("dcgmProfResume")
    ret = fn(dcgmHandle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmVersionInfo():
    msg = dcgm_structs.c_dcgmVersionInfo_v2()
    msg.version = dcgm_structs.dcgmVersionInfo_version2
    fn = dcgmFP("dcgmVersionInfo")
    ret = fn(byref(msg))
    dcgm_structs._dcgmCheckReturn(ret)
    return msg


@ensure_byte_strings()
def dcgmHostengineVersionInfo(dcgmHandle):
    msg = dcgm_structs.c_dcgmVersionInfo_v2()
    msg.version = dcgm_structs.dcgmVersionInfo_version2
    fn = dcgmFP("dcgmHostengineVersionInfo")
    ret = fn(dcgmHandle, byref(msg))
    dcgm_structs._dcgmCheckReturn(ret)
    return msg


@ensure_byte_strings()
def dcgmHostengineSetLoggingSeverity(dcgmHandle, logger, severity):
    msg = dcgm_structs.c_dcgmSettingsSetLoggingSeverity_v2()
    msg.version = dcgm_structs.dcgmSettingsSetLoggingSeverity_version2
    msg.targetLogger = logger
    msg.targetSeverity = severity
    fn = dcgmFP("dcgmHostengineSetLoggingSeverity")
    ret = fn(dcgmHandle, byref(msg))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmHostengineIsHealthy(dcgmHandle):
    heHealth = dcgm_structs.c_dcgmHostengineHealth_v1()
    heHealth.version = dcgm_structs.dcgmHostengineHealth_version1
    fn = dcgmFP("dcgmHostengineIsHealthy")
    ret = fn(dcgmHandle, byref(heHealth))
    dcgm_structs._dcgmCheckReturn(ret)
    return heHealth


@ensure_byte_strings()
def dcgmPowerProfileIdToName(profileId):
    """
    Map a dcgmPowerProfileType_t to its string name.
    """
    fn = dcgmFP("dcgmPowerProfileIdToName")
    namePtr = c_char_p()
    ret = fn(c_uint32(profileId), byref(namePtr))
    dcgm_structs._dcgmCheckReturn(ret)

    if not bool(namePtr):
        raise RuntimeError(f"No name found for power profile id {profileId}")

    return namePtr.value.decode('utf-8')


@ensure_byte_strings()
def dcgmConfigSetWorkloadPowerProfile(dcgmHandle, workloadPowerProfile):
    fn = dcgmFP("dcgmConfigSetWorkloadPowerProfile")
    ret = fn(dcgmHandle, byref(workloadPowerProfile))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmDiagSendHeartbeat(dcgmHandle):
    fn = dcgmFP("dcgmDiagSendHeartbeat")
    ret = fn(dcgmHandle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmHostengineEnvironmentVariableInfo(dcgmHandle, envVarInfo):
    fn = dcgmFP("dcgmHostengineEnvironmentVariableInfo")
    ret = fn(dcgmHandle, byref(envVarInfo))
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


def dcgmAttachDriver(dcgmHandle):
    fn = dcgmFP("dcgmAttachDriver")
    ret = fn(dcgmHandle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret


@ensure_byte_strings()
def dcgmDetachDriver(dcgmHandle):
    fn = dcgmFP("dcgmDetachDriver")
    ret = fn(dcgmHandle)
    dcgm_structs._dcgmCheckReturn(ret)
    return ret

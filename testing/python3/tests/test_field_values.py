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

import pydcgm
import dcgm_field_helpers
import dcgm_structs
import dcgm_structs_internal
import dcgm_agent
import dcgm_agent_internal
import logger
import test_utils
from test_globals import DCGM_ALT_PORT_B
import dcgm_fields
import dcgm_fields_internal
import dcgm_nvml
import dcgmvalue
import nvidia_smi_utils
import socket
import struct
import time
import ctypes
import apps
from dcgm_structs import dcgmExceptionClass
from _test_helpers import skip_test_if_no_dcgm_nvml
import nvml_injection
import nvml_injection_structs
import dcgm_nvml
import utils
import os
import DcgmGroup
from ctypes import *
from dcgm_field_injection_helpers import inject_nvml_value, inject_value
import dcgm_field_injection_helpers

_DCGM_PROTO_MAGIC = 0xadbcbcad
_DCGM_PROTO_MAX_MESSAGE_SIZE = 4 * 1024 * 1024
_DCGM_MSG_MODULE_COMMAND = 0x0300
_DCGM_CORE_SR_ENTITIES_GET_LATEST_VALUES_V3 = 63
_DCGM_CORE_MSG_ENTITIES_GET_LATEST_VALUES_VERSION3 = 0x3400134
_DCGM_VERSION_SIZE_MASK = 0x00ffffff
_DCGM_MESSAGE_HEADER = struct.Struct("<IIiii")
_DCGM_MODULE_COMMAND_HEADER = struct.Struct("<IIIIII")
_DCGM_GROUP_ENTITY_PAIR = struct.Struct("<II")
_DCGM_BUFFERED_FV_MIN_ENTRY_SIZE = 32
_RAW_MODULE_COMMAND_TEST_PORT = DCGM_ALT_PORT_B
_SAMPLES_BUFFER_SIZE_V2 = 4186112
_LATEST_VALUES_V3_HEADER_LENGTH = (
    _DCGM_CORE_MSG_ENTITIES_GET_LATEST_VALUES_VERSION3 & _DCGM_VERSION_SIZE_MASK
) - _SAMPLES_BUFFER_SIZE_V2
_LATEST_VALUES_V3_CMD_RET_OFFSET = _LATEST_VALUES_V3_HEADER_LENGTH - 8
_LATEST_VALUES_V3_BUFFER_SIZE_OFFSET = _LATEST_VALUES_V3_HEADER_LENGTH - 4
_LATEST_VALUES_V3_DISPATCH_BUFFER_CAPACITY = _DCGM_PROTO_MAX_MESSAGE_SIZE - \
    _LATEST_VALUES_V3_HEADER_LENGTH

g_profilingFieldIds = []

g_profilingFieldIds.extend(range(
    dcgm_fields.DCGM_FI_PROF_HOSTMEM_CACHE_HIT_RATIO,
    dcgm_fields.DCGM_FI_PROF_PEERMEM_CACHE_MISS_RATIO + 1))

for fieldId in range(
        dcgm_fields_internal.DCGM_FI_PROF_FIELD_FIRST_ID,
        dcgm_fields_internal.DCGM_FI_PROF_FIELD_LAST_ID + 1):
    g_profilingFieldIds.append(fieldId)
for fieldId in range(
        dcgm_fields_internal.DCGM_FI_PROF_NVLINK_THROUGHPUT_PER_LINK_FIRST_ID,
        dcgm_fields_internal.DCGM_FI_PROF_NVLINK_THROUGHPUT_PER_LINK_LAST_ID + 1):
    g_profilingFieldIds.append(fieldId)
for fieldId in range(
        dcgm_fields.DCGM_FI_DEV_CPU_UTIL_RATIO,
        dcgm_fields.DCGM_FI_DEV_CPU_MODEL + 1):
    g_profilingFieldIds.append(fieldId)
for fieldId in range(
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL + 1):
    g_profilingFieldIds.append(fieldId)
for fieldId in range(
        dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_FIRST_ID,
        dcgm_fields.DCGM_FI_DEV_CONNECTX_PCI_BUS_ID + 1):
    g_profilingFieldIds.append(fieldId)
for fieldId in range(
        dcgm_fields.DCGM_FI_DEV_C2C_LINK_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN_NS + 1):
    g_profilingFieldIds.append(fieldId)


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_embedded_host_engine()
@test_utils.run_with_injection_gpus(1)
def test_dcgm_field_values_since_agent(handle, gpuIds):

    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetEmptyGroup("test1")
    # Add first GPU to the group
    gpuId = gpuIds[0]
    groupObj.AddGpu(gpuId)
    gpuIds = groupObj.GetGpuIds()  # Only reference GPUs we are testing against

    expectedValueCount = 0

    # Make a base value that is good for starters
    fvGood = dcgm_structs_internal.c_dcgmInjectFieldValue_v1()
    fvGood.version = dcgm_structs_internal.dcgmInjectFieldValue_version1
    fvGood.fieldId = dcgm_fields.DCGM_FI_DEV_BOARD_POWER_WATTS
    fvGood.status = 0
    fvGood.fieldType = ord(dcgm_fields.DCGM_FT_DOUBLE)
    fvGood.ts = test_utils.get_usec_since_1970()
    fvGood.value.dbl = 100.0

    fieldGroupObj = pydcgm.DcgmFieldGroup(
        handleObj, "my_field_group", [fvGood.fieldId, ])

    # This will throw an exception if it fails
    dcgm_agent_internal.dcgmInjectFieldValue(handle, gpuId, fvGood)
    expectedValueCount += 1

    operationMode = dcgm_structs.DCGM_OPERATION_MODE_AUTO  # Todo: Read from handleObj
    updateFreq = 1000000
    maxKeepAge = 86400.0
    maxKeepSamples = 0
    fieldWatcher = dcgm_field_helpers.DcgmFieldGroupWatcher(
        handle,
        groupObj.GetId(),
        fieldGroupObj,
        operationMode,
        updateFreq,
        maxKeepAge,
        maxKeepSamples,
        0)

    # Using injected GPUs, so don't increment expectedValueCount here anymore

    assert len(fieldWatcher.values[gpuId][fvGood.fieldId]) == expectedValueCount, "%d != %d" % (
        len(fieldWatcher.values[gpuId][fvGood.fieldId]), expectedValueCount)
    # Cheat a bit by getting nextSinceTimestamp from the fieldWatcher. We are trying to
    # insert after the last time records were read
    nextSinceTimestamp = fieldWatcher._nextSinceTimestamp

    # insert more than one value at a time so we can track
    for numValuesPerLoop in range(0, 10):

        fvGood.ts = nextSinceTimestamp

        for i in range(numValuesPerLoop):
            if i > 0:
                fvGood.ts += 1
            fvGood.value.dbl += 0.1
            dcgm_agent_internal.dcgmInjectFieldValue(handle, gpuId, fvGood)
            expectedValueCount += 1

        newValueCount = fieldWatcher.GetAllSinceLastCall()
        nextSinceTimestamp = fieldWatcher._nextSinceTimestamp

        assert nextSinceTimestamp != 0, "Got 0 nextSinceTimestamp"

        # A field value is always returned. If no data exists, then a single
        # field value is returned with status set to NO DATA
        if numValuesPerLoop == 0:
            assert newValueCount == 1, "newValueCount %d != 1" % newValueCount
        else:
            assert newValueCount == numValuesPerLoop, "newValueCount %d != numValuesPerLoop %d" % (
                newValueCount, numValuesPerLoop)


def helper_dcgm_values_since(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetDefaultGroup()
    gpuId = gpuIds[0]

    # Should be a field id in fieldCollectionId
    fieldId = dcgm_fields.DCGM_FI_DEV_GPU_BRAND

    fieldGroupObj = pydcgm.DcgmFieldGroup(
        handleObj, "my_field_group", [fieldId, ])

    operationMode = dcgm_structs.DCGM_OPERATION_MODE_AUTO  # Todo: Read from handleObj
    updateFreq = 100000
    maxKeepAge = 86400.0
    maxKeepSamples = 0
    # Watch and read initial values
    fieldWatcher = dcgm_field_helpers.DcgmFieldGroupWatcher(
        handle,
        groupObj.GetId(),
        fieldGroupObj,
        operationMode,
        updateFreq,
        maxKeepAge,
        maxKeepSamples,
        0)

    firstReadSize = len(fieldWatcher.values[gpuId][fieldId])
    assert firstReadSize > 0, "Expected values after first read. Got 0"

    # Sleep for 2x update freq to allow an update to occur
    sleepFor = (updateFreq / 1000000.0) * 2
    time.sleep(sleepFor)

    numRead = fieldWatcher.GetAllSinceLastCall()
    secondReadSize = len(fieldWatcher.values[gpuId][fieldId])

    assert fieldWatcher._nextSinceTimestamp != 0, "Expected nonzero nextSinceTimestamp"
    assert numRead > 0, "Expected callbacks to be called from dcgmEngineGetValuesSince"
    assert secondReadSize > firstReadSize, "Expected more records. 2nd %d. 1st %d" % (
        secondReadSize, firstReadSize)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_values_since_agent(handle, gpuIds):
    helper_dcgm_values_since(handle, gpuIds)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgm_values_since_remote(handle, gpuIds):
    helper_dcgm_values_since(handle, gpuIds)


def helper_dcgm_values_since_entities(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetDefaultGroup()
    entityId = gpuIds[0]
    entityGroupId = dcgm_fields.DCGM_FE_GPU

    # Should be a field id in fieldCollectionId
    fieldId = dcgm_fields.DCGM_FI_DEV_GPU_BRAND

    fieldGroupObj = pydcgm.DcgmFieldGroup(
        handleObj, "my_field_group", [fieldId, ])

    operationMode = dcgm_structs.DCGM_OPERATION_MODE_AUTO  # Todo: Read from handleObj
    updateFreq = 100000
    maxKeepAge = 86400.0
    maxKeepSamples = 0
    # Watch and read initial values
    fieldWatcher = dcgm_field_helpers.DcgmFieldGroupEntityWatcher(
        handle,
        groupObj.GetId(),
        fieldGroupObj,
        operationMode,
        updateFreq,
        maxKeepAge,
        maxKeepSamples,
        0)

    firstReadSize = len(fieldWatcher.values[entityGroupId][entityId][fieldId])
    assert firstReadSize > 0, "Expected values after first read. Got 0"

    # Sleep for 2x update freq to allow an update to occur
    sleepFor = (updateFreq / 1000000.0) * 2
    time.sleep(sleepFor)

    numRead = fieldWatcher.GetAllSinceLastCall()
    secondReadSize = len(fieldWatcher.values[entityGroupId][entityId][fieldId])

    assert fieldWatcher._nextSinceTimestamp != 0, "Expected nonzero nextSinceTimestamp"
    assert numRead > 0, "Expected callbacks to be called from dcgmEngineGetValuesSince"
    assert secondReadSize > firstReadSize, "Expected more records. 2nd %d. 1st %d" % (
        secondReadSize, firstReadSize)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_values_since_entities_agent(handle, gpuIds):
    helper_dcgm_values_since_entities(handle, gpuIds)


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
def test_dcgm_values_since_entities_remote(handle, gpuIds):
    helper_dcgm_values_since_entities(handle, gpuIds)


def helper_dcgm_entity_get_latest_values(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetDefaultGroup()
    gpuId = gpuIds[0]

    fieldIds = [dcgm_fields.DCGM_FI_DEV_GPU_BRAND,
                dcgm_fields.DCGM_FI_DEV_GPU_TEMP_CELSIUS]
    fieldGroupObj = pydcgm.DcgmFieldGroup(
        handleObj, "my_field_group", fieldIds)

    updateFreq = 100000
    maxKeepAge = 86400.0
    maxKeepSamples = 0

    groupObj.samples.WatchFields(
        fieldGroupObj, updateFreq, maxKeepAge, maxKeepSamples)

    # Make sure our new fields have updated
    systemObj.UpdateAllFields(True)

    fieldValues = dcgm_agent.dcgmEntityGetLatestValues(
        handle, dcgm_fields.DCGM_FE_GPU, gpuId, fieldIds)

    for i, fieldValue in enumerate(fieldValues):
        logger.info(str(fieldValue))
        assert (fieldValue.version != 0), "idx %d Version was 0" % i
        assert (fieldValue.fieldId == fieldIds[i]), "idx %d fieldValue.fieldId %d != fieldIds[i] %d" % (
            i, fieldValue.fieldId, fieldIds[i])
        assert (fieldValue.status == dcgm_structs.DCGM_ST_OK), "idx %d status was %d" % (
            i, fieldValue.status)
        assert (fieldValue.ts != 0), "idx %d timestamp was 0" % i


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
@test_utils.run_only_with_nvml()
def test_dcgm_entity_get_latest_values_embedded(handle, gpuIds):
    helper_dcgm_entity_get_latest_values(handle, gpuIds)


'''
Verify that the returned field values match the requested ones for dcgmEntitiesGetLatestValues
'''


def helper_validate_entities_latest_values_request(handle, gpuIds, fieldIds):
    entityPairList = []
    responses = {}

    for gpuId in gpuIds:
        entityPairList.append(dcgm_structs.c_dcgmGroupEntityPair_t(
            dcgm_fields.DCGM_FE_GPU, gpuId))
        for fieldId in fieldIds:
            dictKey = "%d:%d:%d" % (dcgm_fields.DCGM_FE_GPU, gpuId, fieldId)
            responses[dictKey] = 0  # 0 responses so far

    flags = dcgm_structs.DCGM_FV_FLAG_LIVE_DATA
    fieldValues = dcgm_agent.dcgmEntitiesGetLatestValues(
        handle, entityPairList, fieldIds, flags)

    for i, fieldValue in enumerate(fieldValues):
        logger.info(str(fieldValue))
        assert (fieldValue.version == dcgm_structs.dcgmFieldValue_version2), "idx %d Version was x%X. not x%X" % (
            i, fieldValue.version, dcgm_structs.dcgmFieldValue_version2)
        dictKey = "%d:%d:%d" % (fieldValue.entityGroupId,
                                fieldValue.entityId, fieldValue.fieldId)
        assert dictKey in responses and responses[dictKey] == 0, "Mismatch on dictKey %s. Responses: %s" % (
            dictKey, str(responses))
        assert (fieldValue.status == dcgm_structs.DCGM_ST_OK), "idx %d status was %d" % (
            i, fieldValue.status)
        assert (fieldValue.ts != 0), "idx %d timestamp was 0" % i
        assert (fieldValue.unused == 0), "idx %d unused was %d" % (
            i, fieldValue.unused)
        responses[dictKey] += 1


def helper_dcgm_entities_get_latest_values(handle, gpuIds):
    # Request various combinations of DCGM field IDs. We're mixing field IDs that
    # have NVML mappings and those that don't in order to try and cause
    # failures

    # First, just field IDs that don't have mappings
    nonMappedFieldIds = [dcgm_fields.DCGM_FI_DEV_GPU_BRAND,
                         dcgm_fields.DCGM_FI_DEV_GPU_TEMP_CELSIUS,
                         dcgm_fields.DCGM_FI_DEV_SM_CLOCK,
                         dcgm_fields.DCGM_FI_DEV_MEM_CLOCK,
                         dcgm_fields.DCGM_FI_DEV_VIDEO_CLOCK]

    fieldIds = nonMappedFieldIds
    helper_validate_entities_latest_values_request(handle, gpuIds, fieldIds)

    # Now just field IDs that have mappings
    fieldIds = []
    for fieldId in range(
            dcgm_fields.DCGM_FI_DEV_ECC_SBE_VOL_TOTAL,
            dcgm_fields.DCGM_FI_DEV_ECC_DBE_AGG_TEX):
        fieldIds.append(fieldId)
    helper_validate_entities_latest_values_request(handle, gpuIds, fieldIds)

    # Now a mix of both
    fieldIds = []
    for i in range(len(nonMappedFieldIds)):
        fieldIds.append(nonMappedFieldIds[i])
        fieldIds.append(i + dcgm_fields.DCGM_FI_DEV_ECC_SBE_VOL_TOTAL)
    helper_validate_entities_latest_values_request(handle, gpuIds, fieldIds)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_entities_get_latest_values_embedded(handle, gpuIds):
    helper_dcgm_entities_get_latest_values(handle, gpuIds)


def _recv_exact(sock, numBytes):
    data = bytearray()
    while len(data) < numBytes:
        chunk = sock.recv(numBytes - len(data))
        assert chunk, "Hostengine closed the raw module-command socket before sending a complete response"
        data.extend(chunk)
    return bytes(data)


def _send_raw_module_command(port, moduleCommand):
    requestId = 1
    header = _DCGM_MESSAGE_HEADER.pack(
        _DCGM_PROTO_MAGIC,
        requestId,
        len(moduleCommand),
        _DCGM_MSG_MODULE_COMMAND,
        dcgm_structs.DCGM_ST_OK)

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.settimeout(30.0)
        sock.sendall(header + moduleCommand)

        responseHeader = _recv_exact(sock, _DCGM_MESSAGE_HEADER.size)
        msgId, responseRequestId, responseLength, msgType, status = _DCGM_MESSAGE_HEADER.unpack(
            responseHeader)

        assert msgId == _DCGM_PROTO_MAGIC, "Unexpected response magic x%X" % msgId
        assert responseRequestId == requestId, "%d != %d" % (
            responseRequestId, requestId)
        assert msgType == _DCGM_MSG_MODULE_COMMAND, "Unexpected response type x%X" % msgType
        assert responseLength <= _DCGM_PROTO_MAX_MESSAGE_SIZE, "%d > %d" % (
            responseLength, _DCGM_PROTO_MAX_MESSAGE_SIZE)

        return status, _recv_exact(sock, responseLength)


def _make_latest_values_v3_prefix_request(gpuId):
    fieldIds = [dcgm_fields.DCGM_FI_DEV_GPU_TEMP_CELSIUS] * \
        dcgm_structs.DCGM_MAX_FIELD_IDS_PER_FIELD_GROUP
    numEntities = _SAMPLES_BUFFER_SIZE_V2 // (
        len(fieldIds) * _DCGM_BUFFERED_FV_MIN_ENTRY_SIZE)

    assert numEntities == 1022, "%d != 1022" % numEntities
    assert numEntities * \
        len(fieldIds) * _DCGM_BUFFERED_FV_MIN_ENTRY_SIZE == _SAMPLES_BUFFER_SIZE_V2
    assert _SAMPLES_BUFFER_SIZE_V2 > _LATEST_VALUES_V3_DISPATCH_BUFFER_CAPACITY

    entities = _DCGM_GROUP_ENTITY_PAIR.pack(
        dcgm_fields.DCGM_FE_GPU, gpuId) * numEntities
    entities += b'\0' * (_DCGM_GROUP_ENTITY_PAIR.size *
                         (dcgm_structs.DCGM_GROUP_MAX_ENTITIES_V2 - numEntities))
    fieldIdList = struct.pack("<%dH" % len(fieldIds), *fieldIds)

    evPrefix = b''.join((
        struct.pack("<I", 0),
        entities,
        struct.pack("<I", numEntities),
        struct.pack("<I", 0),
        fieldIdList,
        struct.pack("<I", len(fieldIds)),
        struct.pack("<I", 0),
        struct.pack("<I", 0),
        struct.pack("<I", 0),
    ))

    moduleCommandLength = _DCGM_MODULE_COMMAND_HEADER.size + len(evPrefix)
    moduleHeader = _DCGM_MODULE_COMMAND_HEADER.pack(
        moduleCommandLength,
        dcgm_structs.DcgmModuleIdCore,
        _DCGM_CORE_SR_ENTITIES_GET_LATEST_VALUES_V3,
        0,
        0,
        _DCGM_CORE_MSG_ENTITIES_GET_LATEST_VALUES_VERSION3)

    moduleCommand = moduleHeader + evPrefix
    assert len(moduleCommand) == _LATEST_VALUES_V3_HEADER_LENGTH, "%d != %d" % (
        len(moduleCommand), _LATEST_VALUES_V3_HEADER_LENGTH)
    return moduleCommand


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(
    20, heArgs=['--port', str(DCGM_ALT_PORT_B)], port=DCGM_ALT_PORT_B)
@test_utils.run_with_injection_gpus(1)
def test_dcgm_entities_get_latest_values_v3_reports_insufficient_size_at_dispatch_limit(handle, gpuIds):
    dcgm_agent_internal.dcgmWatchFieldValue(
        handle, gpuIds[0], dcgm_fields.DCGM_FI_DEV_GPU_TEMP_CELSIUS, 1000000, 3600.0, 1)
    dcgm_agent.dcgmUpdateAllFields(handle, 1)

    moduleCommand = _make_latest_values_v3_prefix_request(gpuIds[0])
    status, response = _send_raw_module_command(
        _RAW_MODULE_COMMAND_TEST_PORT, moduleCommand)

    assert status == dcgm_structs.DCGM_ST_OK, "%d != %d" % (
        status, dcgm_structs.DCGM_ST_OK)
    assert len(response) >= _LATEST_VALUES_V3_HEADER_LENGTH, "%d < %d" % (
        len(response), _LATEST_VALUES_V3_HEADER_LENGTH)

    cmdRet = struct.unpack_from(
        "<i", response, _LATEST_VALUES_V3_CMD_RET_OFFSET)[0]
    bufferSize = struct.unpack_from(
        "<I", response, _LATEST_VALUES_V3_BUFFER_SIZE_OFFSET)[0]

    assert cmdRet == dcgm_structs.DCGM_ST_INSUFFICIENT_SIZE, "%d != %d; bufferSize=%d" % (
        cmdRet, dcgm_structs.DCGM_ST_INSUFFICIENT_SIZE, bufferSize)

# Skip this test when running in injection-only mode


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
# This test relies on accounting data, which doesn't work with MIG mode
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_cuda_gpus()
def test_dcgm_live_accounting_data(handle, gpuIds):
    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")

    gpuId = gpuIds[0]

    # Get the busid of the GPU
    fieldId = dcgm_fields.DCGM_FI_DEV_PCI_BUS_ID
    updateFreq = 1000000
    maxKeepAge = 3600.0  # one hour
    maxKeepEntries = 0  # no limit
    dcgm_agent_internal.dcgmWatchFieldValue(
        handle, gpuId, fieldId, updateFreq, maxKeepAge, maxKeepEntries)
    dcgm_agent.dcgmUpdateAllFields(handle, 1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                              fieldId,])
    busId = values[0].value.str

    fieldId = dcgm_fields.DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS
    updateFreq = 100000
    maxKeepAge = 3600.0  # one hour
    maxKeepEntries = 0  # no limit

    try:
        dcgm_agent_internal.dcgmWatchFieldValue(
            handle, gpuId, fieldId, updateFreq, maxKeepAge, maxKeepEntries)
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_REQUIRES_ROOT) as e:
        test_utils.skip_test(
            "Skipping test for non-root due to accounting mode not being watched ahead of time.")
        return  # Nothing further to do for non-root without accounting data

    # Start a cuda app so we have something to accounted
    appTimeout = 1000
    appParams = ["--ctxCreate", busId,
                 "--busyGpu", busId, str(appTimeout),
                 "--ctxDestroy", busId]
    app = apps.CudaCtxCreateAdvancedApp(
        appParams, env=test_utils.get_cuda_visible_devices_env(handle, gpuId))
    app.start(appTimeout * 2)
    appPid = app.getpid()

    # Force an update
    dcgm_agent.dcgmUpdateAllFields(handle, 1)

    app.wait()

    # Wait for RM to think the app has exited. Querying immediately after
    # app.wait() did not work
    time.sleep(3.0)

    # Force an update after app exits
    dcgm_agent.dcgmUpdateAllFields(handle, 1)

    maxCount = 2000  # Current accounting buffer is 1920
    startTs = 0
    endTs = 0
    values = dcgm_agent_internal.dcgmGetMultipleValuesForField(
        handle,
        gpuId,
        fieldId,
        maxCount,
        startTs,
        endTs,
        dcgm_structs.DCGM_ORDER_ASCENDING)

    foundOurPid = False

    # There could be multiple accounted processes in our data structure. Look
    # for the PID we just ran
    for value in values:
        accStats = dcgm_structs.c_dcgmDevicePidAccountingStats_v1()
        ctypes.memmove(ctypes.addressof(accStats),
                       value.value.blob, accStats.FieldsSizeof())

        if appPid == accStats.pid:
            # Found it!
            foundOurPid = True
            break

    assert foundOurPid, "Did not find app PID of %d in list of %d PIDs for gpuId %d" % (
        appPid, len(values), gpuId)


def helper_dcgm_values_pid_stats(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetEmptyGroup("test1")

    # Add first GPU to the group (only need single GPU)
    gpuId = gpuIds[0]
    groupObj.AddGpu(gpuId)
    busId = _get_gpu_bus_id(gpuId, handle)

    # watch the process info fields
    if utils.is_root():
        groupObj.stats.WatchPidFields(
            updateFreq=100000, maxKeepAge=3600, maxKeepSamples=0)
    else:
        try:
            groupObj.stats.WatchPidFields(
                updateFreq=100000, maxKeepAge=3600, maxKeepSamples=0)
        except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_REQUIRES_ROOT) as e:
            return

    # Start a cuda app so we have something to accounted
    # Start a 2nd app that will appear in the compute app list
    appTimeout = 5000
    app = _create_cuda_app_for_pid_stats(handle, busId, appTimeout, gpuId)
    app2 = _create_cuda_app_for_pid_stats(handle, busId, appTimeout, gpuId)
    app3 = _create_cuda_assert_app_for_pid_stats(
        handle, busId, appTimeout, gpuId)

    app.wait()
    app2.wait()
    app3.wait()
    app3.terminate()
    app3.validate()

    # Wait for RM to think the app has exited. Querying immediately after
    # app.wait() did not work
    time.sleep(3.0)

    _assert_pid_utilization_rate(systemObj, groupObj, app.getpid())
    _assert_other_compute_pid_seen(
        systemObj, groupObj, app.getpid(), app2.getpid())
    _assert_pid_cuda_assert_occurence(systemObj, groupObj, app.getpid())


def _assert_pid_cuda_assert_occurence(dcgmSystem, dcgmGroup, appPid):
    ''' Force an update and verifies that a xid error occurred during the life of the process '''
    dcgmSystem.UpdateAllFields(1)
    pidInfo = dcgmGroup.stats.GetPidInfo(appPid)

    assert pidInfo.summary.numXidCriticalErrors > 0, "At least one Xid error should have been caught, but (%d) were found" % pidInfo.summary.numXidCriticalErrors

    for index in range(pidInfo.summary.numXidCriticalErrors):
        assert pidInfo.summary.xidCriticalErrorsTs[
            index] != 0, "Unable to find a valid timestamp for the Xid Error %d" % index
        logger.debug("Xid Timestamp: " +
                     str(pidInfo.summary.xidCriticalErrorsTs[index]))


def _assert_pid_utilization_rate(dcgmSystem, dcgmGroup, appPid):
    '''Force an update and then assert that utilization rates are recorded for a PID'''
    dcgmSystem.UpdateAllFields(1)
    pidInfo = dcgmGroup.stats.GetPidInfo(appPid)

    assert pidInfo.gpus[0].processUtilization.pid == appPid, " Expected PID %d, got PID %d" % (
        appPid, pidInfo.gpus[0].processUtilization.pid)
    utilizationRate = 0

    if pidInfo.gpus[0].processUtilization.smUtil > 0:
        utilizationRate = 1
    if pidInfo.gpus[0].processUtilization.memUtil > 0:
        utilizationRate = 1

    # TODO: DCGM-1418 - Uncomment the following line again
    # assert utilizationRate, "Expected non-zero utilization rates for the PID %d"  %appPid


def _assert_other_compute_pid_seen(dcgmSystem, dcgmGroup, app1Pid, app2Pid):
    '''Force an update and then assert that PID 1 stats see PID2'''
    dcgmSystem.UpdateAllFields(1)
    pidInfo = dcgmGroup.stats.GetPidInfo(app1Pid)

    assert pidInfo.summary.numOtherComputePids >= 1, "Expected other pid of %d" % app2Pid

    # Check for the expected PID in the range of OtherCompute Pids in the
    # process stats
    pidFound = False
    for pid in range(0, pidInfo.summary.numOtherComputePids):
        if app2Pid == pidInfo.summary.otherComputePids[pid]:
            pidFound = True
            break

    assert pidFound, "Expected other compute pid %d, number of other Compute Pids - %d \
                                     . PIDs Found %d, %d, %d , %d, %d, %d, %d, %d, %d, %d"\
                                     % (app2Pid, pidInfo.summary.numOtherComputePids, pidInfo.summary.otherComputePids[0], pidInfo.summary.otherComputePids[1],
                                        pidInfo.summary.otherComputePids[2], pidInfo.summary.otherComputePids[
                                            3], pidInfo.summary.otherComputePids[4], pidInfo.summary.otherComputePids[5],
                                        pidInfo.summary.otherComputePids[6], pidInfo.summary.otherComputePids[7], pidInfo.summary.otherComputePids[8], pidInfo.summary.otherComputePids[9])


def _create_cuda_app_for_pid_stats(handle, busId, appTimeout, gpuId):
    app = apps.CudaCtxCreateAdvancedApp(
        [
            "--ctxCreate",
            busId,
            "--busyGpu",
            busId,
            str(appTimeout),
            "--ctxDestroy",
            busId],
        env=test_utils.get_cuda_visible_devices_env(
            handle,
            gpuId))
    app.start(appTimeout * 2)
    return app


def _create_cuda_assert_app_for_pid_stats(handle, busId, appTimeout, gpuId):
    app = apps.RunCudaAssert(["--ctxCreate",
                              busId,
                              "--cuMemAlloc",
                              busId,
                              "200",
                              "--cuMemFree",
                              busId,
                              "--assertGpu",
                              busId,
                              str(appTimeout)],
                             env=test_utils.get_cuda_visible_devices_env(handle,
                                                                         gpuId))

    app.start(appTimeout * 2)
    return app


def _get_gpu_bus_id(gpuId, handle):
    # Get the busid of the GPU
    fieldId = dcgm_fields.DCGM_FI_DEV_PCI_BUS_ID
    updateFreq = 100000
    maxKeepAge = 3600.0  # one hour
    maxKeepEntries = 0  # no limit
    dcgm_agent_internal.dcgmWatchFieldValue(
        handle, gpuId, fieldId, updateFreq, maxKeepAge, maxKeepEntries)
    dcgm_agent.dcgmUpdateAllFields(handle, 1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                              fieldId,])
    return values[0].value.str


def helper_dcgm_values_pid_stats_realtime(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetEmptyGroup("test1")

    # Add first GPU to the group (only need single GPU)
    gpuId = gpuIds[0]
    groupObj.AddGpu(gpuId)
    busId = _get_gpu_bus_id(gpuId, handle)

    # watch the process info fields
    try:
        groupObj.stats.WatchPidFields(updateFreq=100000,
                                      maxKeepAge=3600,
                                      maxKeepSamples=0)
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_REQUIRES_ROOT) as e:
        test_utils.skip_test(
            "Skipping test for non-root due to accounting mode not being watched ahead of time.")
        return

    # Start a cuda app so we have something to accounted
    appTimeout = 10000
    app = _create_cuda_app_for_pid_stats(handle, busId, appTimeout, gpuId)
    appPid = app.getpid()
    app.stdout_readtillmatch(lambda s: s.find("Calling cuInit") != -1)

    # Start a 2nd app that will appear in the compute app list
    app2 = _create_cuda_app_for_pid_stats(handle, busId, appTimeout, gpuId)
    app2Pid = app2.getpid()
    app2.stdout_readtillmatch(lambda s: s.find("Calling cuInit") != -1)

    time.sleep(1.0)
    _assert_other_compute_pid_seen(systemObj, groupObj, appPid, app2Pid)

    app.wait()
    app2.wait()

    _assert_pid_utilization_rate(systemObj, groupObj, appPid)
    _assert_pid_utilization_rate(systemObj, groupObj, app2Pid)

    # Make sure the stats can be fetched after the process is complete
    for count in range(0, 2):
        time.sleep(1.0)
        _assert_other_compute_pid_seen(systemObj, groupObj, appPid, app2Pid)


# Skip this test when running in injection-only mode
@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
# This test relies on accounting data, which doesn't work with MIG mode
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_cuda_gpus()
def test_dcgm_values_pid_stats_embedded(handle, gpuIds):
    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")
    helper_dcgm_values_pid_stats(handle, gpuIds)

# Skip this test when running in injection-only mode


@test_utils.run_with_standalone_host_engine(20)
@test_utils.run_only_with_live_gpus()
# This test relies on accounting data, which doesn't work with MIG mode
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_cuda_gpus()
def test_dcgm_live_pid_stats_remote(handle, gpuIds):

    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")

    helper_dcgm_values_pid_stats(handle, gpuIds)

# Skip this test when running in injection-only mode


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
@test_utils.exclude_confidential_compute_gpus()
# This test relies on accounting data, which doesn't work with MIG mode
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_cuda_gpus()
def test_dcgm_values_pid_stats_realtime_embedded(handle, gpuIds):

    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")

    helper_dcgm_values_pid_stats_realtime(handle, gpuIds)

# Skip this test when running in injection-only mode


@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_only_with_live_gpus()
@test_utils.exclude_confidential_compute_gpus()
# This test relies on accounting data, which doesn't work with MIG mode
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_cuda_gpus()
def test_dcgm_values_pid_stats_realtime_remote(handle, gpuIds):

    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")

    helper_dcgm_values_pid_stats_realtime(handle, gpuIds)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_values_job_stats_remove(handle, gpuIds):

    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")

    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetEmptyGroup("test1")

    jobId = "my_important_job"

    # Fetch an unknown job
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_NO_DATA)):
        groupObj.stats.RemoveJob(jobId)

    # Stop an unknown job
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_NO_DATA)):
        groupObj.stats.StopJobStats(jobId)

    # Watch the underlying job fields so that the underlying job stats work
    groupObj.stats.WatchJobFields(10000000, 3600.0, 0)

    # Add the job then remove it
    groupObj.stats.StartJobStats(jobId)
    groupObj.stats.RemoveJob(jobId)

    # Remove it again. This will fail
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_NO_DATA)):
        groupObj.stats.RemoveJob(jobId)

    # Re-use the key again
    groupObj.stats.StartJobStats(jobId)
    groupObj.stats.StopJobStats(jobId)
    # Use the mass-remove this time
    groupObj.stats.RemoveAllJobs()

    # Remove the job we deleted with RemoveAllJobs(). This should fail
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_NO_DATA)):
        groupObj.stats.RemoveJob(jobId)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
# This test relies on accounting data, which doesn't work with MIG mode
@test_utils.run_only_if_mig_is_disabled()
def test_dcgm_values_job_stats_get(handle, gpuIds):
    if test_utils.is_nvswitch_detected():
        test_utils.skip_test(
            "Skipping GPU Cuda tests on NvSwitch systems since they require the FM to be loaded")

    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetEmptyGroup("test1")

    # Add first GPU to the group
    gpuId = gpuIds[-1]
    groupObj.AddGpu(gpuId)
    gpuIds = groupObj.GetGpuIds()  # Only reference GPUs we are testing against

    # Get the busid of the GPU
    fieldId = dcgm_fields.DCGM_FI_DEV_PCI_BUS_ID
    updateFreq = 100000
    maxKeepAge = 3600.0  # one hour
    maxKeepEntries = 0  # no limit
    dcgm_agent_internal.dcgmWatchFieldValue(
        handle, gpuId, fieldId, updateFreq, maxKeepAge, maxKeepEntries)
    dcgm_agent.dcgmUpdateAllFields(handle, 1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                              fieldId,])
    busId = values[0].value.str
    appTimeout = 2000  # Give the cache manager a chance to record stats

    jobId = "jobIdTest"

    # Notify DCGM to start collecting stats
    try:
        groupObj.stats.WatchJobFields(updateFreq, maxKeepAge, maxKeepEntries)
    except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_REQUIRES_ROOT) as e:
        test_utils.skip_test(
            "Skipping test for non-root due to accounting mode not being watched ahead of time.")
        return

    groupObj.stats.StartJobStats(jobId)

    environ = test_utils.get_cuda_visible_devices_env(handle, gpuId)

    # Start a few cuda apps so we have something to accounted
    appParams = ["--ctxCreate", busId,
                 "--busyGpu", busId, str(appTimeout),
                 "--ctxDestroy", busId]

    xidArgs = ["--ctxCreate", busId,
               "--cuMemAlloc", busId, "200",
               "--cuMemFree", busId,
               "--assertGpu", busId, str(appTimeout)]

    # app.start(appTimeout*2)
    # app_xid.start(appTimeout*2)

    appPid = []
    appObjs = []

    # Start all three apps at once
    for i in range(0, 3):
        app = apps.CudaCtxCreateAdvancedApp(appParams, env=environ)
        app.start(appTimeout * 2)

        app_xid = apps.RunCudaAssert(xidArgs, env=environ)
        app_xid.start(appTimeout)

        appPid.append(app.getpid())

        appObjs.append(app)
        appObjs.append(app_xid)

    for app in appObjs:
        app.wait()

    for app_xid in appObjs:
        app_xid.wait()
        app_xid.terminate()
        app_xid.validate()

    # Wait for RM to think the app has exited. Querying immediately after
    # app.wait() did not work
    time.sleep(1.0)

    # Notify DCGM to stop collecting stats
    groupObj.stats.StopJobStats(jobId)

    # Force an update after app exits
    systemObj.UpdateAllFields(1)

    # get job stats
    jobInfo = groupObj.stats.GetJobStats(jobId)

    pidFound = 0

    assert jobInfo.summary.numComputePids >= 3, "Not all CUDA process ran captured during job. Expected 3, got %d" % jobInfo.summary.numComputePids
    for i in range(0, 2):
        pidFound = 0
        for j in range(0, dcgm_structs.DCGM_MAX_PID_INFO_NUM):
            if appPid[i] == jobInfo.summary.computePids[j].pid:
                pidFound = 1
                break
        assert pidFound, "CUDA Process PID not captured during job. Missing: %d" % appPid[i]

    # Validate the values in the summary and the gpu Info
    assert jobInfo.summary.energyConsumed >= jobInfo.gpus[0].energyConsumed, "energyConsumed in the job stat summary %d is less than the one consumed by a gpu %d" % (
        jobInfo.summary.energyConsumed, jobInfo.gpus[0].energyConsumed)
    assert jobInfo.summary.pcieReplays >= jobInfo.gpus[0].pcieReplays, "pice replays in the job stat summary %d is less than the one found by a gpu %d" %\
        (jobInfo.summary.pcieReplays, jobInfo.gpus[0].pcieReplays)
    assert jobInfo.summary.startTime == jobInfo.gpus[0].startTime, "Start Time in the job stat summary %d is different than the one stored in gpu Info %d" %\
        (jobInfo.summary.startTime, jobInfo.gpus[0].startTime)
    assert jobInfo.summary.endTime == jobInfo.gpus[0].endTime, "End Time in the job stat summary %d is different than the one stored in gpu Info %d" %\
        (jobInfo.summary.endTime, jobInfo.gpus[0].endTime)
    assert jobInfo.summary.eccSingleBit >= jobInfo.gpus[0].eccSingleBit, "ecc single bit in the job stat summary %d is less than the one stored in a gpu Info %d" %\
        (jobInfo.summary.eccSingleBit, jobInfo.gpus[0].eccSingleBit)
    assert jobInfo.summary.eccDoubleBit >= jobInfo.gpus[0].eccDoubleBit, "ecc double bit in the job stat summary %d is less than the one stored in a gpu Info %d" %\
        (jobInfo.summary.eccDoubleBit, jobInfo.gpus[0].eccDoubleBit)
    assert jobInfo.summary.thermalViolationTime >= jobInfo.gpus[0].thermalViolationTime, "thermal violation time in the job stat summary %d is less than the one stored in a gpu Info %d" %\
        (jobInfo.summary.thermalViolationTime,
         jobInfo.gpus[0].thermalViolationTime)
    assert jobInfo.summary.powerViolationTime >= jobInfo.gpus[0].powerViolationTime, "power violation time in the job stat summary %d is less than the one stored in a gpu Info %d" %\
        (jobInfo.summary.powerViolationTime,
         jobInfo.gpus[0].powerViolationTime)
    assert jobInfo.summary.maxGpuMemoryUsed >= jobInfo.gpus[0].maxGpuMemoryUsed, "Max GPU memory used in the job stat summary %d is less than the one stored in a gpu Info %d" %\
        (jobInfo.summary.maxGpuMemoryUsed, jobInfo.gpus[0].maxGpuMemoryUsed)
    assert jobInfo.summary.syncBoostTime >= jobInfo.gpus[0].syncBoostTime, "Sync Boost time in the job stat summary %d is less than the one stored in a gpu Info %d" %\
        (jobInfo.summary.syncBoostTime, jobInfo.gpus[0].syncBoostTime)
    assert jobInfo.summary.overallHealth == jobInfo.gpus[0].overallHealth, "Over all Health in the job summary (%d) is different from the one in the gpu Info (%d)" %\
        (jobInfo.summary.overallHealth, jobInfo.gpus[0].overallHealth)
    assert jobInfo.summary.numXidCriticalErrors == jobInfo.gpus[0].numXidCriticalErrors, "At least (%d) Xid error should have been caught, but (%d) were found" %\
        (jobInfo.summary.numXidCriticalErrors,
         jobInfo.gpus[0].numXidCriticalErrors)
    assert jobInfo.summary.numXidCriticalErrors > 0, "At least one Xid error should have been caught, but (%d) were found" % jobInfo.summary.numXidCriticalErrors

    for index in range(jobInfo.summary.numXidCriticalErrors):
        assert jobInfo.summary.xidCriticalErrorsTs[
            index] != 0, "Unable to find a valid timestamp for the Xid Error %d" % index
        logger.debug("Xid Timestamp: " +
                     str(jobInfo.summary.xidCriticalErrorsTs[index]))

    # Start another job with the same job ID and it should return DUPLICATE
    # KEY Error
    with test_utils.assert_raises(dcgmExceptionClass(dcgm_structs.DCGM_ST_DUPLICATE_KEY)):
        groupObj.stats.StartJobStats(jobId)

    # print str(jobInfo.summary)
    # print ""
    # print str(jobInfo.gpus[0])


# NO HARDWARE

@test_utils.run_with_embedded_host_engine()
def test_dcgm_field_by_id(handle):

    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    fieldInfo = systemObj.fields.GetFieldById(
        dcgm_fields.DCGM_FI_DEV_GPU_BRAND)
    assert fieldInfo.fieldId == dcgm_fields.DCGM_FI_DEV_GPU_BRAND, "Field id %d" % fieldInfo.fieldId
    assert fieldInfo.fieldType == dcgm_fields.DCGM_FT_STRING, "Field type %s" % fieldInfo.fieldType
    assert fieldInfo.scope == dcgm_fields.DCGM_FS_DEVICE, "Field scope %d" % fieldInfo.scope
    assert fieldInfo.tag == "brand", "Field tag %s" % fieldInfo.tag

    bogusFieldInfo = systemObj.fields.GetFieldById(
        dcgm_fields.DCGM_FI_SYSTEM_FIELD_MAX_IDS)
    assert bogusFieldInfo is None, "Expected null fieldInfo for dcgm_fields.DCGM_FI_SYSTEM_FIELD_MAX_IDS"


# NO HARDWARE

@test_utils.run_with_embedded_host_engine()
def test_dcgm_field_by_tag(handle):

    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    fieldInfo = systemObj.fields.GetFieldByTag('brand')
    assert fieldInfo.fieldId == dcgm_fields.DCGM_FI_DEV_GPU_BRAND, "Field id %d" % fieldInfo.fieldId
    assert fieldInfo.fieldType == dcgm_fields.DCGM_FT_STRING, "Field type %d" % fieldInfo.fieldType
    assert fieldInfo.scope == dcgm_fields.DCGM_FS_DEVICE, "Field scope %d" % fieldInfo.scope
    assert fieldInfo.tag == "brand", "Field tag %s" % fieldInfo.tag

    bogusFieldInfo = systemObj.fields.GetFieldByTag('no_way_this_is_a_field')
    assert bogusFieldInfo is None, "Expected null fieldInfo for bogus tag"


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_fields_all_fieldids_valid(handle, gpuIds):
    """
    Test that any field IDs that are defined are retrievable
    """
    handleObj = pydcgm.DcgmHandle(handle=handle)

    # Some field IDs don't generate data by default. For instance, accounting data only works if accounting
    # mode is enabled and processes are running. Field IDs in this list fall into this category and have
    # already been confirmed to generate data within the cache manager
    exceptionFieldIds = [
        dcgm_fields_internal.DCGM_FI_DEV_GPU_COMPUTE_PIDS,
        dcgm_fields.DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS,
        dcgm_fields_internal.DCGM_FI_DEV_GRAPHICS_PIDS,
        dcgm_fields.DCGM_FI_DEV_XID_ERROR,
        dcgm_fields.DCGM_FI_DEV_VGPU_VM_ID,
        dcgm_fields.DCGM_FI_DEV_VGPU_VM_NAME,
        dcgm_fields.DCGM_FI_DEV_VGPU_TYPE,
        dcgm_fields.DCGM_FI_DEV_VGPU_UUID,
        dcgm_fields.DCGM_FI_DEV_VGPU_DRIVER_VERSION,
        dcgm_fields.DCGM_FI_DEV_VGPU_MEMORY_USAGE,
        dcgm_fields.DCGM_FI_DEV_VGPU_FB_USED_BYTES,
        dcgm_fields.DCGM_FI_DEV_VGPU_INSTANCE_LICENSE_STATUS,
        dcgm_fields.DCGM_FI_DEV_VGPU_FRAME_RATE_LIMIT,
        dcgm_fields.DCGM_FI_DEV_VGPU_PCI_ID,
        dcgm_fields.DCGM_FI_DEV_VGPU_ENC_STATS,
        dcgm_fields.DCGM_FI_DEV_VGPU_ENC_SESSIONS_INFO,
        dcgm_fields.DCGM_FI_DEV_VGPU_FBC_STATS,
        dcgm_fields.DCGM_FI_DEV_VGPU_FBC_SESSIONS_INFO,
        dcgm_fields.DCGM_FI_DEV_VGPU_GPU_INSTANCE_ID,
        dcgm_fields.DCGM_FI_DEV_NVLINK_ERROR,
        dcgm_fields_internal.DCGM_FI_DEV_GPU_UTIL_SAMPLES,
        dcgm_fields_internal.DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES,
        dcgm_fields_internal.DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO,
        dcgm_fields_internal.DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO,
        dcgm_fields.DCGM_FI_DEV_DIAG_MEMORY_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_DIAGNOSTIC_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_PCIE_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_TARGETED_STRESS_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_TARGETED_POWER_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_MEMORY_BANDWIDTH_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_MEMTEST_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_PULSE_TEST_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_EUD_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_CPU_EUD_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_SOFTWARE_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_NVBANDWIDTH_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_STATUS,
        dcgm_fields.DCGM_FI_DEV_DIAG_NCCL_TESTS_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_CPU_SDC_RESULT,
        dcgm_fields.DCGM_FI_DEV_DIAG_NIC_EUD_RESULT,
        # NvLink PRM fields require DCGM_FE_LINK entity type instead of GPU
        # entity type
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPRM_OPER_RECOVERY,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SINCE_LAST_SECONDS,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_TIME_BETWEEN_LAST_TWO,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_LAST_GAP_SECONDS,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_RECOVERY_SUCCESSFUL_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_RECOVERY_SUCCESSFUL_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PHYSICAL_LINK_DOWN_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_RX_CODE_UNCORRECTABLE_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_CODE_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_CODE_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_TX_RETRY_EVENT_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_PLR_SYNC_EVENT_TOTAL,
        dcgm_fields.DCGM_FI_DEV_PCIE_CORRECTABLE_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_MEMORY_UNREPAIRABLE,
        # The bind/unbind event field is available only when an event is
        # detected by NVML
        dcgm_fields.DCGM_FI_SYSTEM_GPU_BIND_EVENT,
        dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS,
        dcgm_fields.DCGM_FI_DEV_NVLINK_PPCNT_IBPC_TX_WAIT_TOTAL,
        dcgm_fields.DCGM_FI_DEV_GPU_RECOVERY_ACTION,
        dcgm_fields.DCGM_FI_DEV_CONNECTX_ACTIVE_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_DEV_CONNECTX_EXPECT_PCIE_LINK_BANDWIDTH_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_FIRMWARE_VERSION,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_IDDQ_AMPS,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_IDDQ_REV_AMPS,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_IDDQ_DVDD_AMPS,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL,
        dcgm_fields.DCGM_FI_DEV_CPU_CLOCK_HERTZ,
        # Per-link metrics fields require DCGM_FE_LINK entity type instead of GPU entity type
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_LINK_TX_BYTES_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVSWITCH_LINK_RX_BYTES_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_PER_LINK_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_PER_LINK_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_PER_LINK_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_PER_LINK_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK,
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_PER_LINK,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_PER_LINK,
        dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PER_LINK_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PER_LINK_BYTES_PER_SECOND,
    ]
    exceptionFieldIds.extend(g_profilingFieldIds)

    migFieldIds = [dcgm_fields.DCGM_FI_DEV_MIG_GI_INFO,
                   dcgm_fields.DCGM_FI_DEV_MIG_CI_INFO,
                   dcgm_fields.DCGM_FI_DEV_MIG_ATTRIBUTES]

    baseFieldIds = [dcgm_fields.DCGM_FI_DEV_FB_TOTAL,
                    dcgm_fields.DCGM_FI_DEV_FB_FREE]

    powerSmoothingFieldIds = [
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ENABLED,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PRIV_LVL,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_IMM_RAMP_DOWN_ENABLED,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_APPLIED_TMP_CEIL_WATTS,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_APPLIED_TMP_FLOOR_WATTS,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_MAX_PERCENT_TMP_FLOOR_SETTING,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_MIN_PERCENT_TMP_FLOOR_SETTING,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_HW_CIRCUITRY_PERCENT_LIFETIME_REMAINING,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_MAX_PRESET_PROFILES,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_PERCENT_TMP_FLOOR,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_UP_RATE,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_RATE,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_VAL,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ACTIVE_PRESET_PROFILE,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_PERCENT_TMP_FLOOR,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_UP_RATE,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_RATE,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_VAL,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_RAMP_DOWN_HYST_SECONDS,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_RAMP_DOWN_HYST_SECONDS,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_MAX_TMP_FLOOR_RATIO,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_MIN_TMP_FLOOR_RATIO,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_LIFETIME_REMAINING_RATIO,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_PROFILE_TMP_FLOOR_RATIO,
        dcgm_fields.DCGM_FI_DEV_PWR_SMOOTHING_ADMIN_OVERRIDE_TMP_FLOOR_RATIO]

    ignoreFieldIds = set(
        ('DCGM_FI_SYSTEM_FIELD_MAX_IDS',
         'DCGM_FI_UNKNOWN',
         'DCGM_FI_SYSTEM_FIELD_UNKNOWN',
         'DCGM_FI_SYSTEM_NVSWITCH_FIRST_ID',
         'DCGM_FI_SYSTEM_NVSWITCH_LAST_ID',
         'DCGM_FI_SYSTEM_CONNECTX_FIRST_ID',
         'DCGM_FI_SYSTEM_CONNECTX_LAST_ID'))

    gpuId = gpuIds[0]
    fieldIdVars = {}

    powerSmoothingAvailable = nvidia_smi_utils.is_power_smoothing_available(
        handle, gpuId)

    # Find all of the numerical field IDs by looking at the dcgm_fields
    # module's attributes
    for moduleAttribute in list(dcgm_fields.__dict__.keys()):
        if moduleAttribute.find(
                "DCGM_FI_") == 0 and moduleAttribute not in ignoreFieldIds:
            fieldIdVars[moduleAttribute] = dcgm_fields.__dict__[
                moduleAttribute]
    migModeEnabled = test_utils.is_mig_mode_enabled()

    numErrors = 0

    # Add watches on all known fieldIds
    for fieldIdName in list(fieldIdVars.keys()):
        fieldId = fieldIdVars[fieldIdName]

        updateFreq = 10 * 1000000
        maxKeepAge = 3600.0
        maxKeepEntries = 100
        try:
            if migModeEnabled and fieldId == dcgm_fields.DCGM_FI_DEV_PROCESS_ACCOUNTING_STATS:
                # We cannot enable accounting mode with MIG mode enabled -
                # CUDANVML-153
                continue

            dcgm_agent_internal.dcgmWatchFieldValue(
                handle, gpuId, fieldId, updateFreq, maxKeepAge, maxKeepEntries)
        except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_REQUIRES_ROOT):
            logger.info("Skipping field %d that requires root" % fieldId)
        except dcgm_structs.dcgmExceptionClass(dcgm_structs.DCGM_ST_BADPARAM):
            logger.error("Unable to watch field %s (id %d). Unknown field?" % (
                fieldIdName, fieldId))
            numErrors += 1

    # Force all fields to possibly update so we can fetch data for them
    handleObj.GetSystem().UpdateAllFields(1)

    # fieldIdVars = {'DCGM_FI_SYSTEM_NVLINK_TOPOLOGY' : 61}

    for fieldIdName in list(fieldIdVars.keys()):
        fieldId = fieldIdVars[fieldIdName]

        if (not migModeEnabled) and (fieldId in migFieldIds):
            continue  # Don't check MIG fields if MIG mode is disabled

        # Verify that we can fetch field metadata. This call will throw an
        # exception on error
        fieldMeta = dcgm_fields.DcgmFieldGetById(fieldId)

        # Fetch each fieldId individually so we can check for errors
        fieldValue = dcgm_agent_internal.dcgmGetLatestValuesForFields(handle, gpuId, [
                                                                      fieldId, ])[0]

        if fieldId in exceptionFieldIds:
            continue  # Don't check fields that are excluded from testing
        # Skip NvSwitch fields since they are pushed from fabric manager rather
        # than polled
        if fieldId >= dcgm_fields.DCGM_FI_SYSTEM_NVSWITCH_FIRST_ID and fieldId <= dcgm_fields.DCGM_FI_SYSTEM_NVSWITCH_LAST_ID:
            continue

        # Skip values populated by SysMon
        if fieldId >= dcgm_fields_internal.DCGM_FI_SYSTEM_CPU_FIRST_ID and fieldId <= dcgm_fields_internal.DCGM_FI_SYSTEM_CPU_LAST_ID:
            continue

        # Skip CX and CX port fields since they are pushed from nvsdm manager
        if (fieldId >= dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_FIRST_ID and fieldId <=
                dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_LAST_ID):
            continue

        if fieldValue.status == dcgm_structs.DCGM_ST_NOT_SUPPORTED:
            # It's ok for fields to not be supported. We got a useful error
            # code
            logger.info(
                "field %s (id %d) returned st DCGM_ST_NOT_SUPPORTED (OK)" %
                (fieldIdName, fieldId))
        elif migModeEnabled and ((fieldId == dcgm_fields.DCGM_FI_DEV_MIG_CI_INFO) and (fieldValue.status == dcgm_structs.DCGM_ST_NO_DATA)):
            logger.info(
                "field %s (id %d) returned st DCGM_ST_NO_DATA (OK), no compute instances present" %
                (fieldIdName, fieldId))
        elif fieldValue.status != dcgm_structs.DCGM_ST_OK:
            if fieldValue.status == dcgm_structs.DCGM_ST_NO_DATA and fieldId in powerSmoothingFieldIds and not powerSmoothingAvailable:
                logger.info(
                    "field %s (id %d) returned st DCGM_ST_NO_DATA (OK), power smoothing not available" %
                    (fieldIdName, fieldId))
            else:
                logger.error("No value for field %s (id %d). status: %d" %
                             (fieldIdName, fieldId, fieldValue.status))
                numErrors += 1

        # check certain baseline fields for actual values
        if fieldId in baseFieldIds:
            fv = dcgm_field_helpers.DcgmFieldValue(fieldValue)
            assert fieldValue.value.i64 > 0 and not fv.isBlank, "base field %d is 0 or blank" % fieldId

    assert numErrors == 0, "Got %d errors" % numErrors


@test_utils.run_only_with_gpus_present()
@test_utils.run_only_with_nvml()
def test_dcgm_verify_manual_mode_behavior():
    """
    Test to verify that field values cannot be
    retrieved automatically in manual operation mode
    """
    # Gets the handle and set operation mode to manual
    handleObj = pydcgm.DcgmHandle(
        ipAddress=None, opMode=dcgm_structs.DCGM_OPERATION_MODE_MANUAL)

    # Creates a default group with all GPUs
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetDefaultGroup()
    gpuId = groupObj.GetGpuIds()[0]

    fieldId = dcgm_fields.DCGM_FI_DEV_BOARD_POWER_WATTS
    updateFreq = 100000  # 100 miliseconds
    maxKeepAge = 3600.0  # one hour
    maxKeepEntries = 0  # no limit

    # watch the fieldvalues list
    dcgm_agent_internal.dcgmWatchFieldValue(
        handleObj.handle,
        gpuId,
        fieldId,
        updateFreq,
        maxKeepAge,
        maxKeepEntries)

    # trigger update for all fields once, wait for it complete and get
    # timestamp
    systemObj.UpdateAllFields(waitForUpdate=True)
    initialValues = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        handleObj.handle, gpuId, [fieldId,])
    firstTimestamp = initialValues[0].ts

    for i in range(1, 10):
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            handleObj.handle, gpuId, [fieldId,])
        otherTimestamp = values[0].ts
        time.sleep(300.0 / 1000.0)  # sleep for 300 miliseconds

        assert firstTimestamp == otherTimestamp, "Fields got updated automatically, that should not happen in MANUAL OPERATION MODE"

    # trigger update manually to make sure fields got updated
    # and have a different timestamp now
    systemObj.UpdateAllFields(waitForUpdate=True)
    time.sleep(300.0 / 1000.0)
    postUpdateValues = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        handleObj.handle, gpuId, [fieldId,])
    latestTimestamp = postUpdateValues[0].ts

    handleObj.Shutdown()

    assert firstTimestamp != latestTimestamp, "Fields did not get updated after manually trigerring an update"


@test_utils.run_only_with_gpus_present()
@test_utils.run_only_with_nvml()
def test_dcgm_verify_auto_mode_behavior():
    """
    Test to verify that field values can be retrieved
    automatically in manual operation mode
    """
    # Gets the handle and set operation mode to automatic
    handleObj = pydcgm.DcgmHandle(
        ipAddress=None, opMode=dcgm_structs.DCGM_OPERATION_MODE_AUTO)
    if handleObj.handle == c_void_p(None):
        test_utils.skip_test("Couldn't launch the hostengine - skipping")

    # Creates a default group with all GPUs
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetDefaultGroup()
    gpuId = groupObj.GetGpuIds()[0]

    fieldId = dcgm_fields.DCGM_FI_DEV_BOARD_POWER_WATTS
    updateFreq = 100000  # 100 miliseconds
    maxKeepAge = 3600.0  # one hour
    maxKeepEntries = 0  # no limit

    # watch the fieldvalues list
    dcgm_agent_internal.dcgmWatchFieldValue(
        handleObj.handle,
        gpuId,
        fieldId,
        updateFreq,
        maxKeepAge,
        maxKeepEntries)

    # trigger update for all fields once, wait for it complete and get
    # timestamp
    systemObj.UpdateAllFields(waitForUpdate=True)
    initialValues = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        handleObj.handle, gpuId, [fieldId,])
    firstTimestamp = initialValues[0].ts

    time.sleep(300.0 / 1000.0)  # sleep for 300 miliseconds
    otherValues = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        handleObj.handle, gpuId, [fieldId,])
    nextTimestamp = otherValues[0].ts

    handleObj.Shutdown()

    assert firstTimestamp != nextTimestamp, "Failed to update Fields automatically, that should not happen in AUTO OPERATION MODE"


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_device_attributes_v3(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    for gpuId in gpuIds:
        gpuAttrib = systemObj.discovery.GetGpuAttributes(gpuId)

        # Validate field values
        assert gpuAttrib.version != 0, "gpuAttrib.version == 0"
        assert len(gpuAttrib.identifiers.brandName) > 0 and not dcgmvalue.DCGM_STR_IS_BLANK(
            gpuAttrib.identifiers.brandName), "gpuAttrib.identifiers.brandName: '%s'" % gpuAttrib.identifiers.brandName
        assert len(gpuAttrib.identifiers.deviceName) > 0 and not dcgmvalue.DCGM_STR_IS_BLANK(
            gpuAttrib.identifiers.deviceName), "gpuAttrib.identifiers.deviceName: '%s'" % gpuAttrib.identifiers.deviceName
        assert len(gpuAttrib.identifiers.pciBusId) > 0 and not dcgmvalue.DCGM_STR_IS_BLANK(
            gpuAttrib.identifiers.pciBusId), "gpuAttrib.identifiers.pciBusId: '%s'" % gpuAttrib.identifiers.pciBusId
        assert len(gpuAttrib.identifiers.uuid) > 0 and not dcgmvalue.DCGM_STR_IS_BLANK(
            gpuAttrib.identifiers.uuid), "gpuAttrib.identifiers.uuid: '%s'" % gpuAttrib.identifiers.uuid
        assert len(gpuAttrib.identifiers.vbios) > 0 and not dcgmvalue.DCGM_STR_IS_BLANK(
            gpuAttrib.identifiers.vbios), "gpuAttrib.identifiers.vbios: '%s'" % gpuAttrib.identifiers.vbios
        assert len(gpuAttrib.identifiers.driverVersion) > 0 and not dcgmvalue.DCGM_STR_IS_BLANK(
            gpuAttrib.identifiers.driverVersion), "gpuAttrib.identifiers.driverVersion: '%s'" % gpuAttrib.identifiers.driverVersion
        assert gpuAttrib.identifiers.pciDeviceId != 0, "gpuAttrib.identifiers.pciDeviceId: %08X" % gpuAttrib.identifiers.pciDeviceId
        assert gpuAttrib.identifiers.pciSubSystemId != 0, "gpuAttrib.identifiers.pciSubSystemId: %08X" % gpuAttrib.identifiers.pciSubSystemId
        assert gpuAttrib.settings.confidentialComputeMode >= 0, "gpuAttrib.settings.confidentialComputeMode: '%d'" % gpuAttrib.settings.confidentialComputeMode


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_device_attributes_bad_gpuid(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    gpuIds = [-1, dcgm_structs.DCGM_MAX_NUM_DEVICES]

    # None of these should crash
    for gpuId in gpuIds:
        gpuAttrib = systemObj.discovery.GetGpuAttributes(gpuId)


@test_utils.run_with_embedded_host_engine()
@test_utils.run_only_with_live_gpus()
def test_dcgm_nvlink_throughput(handle, gpuIds):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    groupObj = systemObj.GetDefaultGroup()
    gpuId = gpuIds[0]

    fieldIds = [dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_TOTAL,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_TOTAL,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_TOTAL,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L0,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L1,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L2,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L3,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L4,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L5,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L6,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L7,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L8,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L9,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L10,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L11,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L12,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L13,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L14,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L15,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L16,
                dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_L17,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L0,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L1,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L2,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L3,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L4,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L5,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L6,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L7,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L8,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L9,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L10,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L11,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L12,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L13,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L14,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L15,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L16,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_L17,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L0_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L1_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L2_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L3_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L4_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L5_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L6_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L7_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L8_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L9_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L10_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L11_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L12_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L13_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L14_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L15_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L16_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_TX_L17_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L0,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L1,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L2,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L3,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L4,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L5,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L6,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L7,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L8,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L9,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L10,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L11,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L12,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L13,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L14,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L15,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L16,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_L17,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L0_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L1_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L2_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L3_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L4_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L5_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L6_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L7_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L8_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L9_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L10_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L11_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L12_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L13_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L14_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L15_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L16_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_DEV_NVLINK_RX_L17_BYTES_PER_SECOND,
                ]

    fieldGroupObj = pydcgm.DcgmFieldGroup(handleObj, "my_group", fieldIds)

    operationMode = dcgm_structs.DCGM_OPERATION_MODE_AUTO
    updateFreq = 100000
    maxKeepAge = 86400.0
    maxKeepSamples = 0

    fieldWatcher = dcgm_field_helpers.DcgmFieldGroupWatcher(
        handle,
        groupObj.GetId(),
        fieldGroupObj,
        operationMode,
        updateFreq,
        maxKeepAge,
        maxKeepSamples,
        0)

    assert len(fieldWatcher.values[gpuId]) == len(fieldIds), "Expected %d NVlink bandwidth values, got %d" % (
        len(fieldIds), len(fieldWatcher.values[gpuId]))

    for fieldId in fieldIds:
        for value in fieldWatcher.values[gpuId][fieldId]:
            # Either the GPU supports NvLink, in which case a
            # non-blank, actual value should be read, or the GPU does
            # not support NvLink, in which case the field should be
            # blank and the value should reflect that it's not
            # supported.
            assert ((value.isBlank) or (value.isBlank == False and value.value >= 0)
                    ), "Unexpected error reading field %d on GPU %d" % (fieldId, gpuId)


def helper_fields_monitoring(
        handle,
        entityIds,
        entityGroup,
        firstField,
        lastField,
        isBlank):
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()

    entities = []
    for entityId in entityIds:
        entity = dcgm_structs.c_dcgmGroupEntityPair_t()
        entity.entityGroupId = entityGroup
        entity.entityId = entityId
        entities.append(entity)

    groupObj = systemObj.GetGroupWithEntities('EntityGroup', entities)

    fieldIds = []
    for i in range(firstField, lastField):
        fieldMeta = dcgm_fields.DcgmFieldGetById(i)
        if fieldMeta is not None:
            fieldIds.append(i)

    fieldGroupObj = pydcgm.DcgmFieldGroup(handleObj, "my_group", fieldIds)

    entityId = entityIds[0]

    operationMode = dcgm_structs.DCGM_OPERATION_MODE_AUTO
    updateFreq = 100000
    maxKeepAge = 86400.0
    maxKeepSamples = 0

    fieldWatcher = dcgm_field_helpers.DcgmFieldGroupEntityWatcher(
        handle,
        groupObj.GetId(),
        fieldGroupObj,
        operationMode,
        updateFreq,
        maxKeepAge,
        maxKeepSamples,
        0)

    msg = "Expected [%d] values, got [%d]" % (
        len(fieldIds), len(fieldWatcher.values[entityGroup][entityId]))
    assert len(fieldWatcher.values[entityGroup]
               [entityId]) == len(fieldIds), msg

    entityValues = fieldWatcher.values[entityGroup][entityId]
    if not isBlank:
        timeoutSec = 2.0
        pollIntervalSec = 0.1
        deadline = time.monotonic() + timeoutSec

        def get_blank_field_ids():
            return [
                fieldId for fieldId in fieldIds
                if not any(not value.isBlank for value in entityValues[fieldId])
            ]

        blankFieldIds = get_blank_field_ids()
        while blankFieldIds and time.monotonic() < deadline:
            time.sleep(pollIntervalSec)
            fieldWatcher.GetAllSinceLastCall()
            blankFieldIds = get_blank_field_ids()

        assert not blankFieldIds, (
            "Fields %s remained blank on entity %d after %.1f seconds"
            % (blankFieldIds, entityId, timeoutSec))
    else:
        # Check that all values are the appropriate dummy values.
        for fieldId in fieldIds:
            for value in entityValues[fieldId]:
                assert value.isBlank, "Unexpected value reading field %d on entity %d" % (
                    fieldId, entityId)


# NO HARDWARE

@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_with_injection_nvswitches(switchCount=2)
def test_nvswitch_monitoring_standalone(handle, switchIds):
    # For now, these should all be blank values. This test may be updated or deleted later
    # when the NSCQ library exists
    helper_fields_monitoring(
        handle,
        switchIds,
        dcgm_fields.DCGM_FE_SWITCH,
        dcgm_fields.DCGM_FI_SYSTEM_NVSWITCH_FIRST_ID,
        dcgm_fields.DCGM_FI_SYSTEM_NVSWITCH_LAST_ID,
        True)


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_cx.yaml")
@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_with_nvsdm_mocked_cx()
def test_cx_monitoring_mocked(handle, cxIds):
    helper_fields_monitoring(
        handle,
        cxIds,
        dcgm_fields.DCGM_FE_CONNECTX,
        dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_FIRST_ID,
        dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_LAST_ID,
        False)


@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_only_with_live_cx()
def test_cx_monitoring_live(handle, cxIds):
    helper_fields_monitoring(
        handle,
        cxIds,
        dcgm_fields.DCGM_FE_CONNECTX,
        dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_FIRST_ID,
        dcgm_fields.DCGM_FI_SYSTEM_CONNECTX_LAST_ID,
        False)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_only_with_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_nvml_injected_gpus()
def test_platform_info_fields(handle, gpuIds):
    """
    This test injects platform field values and verifies that they can be retrieved.
    """
    platformFields = {
        dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID: (
            "3f26f0def26b9c79",
            "0x799c6bf2def0263f"),
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER: (
            "31383232343235323034303336",
            "1822425204036"),
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER: 1,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX: 2,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID: 3,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE: 4,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID: 5}

    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_PLATFORMINFO
    injectedRet.values[0].value.PlatformInfo.ibGuid = bytes.fromhex(
        platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID][0])
    injectedRet.values[0].value.PlatformInfo.chassisSerialNumber = bytes.fromhex(
        platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER][0])
    injectedRet.values[0].value.PlatformInfo.slotNumber = platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER]
    injectedRet.values[0].value.PlatformInfo.trayIndex = platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX]
    injectedRet.values[0].value.PlatformInfo.hostId = platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID]
    injectedRet.values[0].value.PlatformInfo.peerType = platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE]
    injectedRet.values[0].value.PlatformInfo.moduleId = platformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID]
    injectedRet.valueCount = 1
    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIds[0], "PlatformInfo", None, 0, injectedRet)
    assert (ret == dcgm_structs.DCGM_ST_OK)

    strFields = [
        dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER
    ]
    for field in strFields:
        dcgm_agent_internal.dcgmWatchFieldValue(
            handle, gpuIds[0], field, 1, 3600.0, 0)
        dcgm_agent.dcgmUpdateAllFields(handle, 1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            handle, gpuIds[0], [field])
        assert (
            values[0].value.str == platformFields[field][1]), (
            f"Expected value {platformFields[field][1]} for field "
            f"{field}, but got {values[0].value.str}")

    i64Fields = [
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID
    ]
    for field in i64Fields:
        dcgm_agent_internal.dcgmWatchFieldValue(
            handle, gpuIds[0], field, 1, 3600.0, 0)
        dcgm_agent.dcgmUpdateAllFields(handle, 1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            handle, gpuIds[0], [field])
        assert (
            values[0].value.i64 == platformFields[field]), (
            f"Expected value {platformFields[field]} for field {field}, "
            f"but got {values[0].value.i64}")


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_only_with_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_nvml_injected_gpus()
def test_platform_info_fields_invalid_values(handle, gpuIds):
    """
    This test injects invalid platform rack-based fields and verifies that null values
    are retrieved.
    """
    injectedPlatformFields = {
        dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID: "3f26f0def26b9c79",
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER: "ffffffffffffffffffffffffffffffff",
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER: 255,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX: 255,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID: 3,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE: 4,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID: 5}

    expectedPlatformFields = {
        dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID: "0x799c6bf2def0263f",
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER: dcgmvalue.DCGM_STR_BLANK,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER: dcgmvalue.DCGM_INT64_BLANK,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX: dcgmvalue.DCGM_INT64_BLANK,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID: 3,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE: 4,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID: 5}

    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_PLATFORMINFO
    injectedRet.values[0].value.PlatformInfo.ibGuid = bytes.fromhex(
        injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID])
    injectedRet.values[0].value.PlatformInfo.chassisSerialNumber = bytes.fromhex(
        injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER])
    injectedRet.values[0].value.PlatformInfo.slotNumber = injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER]
    injectedRet.values[0].value.PlatformInfo.trayIndex = injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX]
    injectedRet.values[0].value.PlatformInfo.hostId = injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID]
    injectedRet.values[0].value.PlatformInfo.peerType = injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE]
    injectedRet.values[0].value.PlatformInfo.moduleId = injectedPlatformFields[dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID]
    injectedRet.valueCount = 1
    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIds[0], "PlatformInfo", None, 0, injectedRet)
    assert (ret == dcgm_structs.DCGM_ST_OK)

    strFields = [
        dcgm_fields.DCGM_FI_DEV_PLATFORM_INFINIBAND_GUID,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER,
    ]
    for field in strFields:
        dcgm_agent_internal.dcgmWatchFieldValue(
            handle, gpuIds[0], field, 1, 3600.0, 0)
        dcgm_agent.dcgmUpdateAllFields(handle, 1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            handle, gpuIds[0], [field])
        assert (
            values[0].value.str == expectedPlatformFields[field]), (
            f"Expected value {expectedPlatformFields[field]} for field "
            f"{field}, but got {values[0].value.str}")

    i64Fields = [
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SLOT_NUMBER,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_TRAY_INDEX,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_HOST_ID,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_PEER_TYPE,
        dcgm_fields.DCGM_FI_DEV_PLATFORM_MODULE_ID
    ]
    for field in i64Fields:
        dcgm_agent_internal.dcgmWatchFieldValue(
            handle, gpuIds[0], field, 1, 3600.0, 0)
        dcgm_agent.dcgmUpdateAllFields(handle, 1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            handle, gpuIds[0], [field])
        assert (
            values[0].value.i64 == expectedPlatformFields[field]), (
            f"Expected value {expectedPlatformFields[field]} for field "
            f"{field}, but got {values[0].value.i64}")


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_only_with_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(30)
@test_utils.run_only_if_mig_is_disabled()
@test_utils.run_with_nvml_injected_gpus()
def test_chassis_serial_number_empty_value(handle, gpuIds):
    """
    This test injects empty chassis serial number field and verifies that blank string value is retrieved.
    """

    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_PLATFORMINFO
    injectedRet.values[0].value.PlatformInfo.chassisSerialNumber = bytes.fromhex(
        "")
    injectedRet.valueCount = 1
    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIds[0], "PlatformInfo", None, 0, injectedRet)
    assert (ret == dcgm_structs.DCGM_ST_OK)

    expectedValue = dcgmvalue.DCGM_STR_BLANK
    dcgm_agent_internal.dcgmWatchFieldValue(
        handle,
        gpuIds[0],
        dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER,
        1,
        3600.0,
        0)
    dcgm_agent.dcgmUpdateAllFields(handle, 1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        handle, gpuIds[0], [dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER])
    assert (
        values[0].value.str == expectedValue), (
        f"Expected value {expectedValue} for field "
        f"{dcgm_fields.DCGM_FI_DEV_PLATFORM_CHASSIS_SERIAL_NUMBER}, "
        f"but got {values[0].value.str}")


def helper_inject_ber_float(
        handle,
        gpuIds,
        berFieldId,
        berFloatFieldId,
        fakeBer,
        expectedBerFloat):
    """Helper function to inject and verify BER values

    Args:
        handle: DCGM handle
        gpuIds: List of GPU IDs
        berFieldId: Field ID for raw BER value
        berFloatFieldId: Field ID for decoded BER float value
        fakeBer: Raw BER value to inject
        expectedBerFloat: Expected decoded float value
    """
    gpuId = gpuIds[0]
    injectionOffset = 1

    logger.debug(f"Testing BER injection - berFieldId: {berFieldId}, berFloatFieldId: {berFloatFieldId}, "
                 f"fakeBer: {fakeBer}, expectedBerFloat: {expectedBerFloat}")

    inject_nvml_value(handle, gpuId, berFieldId, fakeBer, injectionOffset)

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    updateIntervalUsec = 10000  # 0.1sec

    # Set watches on both fields
    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, berFieldId, updateIntervalUsec, 1, 2)
    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, berFloatFieldId, updateIntervalUsec, 1, 2)
    dcgmSystem.UpdateAllFields(1)

    # Obtain and verify raw BER value
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        dcgmHandle.handle, gpuId, [berFieldId])
    assert values[0].value.i64 == fakeBer, (
        f"BER value mismatch. Expected {fakeBer}, got "
        f"{values[0].value.i64}")

    # Sleep required for float value update; UpdateAllFields() does not
    # address this
    time.sleep(0.01)

    # Obtain and verify float BER value
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        dcgmHandle.handle, gpuId, [berFloatFieldId])

    assert abs(values[0].value.dbl - expectedBerFloat) < 1e-300, \
        f"BER float value mismatch. Expected {expectedBerFloat}, got {values[0].value.dbl}"

    # Clear cache at end of test
    dcgm_agent_internal.dcgmUnwatchFieldValue(
        dcgmHandle.handle, gpuId, berFieldId, True)
    dcgm_agent_internal.dcgmUnwatchFieldValue(
        dcgmHandle.handle, gpuId, berFloatFieldId, True)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('B200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_ber_fields(handle, gpuIds):
    # Test various BER values and edge cases
    test_cases = [
        # Max value case
        (4095, 15.0 * pow(10.0, -255.0)),
        # Blackwell aggregate healthy floor (mantissa 15, exponent 238)
        (73710, 15.0 * pow(10.0, -238.0)),
        # Zero case
        (0, 0.0),
        # Some normal cases with different mantissa/exponent combinations
        (1000, 3.0 * pow(10.0, -232)),  # mantissa=3, exp=-232
        (1025, 4.0 * pow(10.0, -1.0)),  # mantissa=4, exp=-1
        (2048, 8.0 * pow(10.0, 0.0)),   # mantissa=8, exp=0
        (3072, 12.0 * pow(10.0, 0.0)),  # mantissa=12, exp=0
        (513, 2.0 * pow(10.0, -1.0)),   # mantissa=2, exp=1
    ]

    fields = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_SYMBOL_BER_RAW,
         dcgm_fields.DCGM_FI_DEV_NVLINK_SYMBOL_BER_RATIO),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RAW,
         dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RATIO),
    ]

    for berFieldId, berFloatFieldId in fields:
        for fakeBer, expectedBerFloat in test_cases:
            helper_inject_ber_float(
                handle,
                gpuIds,
                berFieldId,
                berFloatFieldId,
                fakeBer,
                expectedBerFloat
            )


def helper_check_field_values(handle, gpuIds, field_id, test_values):
    """Helper to test fields with various values"""
    gpuId = gpuIds[0]
    injectionOffset = 1

    for fake_value in test_values:
        inject_nvml_value(handle, gpuId, field_id, fake_value, injectionOffset)

        dcgmHandle = pydcgm.DcgmHandle(handle=handle)
        dcgmSystem = dcgmHandle.GetSystem()
        dcgm_agent_internal.dcgmWatchFieldValue(
            dcgmHandle.handle, gpuId, field_id, 10000, 1.0, 1)
        dcgmSystem.UpdateAllFields(1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            dcgmHandle.handle, gpuId, [field_id])
        assert values[0].value.i64 == fake_value, (
            f"Expected {fake_value} but got {values[0].value.i64}")

        dcgm_agent_internal.dcgmUnwatchFieldValue(
            dcgmHandle.handle, gpuId, field_id, True)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('B200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_error_fields(handle, gpuIds):
    """Test NVLink error counter fields with various values"""
    test_values = [0, 42, 2**31 - 1, 2**63 - 1]
    helper_check_field_values(
        handle,
        gpuIds,
        dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL,
        test_values)
    helper_check_field_values(
        handle,
        gpuIds,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_SYMBOL_ERROR_TOTAL,
        test_values)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_error_counter(handle, gpuIds):
    gpuId = gpuIds[0]

    def mock_nvlink_error_counter(handle, gpuId, linkId, counterType, value):
        injectedRet = nvml_injection.c_injectNvmlRet_t()
        injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
        injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_ULONG_LONG
        injectedRet.values[0].value.ULongLong = value
        injectedRet.valueCount = 1

        extraKeysType = nvml_injection_structs.c_injectNvmlVal_t * 2
        extraKeys = extraKeysType()
        extraKeys[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_UINT
        extraKeys[0].value.UInt = linkId
        extraKeys[1].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_NVLINKERRORCOUNTER
        extraKeys[1].value.NvLinkErrorCounter = counterType

        ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
            handle, gpuId, "NvLinkErrorCounter", extraKeys, 2, injectedRet)
        assert (ret == dcgm_structs.DCGM_ST_OK)

    def validate_nvlink_error_value(handle, gpuId, fieldId, expectedValue):
        entity = dcgm_structs.c_dcgmGroupEntityPair_t()
        entity.entityGroupId = dcgm_fields.DCGM_FE_GPU
        entity.entityId = gpuId

        fieldValues = dcgm_agent.dcgmEntitiesGetLatestValues(
            handle, [entity], [fieldId], dcgm_structs.DCGM_FV_FLAG_LIVE_DATA)
        assert (len(fieldValues) ==
                1), f"Expected 1 field value, got {len(fieldValues)}"
        fieldValue = fieldValues[0]
        expected_version = dcgm_structs.dcgmFieldValue_version2
        assert fieldValue.version == expected_version, (
            f"Version was {fieldValue.version}, expected "
            f"{expected_version}")
        assert fieldValue.status == dcgm_structs.DCGM_ST_OK, (
            f"Status was {fieldValue.status}, expected "
            f"{dcgm_structs.DCGM_ST_OK}")
        assert (fieldValue.ts !=
                0), f"Timestamp was {fieldValue.ts}, expected non-zero"
        assert (fieldValue.unused ==
                0), f"Unused was {fieldValue.unused}, expected 0"
        expected_type = ord(dcgm_fields.DCGM_FT_INT64)
        assert fieldValue.fieldType == expected_type, (
            f"Field type was {fieldValue.fieldType}, expected "
            f"{expected_type}")
        assert fieldValue.value.i64 == expectedValue, (
            f"Field value was {fieldValue.value.i64}, expected "
            f"{expectedValue}")

    # Define the field mappings for NVLink error counters
    # Format: {DCGM_Field_ID: [linkId, nvmlCounterType]}
    fieldMap = {
        # CRC Flit Error fields (per link)
        # NV Link flow control CRC Error Counter
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L0_TOTAL: [0, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L1_TOTAL: [1, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L2_TOTAL: [2, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L3_TOTAL: [3, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L4_TOTAL: [4, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L5_TOTAL: [5, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L6_TOTAL: [6, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L7_TOTAL: [7, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L8_TOTAL: [8, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L9_TOTAL: [9, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L10_TOTAL: [10, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L11_TOTAL: [11, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L12_TOTAL: [12, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L13_TOTAL: [13, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L14_TOTAL: [14, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L15_TOTAL: [15, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L16_TOTAL: [16, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_L17_TOTAL: [17, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT],

        # CRC Data Error fields (per link)
        # NV Link data CRC Error Counter
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L0_TOTAL: [0, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L1_TOTAL: [1, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L2_TOTAL: [2, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L3_TOTAL: [3, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L4_TOTAL: [4, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L5_TOTAL: [5, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L6_TOTAL: [6, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L7_TOTAL: [7, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L8_TOTAL: [8, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L9_TOTAL: [9, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L10_TOTAL: [10, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L11_TOTAL: [11, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L12_TOTAL: [12, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L13_TOTAL: [13, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L14_TOTAL: [14, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L15_TOTAL: [15, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L16_TOTAL: [16, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_L17_TOTAL: [17, dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA],

        # Replay Error fields (per link)
        # NV Link Replay Error Counter
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L0_TOTAL: [0, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L1_TOTAL: [1, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L2_TOTAL: [2, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L3_TOTAL: [3, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L4_TOTAL: [4, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L5_TOTAL: [5, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L6_TOTAL: [6, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L7_TOTAL: [7, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L8_TOTAL: [8, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L9_TOTAL: [9, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L10_TOTAL: [10, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L11_TOTAL: [11, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L12_TOTAL: [12, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L13_TOTAL: [13, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L14_TOTAL: [14, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L15_TOTAL: [15, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L16_TOTAL: [16, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L17_TOTAL: [17, dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY],

        # Recovery Error fields (per link)
        # NV Link Recovery Error Counter
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L0_TOTAL: [0, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L1_TOTAL: [1, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L2_TOTAL: [2, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L3_TOTAL: [3, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L4_TOTAL: [4, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L5_TOTAL: [5, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L6_TOTAL: [6, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L7_TOTAL: [7, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L8_TOTAL: [8, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L9_TOTAL: [9, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L10_TOTAL: [10, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L11_TOTAL: [11, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L12_TOTAL: [12, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L13_TOTAL: [13, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L14_TOTAL: [14, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L15_TOTAL: [15, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L16_TOTAL: [16, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L17_TOTAL: [17, dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY],
    }

    # We use the fieldId itself as the value to inject and validate
    for fieldId, params in fieldMap.items():
        linkId, counterType = params
        mock_nvlink_error_counter(handle, gpuId, linkId, counterType, fieldId)
        validate_nvlink_error_value(handle, gpuId, fieldId, fieldId)

    totalErrorCountFields = [
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL]
    for fieldId in totalErrorCountFields:
        inject_nvml_value(handle, gpuId, fieldId, fieldId, 0)
        validate_nvlink_error_value(handle, gpuId, fieldId, fieldId)


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_unrepairable_memory_query(handle, gpuIds):
    """Test unrepairable memory flag using runtime injection"""
    gpuId = gpuIds[0]
    fieldId = dcgm_fields.DCGM_FI_DEV_MEMORY_UNREPAIRABLE

    # Inject unrepairable memory present (value = 1)
    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_UNREPAIRABLEMEMORYSTATUS
    injectedRet.values[0].value.UnrepairableMemoryStatus.version = 0x1000008
    injectedRet.values[0].value.UnrepairableMemoryStatus.bUnrepairableMemory = 1
    injectedRet.valueCount = 1

    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuId, "UnrepairableMemoryFlag", None, 0, injectedRet)
    assert (ret == dcgm_structs.DCGM_ST_OK)

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, fieldId, 60000000, 3600.0, 0)
    dcgmSystem.UpdateAllFields(1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        dcgmHandle.handle, gpuId, [fieldId, ])

    assert values[0].value.i64 == 1, (
        f"Expected 1 (unrepairable memory present), got "
        f"{values[0].value.i64}")


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus()
def test_nvlink_state_field(handle, gpuIds):
    """Test NVLink state field can be read and returns valid state values using dcgm_link_t entities"""
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuId = gpuIds[0]

    # Test multiple link indices
    testLinkIndices = [0, 1, 2, 5, 10]  # Sample of different link indices
    validStates = [0, 1]  # Inactive, Active

    for linkIndex in testLinkIndices:
        # Create dcgm_link_t entity for this GPU and link
        link = dcgm_structs.c_dcgm_link_t()
        link.type = dcgm_fields.DCGM_FE_GPU  # Link belongs to a GPU
        link.index = linkIndex               # Link index
        link.id = gpuId                      # GPU ID
        linkEntityId = link.raw

        # Create entity pair for the link
        linkEntity = dcgm_structs.c_dcgmGroupEntityPair_t()
        linkEntity.entityGroupId = dcgm_fields.DCGM_FE_LINK
        linkEntity.entityId = linkEntityId

        # Create group with the link entity
        groupObj = systemObj.GetGroupWithEntities(
            f'nvlink_state_test_L{linkIndex}', [linkEntity])

        # Create field group with the NVLink state field
        fieldGroupObj = pydcgm.DcgmFieldGroup(
            handleObj, f"nvlink_state_group_L{linkIndex}", [
                dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS])

        # Set up field watcher (use EntityWatcher for DCGM_FE_LINK entities)
        fieldWatcher = dcgm_field_helpers.DcgmFieldGroupEntityWatcher(
            handle,
            groupObj.GetId(),
            fieldGroupObj,
            dcgm_structs.DCGM_OPERATION_MODE_AUTO,
            100000,  # 100ms update frequency
            86400.0,  # 24 hour max age
            100, 0   # maxKeepSamples, startTimestamp
        )

        # Verify we have values for our link entity
        if dcgm_fields.DCGM_FE_LINK in fieldWatcher.values and linkEntityId in fieldWatcher.values[
                dcgm_fields.DCGM_FE_LINK]:
            entityValues = fieldWatcher.values[dcgm_fields.DCGM_FE_LINK][linkEntityId]

            if dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS in entityValues:
                for value in entityValues[dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS]:
                    if not value.isBlank:
                        assert value.value in validStates, (
                            f"Invalid NVLink state {value.value} for link "
                            f"{linkIndex} on GPU {gpuId}. Expected one of "
                            f"{validStates}")


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus()
def test_nvlink_state_field_injection(handle, gpuIds):
    """Test NVLink state field injection works correctly using dcgm_link_t entities"""
    handleObj = pydcgm.DcgmHandle(handle=handle)
    systemObj = handleObj.GetSystem()
    gpuId = gpuIds[0]

    # Test injecting different NVLink states for different links
    testCases = [
        (0, 0),  # Link 0: Inactive
        (1, 1),  # Link 1: Active
    ]

    for linkIndex, expectedValue in testCases:
        # Create dcgm_link_t entity for this GPU and link
        link = dcgm_structs.c_dcgm_link_t()
        link.type = dcgm_fields.DCGM_FE_GPU  # Link belongs to a GPU
        link.index = linkIndex               # Link index
        link.id = gpuId                      # GPU ID
        linkEntityId = link.raw

        # Create entity pair for the link
        linkEntity = dcgm_structs.c_dcgmGroupEntityPair_t()
        linkEntity.entityGroupId = dcgm_fields.DCGM_FE_LINK
        linkEntity.entityId = linkEntityId

        # Create group with the link entity
        groupObj = systemObj.GetGroupWithEntities(
            f'nvlink_injection_test_L{linkIndex}', [linkEntity])

        # Create field group with the NVLink state field
        fieldGroupObj = pydcgm.DcgmFieldGroup(
            handleObj, f"nvlink_injection_group_L{linkIndex}", [
                dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS])

        # Set up field watcher (use EntityWatcher for DCGM_FE_LINK entities)
        fieldWatcher = dcgm_field_helpers.DcgmFieldGroupEntityWatcher(
            handle,
            groupObj.GetId(),
            fieldGroupObj,
            dcgm_structs.DCGM_OPERATION_MODE_AUTO,
            3_600_000_000,
            300.0,
            100,
            0)

        # Inject the test value using the link entity
        ret = dcgm_field_injection_helpers.inject_field_value_i64(
            handle,
            linkEntityId,
            dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS,
            expectedValue,
            0,
            dcgm_fields.DCGM_FE_LINK)
        assert ret == dcgm_structs.DCGM_ST_OK, f"Failed to inject value {expectedValue} for link {linkIndex}"

        fieldWatcher.GetAllSinceLastCall()

        # Verify the injected value
        assert dcgm_fields.DCGM_FE_LINK in fieldWatcher.values, "No LINK entities found in watcher values"
        assert linkEntityId in fieldWatcher.values[dcgm_fields.DCGM_FE_LINK], (
            f"Link entity {linkEntityId:08x} not found in watcher values")

        entityValues = fieldWatcher.values[dcgm_fields.DCGM_FE_LINK][linkEntityId]
        assert dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS in entityValues, f"NVLink state field not found for link {linkIndex}"

        values = entityValues[dcgm_fields.DCGM_FI_DEV_NVLINK_LINK_STATUS]
        assert len(
            values) > 0, f"No values found for NVLink state field on link {linkIndex}"

        actualValue = values[-1].value  # Get the latest value
        assert actualValue == expectedValue, f"Expected injected value {expectedValue} for link {linkIndex}, got {actualValue}"


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_injection_gpus()
def test_gpu_recovery_action_field_values(handle, gpuIds):
    """Test GPU recovery action field retrieval with all enum values and special cases"""
    field_id = dcgm_fields.DCGM_FI_DEV_GPU_RECOVERY_ACTION
    gpuId = gpuIds[0]

    # Test all valid enum values from nvmlDeviceGpuRecoveryAction_t
    # 0=NONE, 1=GPU_RESET, 2=NODE_REBOOT, 3=DRAIN_P2P, 4=DRAIN_AND_RESET,
    # 5=RECOVER_IMEX_DOMAIN
    test_values = list(range(0, 6))

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    for fake_value in test_values:
        ret = dcgm_field_injection_helpers.inject_field_value_i64(
            handle, gpuId, field_id, fake_value, 0)
        assert ret == dcgm_structs.DCGM_ST_OK, f"Failed to inject value {fake_value}"

        dcgm_agent_internal.dcgmWatchFieldValue(
            dcgmHandle.handle, gpuId, field_id, 10000, 1.0, 1)
        dcgmSystem.UpdateAllFields(1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            dcgmHandle.handle, gpuId, [field_id])
        assert values[0].value.i64 == fake_value, (
            f"Expected {fake_value} but got {values[0].value.i64}")
        dcgm_agent_internal.dcgmUnwatchFieldValue(
            dcgmHandle.handle, gpuId, field_id, True)

    # Test BLANK case
    ret = dcgm_field_injection_helpers.inject_field_value_i64(
        handle, gpuId, field_id, dcgmvalue.DCGM_INT64_BLANK, 0)
    assert ret == dcgm_structs.DCGM_ST_OK

    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, field_id, 10000, 1.0, 1)
    dcgmSystem.UpdateAllFields(1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        dcgmHandle.handle, gpuId, [field_id])
    assert dcgmvalue.DCGM_INT64_IS_BLANK(values[0].value.i64), (
        f"Expected BLANK value but got {values[0].value.i64}")
    dcgm_agent_internal.dcgmUnwatchFieldValue(
        dcgmHandle.handle, gpuId, field_id, True)

    # Test NOT_SUPPORTED case
    ret = dcgm_field_injection_helpers.inject_field_value_i64(
        handle, gpuId, field_id, dcgmvalue.DCGM_INT64_NOT_SUPPORTED, 0)
    assert ret == dcgm_structs.DCGM_ST_OK

    dcgm_agent_internal.dcgmWatchFieldValue(
        dcgmHandle.handle, gpuId, field_id, 10000, 1.0, 1)
    dcgmSystem.UpdateAllFields(1)
    values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
        dcgmHandle.handle, gpuId, [field_id])
    assert values[0].value.i64 == dcgmvalue.DCGM_INT64_NOT_SUPPORTED, (
        f"Expected NOT_SUPPORTED value but got {values[0].value.i64}")
    dcgm_agent_internal.dcgmUnwatchFieldValue(
        dcgmHandle.handle, gpuId, field_id, True)


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
def test_nvlink_count_aggregate_behavior_real_hardware(handle, gpuIds):
    """
    Test NVLink COUNT fields return correct values based on NVLink version.

    - NVLink4 and older: Fields should return NOT_SUPPORTED/BLANK
    - NVLink5 and newer: DCGM returns aggregate (sum of all links)

    Compares DCGM field values against nvidia-smi to verify correct behavior.
    """
    import subprocess

    def parse_nvlink_stats(output, pattern, link_filter=None):
        """Parse nvidia-smi nvlink output. Returns sum of all links, or single link value if link_filter set."""
        total, found = 0, False
        for line in output.splitlines():
            if "Malformed" in line and "Malformed" not in pattern:
                continue
            if pattern.lower() not in line.lower():
                continue
            if link_filter and link_filter not in line:
                continue
            try:
                value = int(line.split()[-1])
                if link_filter:
                    return value
                total += value
                found = True
            except (ValueError, IndexError):
                continue
        return total if found else None

    def get_dcgm_value(handle, system, gpu_id, field_id):
        """Watch field, update, get value, unwatch. Returns (value, is_blank)."""
        dcgm_agent_internal.dcgmWatchFieldValue(
            handle, gpu_id, field_id, 10000, 1.0, 1)
        system.UpdateAllFields(1)
        values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
            handle, gpu_id, [field_id])
        val = values[0].value.i64
        dcgm_agent_internal.dcgmUnwatchFieldValue(
            handle, gpu_id, field_id, True)
        return val, dcgmvalue.DCGM_INT64_IS_BLANK(val)

    gpuId = gpuIds[0]
    chip_arch = dcgm_agent.dcgmGetGpuChipArchitecture(handle, gpuId)
    is_nvlink5 = chip_arch >= dcgm_structs.DCGM_CHIP_ARCH_BLACKWELL

    nvlinkStr = 'NVLink5+' if is_nvlink5 else 'NVLink4-'
    logger.info(
        f"GPU {gpuId} arch: {chip_arch} ({nvlinkStr})")

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    # Get nvidia-smi output once for NVLink5+ validation
    nvml_output = None
    if is_nvlink5:
        try:
            result = subprocess.run(
                ["nvidia-smi", "nvlink", "-i", str(gpuId), "-e"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, timeout=10)
            nvml_output = result.stdout if result.returncode == 0 else None
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    # NVLink COUNT fields to test
    test_fields = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL, "Tx packets"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL, "Tx bytes"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL, "Rx packets"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL, "Rx bytes"),
    ]

    results = {
        "validated": 0,
        "not_supported": 0,
        "inconclusive": 0,
        "skipped": 0}
    failed_fields = []

    for field_id, field_name in test_fields:
        dcgm_value, is_blank = get_dcgm_value(
            dcgmHandle.handle, dcgmSystem, gpuId, field_id)

        # NVLink4-: expect NOT_SUPPORTED
        if not is_nvlink5:
            if is_blank:
                logger.info(
                    f"{field_name}: NOT_SUPPORTED as expected on NVLink4-")
                results["not_supported"] += 1
            else:
                logger.warning(
                    f"{field_name}: got {dcgm_value}, expected NOT_SUPPORTED on NVLink4-")
            continue

        # NVLink5+: validate aggregate behavior
        if is_blank or nvml_output is None:
            logger.warning(
                f"{field_name}: skipped (blank={is_blank}, "
                f"nvml_available={nvml_output is not None})")
            results["skipped"] += 1
            continue

        agg = parse_nvlink_stats(nvml_output, field_name)
        link0 = parse_nvlink_stats(nvml_output, field_name, "Link 0:")

        if agg is None or link0 is None:
            logger.warning(
                f"{field_name}: skipped (could not parse nvidia-smi)")
            results["skipped"] += 1
            continue

        logger.info(
            f"{field_name}: DCGM={dcgm_value}, aggregate={agg}, Link0={link0}")

        # Inconclusive if aggregate == link0 (single active link)
        if agg == link0:
            logger.info(f"{field_name}: INCONCLUSIVE (aggregate == Link0)")
            results["inconclusive"] += 1
            continue

        # Validate: DCGM should be closer to aggregate than to link0
        diff_agg, diff_link0 = abs(dcgm_value - agg), abs(dcgm_value - link0)
        if diff_agg < diff_link0:
            results["validated"] += 1
        else:
            failed_fields.append(
                f"{field_name}: DCGM={dcgm_value} closer to Link0({link0}) than aggregate({agg})")

    # Log summary
    logger.info(f"Results: {results}, failures: {len(failed_fields)}")

    if failed_fields:
        raise AssertionError(
            "NVLink5+ aggregate validation failed:\n  " +
            "\n  ".join(failed_fields))

    if is_nvlink5:
        logger.info(
            f"NVLink5+: Validated {results['validated']}/{len(test_fields)} fields with aggregate values")
    else:
        logger.info(
            f"NVLink4-: {results['not_supported']}/{len(test_fields)} fields returned NOT_SUPPORTED as expected")


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('B200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_count_aggregate_behavior_injection(handle, gpuIds):
    """
    Test all NVLink COUNT fields can be injected and retrieved correctly.

    This is a basic sanity test using NVML injection to verify that:
    1. All 34 NVLink COUNT fields can have values injected
    2. The injected values can be retrieved via DCGM
    3. The basic injection -> retrieval path works correctly

    Uses B200.yaml (Blackwell) as the injection SKU.
    """
    gpuId = gpuIds[0]

    # All NVLink COUNT fields that use aggregate behavior on NVLink5+
    nvlink_count_fields = [
        # TX/RX packets and bytes (4 fields)
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL,
        # Error counters (12 fields)
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_MALFORMED_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_DROPPED_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_REMOTE_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_GENERAL_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_INTEGRITY_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_DISCARD_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_SUCCESSFUL_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_EVENT_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_SYMBOL_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_SYMBOL_BER_RAW,
        # Effective errors/BER (2 fields)
        dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_BER_RAW,
    ]

    # Add FEC history fields (16 fields)
    for i in range(16):
        nvlink_count_fields.append(
            getattr(dcgm_fields, f'DCGM_FI_DEV_NVLINK_COUNT_FEC_HISTORY_{i}'))

    # Test value to inject
    test_value = 12345678

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    passed_count = 0
    failed_fields = []

    for field_id in nvlink_count_fields:
        try:
            # Inject the test value
            ret = dcgm_field_injection_helpers.inject_field_value_i64(
                handle, gpuId, field_id, test_value, 0)
            if ret != dcgm_structs.DCGM_ST_OK:
                failed_fields.append((field_id, f"inject failed with {ret}"))
                continue

            # Watch and update the field
            dcgm_agent_internal.dcgmWatchFieldValue(
                dcgmHandle.handle, gpuId, field_id, 10000, 1.0, 1)
            dcgmSystem.UpdateAllFields(1)

            # Retrieve the value
            values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
                dcgmHandle.handle, gpuId, [field_id])
            actual_value = values[0].value.i64

            # Verify the value matches
            if actual_value != test_value:
                failed_fields.append(
                    (field_id, f"expected {test_value}, got {actual_value}"))
            else:
                passed_count += 1

            dcgm_agent_internal.dcgmUnwatchFieldValue(
                dcgmHandle.handle, gpuId, field_id, True)

        except Exception as e:
            failed_fields.append((field_id, f"exception: {e}"))

    logger.info(
        f"NVLink COUNT fields injection test: {passed_count}/{len(nvlink_count_fields)} passed")

    if failed_fields:
        error_msg = "Failed fields:\n"
        for field_id, reason in failed_fields:
            error_msg += f"  Field {field_id}: {reason}\n"
        assert False, error_msg


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('GB200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_c2c_link_fields(handle, gpuIds):
    '''
    Test C2C link fields have values

    * DCGM_FI_DEV_C2C_LINK_ERROR_TOTAL
    * DCGM_FI_DEV_C2C_LINK_REPLAY_ERROR_TOTAL
    * DCGM_FI_DEV_C2C_LINK_REPLAY_ERROR_B2B_TOTAL
    * DCGM_FI_DEV_C2C_LINK_POWER_STATUS
    '''
    gpuId = gpuIds[0]
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    fieldIds = [
        dcgm_fields.DCGM_FI_DEV_C2C_LINK_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_C2C_LINK_REPLAY_ERROR_TOTAL,
        dcgm_fields.DCGM_FI_DEV_C2C_LINK_REPLAY_ERROR_B2B_TOTAL,
        dcgm_fields.DCGM_FI_DEV_C2C_LINK_POWER_STATUS,
    ]
    fieldGroup = pydcgm.DcgmFieldGroup(
        dcgmHandle, "test_c2c_link_fields", fieldIds)
    group = DcgmGroup.DcgmGroup(
        dcgmHandle, groupName="test_c2c_link_fields")
    group.AddGpu(gpuId)
    group.samples.WatchFields(fieldGroup, 1000000, 3600.0, 0)

    dcgmSystem.UpdateAllFields(1)

    values = group.samples.GetLatest_v2(fieldGroup)
    for fieldId in fieldIds:
        assert values.values[dcgm_fields.DCGM_FE_GPU][gpuId][
            fieldId][0].isBlank == False, f"Field {fieldId} is blank"


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('B200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_fec_history_fields(handle, gpuIds):
    '''
    Test DCGM_FI_DEV_NVLINK_COUNT_FEC_HISTORY_* fields have values
    '''
    gpuId = gpuIds[0]
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    fieldIds = [
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_0_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_1_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_2_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_3_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_4_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_5_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_6_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_7_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_8_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_9_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_10_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_11_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_12_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_13_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_14_TOTAL,
        dcgm_fields.DCGM_FI_DEV_NVLINK_FEC_HISTORY_15_TOTAL,
    ]
    fieldGroup = pydcgm.DcgmFieldGroup(
        dcgmHandle, "test_nvlink_fec_history_fields", fieldIds)
    group = DcgmGroup.DcgmGroup(
        dcgmHandle, groupName="test_nvlink_fec_history_fields")
    group.AddGpu(gpuId)
    group.samples.WatchFields(fieldGroup, 1000000, 3600.0, 0)

    dcgmSystem.UpdateAllFields(1)

    values = group.samples.GetLatest_v2(fieldGroup)
    for fieldId in fieldIds:
        assert values.values[dcgm_fields.DCGM_FE_GPU][gpuId][
            fieldId][0].isBlank == False, f"Field {fieldId} is blank"


def _encode_link_entity(gpu_id, link_index):
    """Encode GPU link entity ID using dcgm_link_t structure."""
    link = dcgm_structs.c_dcgm_link_t()
    link.type = dcgm_fields.DCGM_FE_GPU
    link.index = link_index
    link.id = gpu_id
    return link.raw


def _make_link_entity(gpu_id, link_index):
    entity = dcgm_structs.c_dcgmGroupEntityPair_t()
    entity.entityGroupId = dcgm_fields.DCGM_FE_LINK
    entity.entityId = _encode_link_entity(gpu_id, link_index)
    return entity


def _assert_latest_link_i64_value(handle, entity, field_id, flags, expected_value=None):
    fieldValues = dcgm_agent.dcgmEntitiesGetLatestValues(
        handle, [entity], [field_id], flags)
    assert len(fieldValues) == 1, (
        f"Expected 1 field value for field {field_id}, got {len(fieldValues)}")

    fieldValue = fieldValues[0]
    assert fieldValue.version == dcgm_structs.dcgmFieldValue_version2, (
        f"Field {field_id} version was {fieldValue.version}, expected "
        f"{dcgm_structs.dcgmFieldValue_version2}")
    assert fieldValue.entityGroupId == dcgm_fields.DCGM_FE_LINK, (
        f"Field {field_id} entity group was {fieldValue.entityGroupId}, "
        f"expected {dcgm_fields.DCGM_FE_LINK}")
    assert fieldValue.entityId == entity.entityId, (
        f"Field {field_id} entity id was {fieldValue.entityId}, expected "
        f"{entity.entityId}")
    assert fieldValue.fieldId == field_id, (
        f"Field id was {fieldValue.fieldId}, expected {field_id}")
    assert fieldValue.status == dcgm_structs.DCGM_ST_OK, (
        f"Field {field_id} status was {fieldValue.status}, expected "
        f"{dcgm_structs.DCGM_ST_OK}")
    assert fieldValue.ts != 0, f"Field {field_id} timestamp was 0"
    assert fieldValue.unused == 0, (
        f"Field {field_id} unused was {fieldValue.unused}, expected 0")
    assert fieldValue.fieldType == ord(dcgm_fields.DCGM_FT_INT64), (
        f"Field {field_id} type was {fieldValue.fieldType}, expected "
        f"{ord(dcgm_fields.DCGM_FT_INT64)}")
    assert not dcgmvalue.DCGM_INT64_IS_BLANK(fieldValue.value.i64), (
        f"Field {field_id} returned blank value {fieldValue.value.i64}")

    if expected_value is not None:
        assert fieldValue.value.i64 == expected_value, (
            f"Field {field_id} value was {fieldValue.value.i64}, expected "
            f"{expected_value}")

    return fieldValue.value.i64


def _inject_nvlink_error_counter(handle, gpu_id, link_index, counter_type, value):
    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_ULONG_LONG
    injectedRet.values[0].value.ULongLong = value
    injectedRet.valueCount = 1

    extraKeysType = nvml_injection_structs.c_injectNvmlVal_t * 2
    extraKeys = extraKeysType()
    extraKeys[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_UINT
    extraKeys[0].value.UInt = link_index
    extraKeys[1].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_NVLINKERRORCOUNTER
    extraKeys[1].value.NvLinkErrorCounter = counter_type

    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpu_id, "NvLinkErrorCounter", extraKeys, 2, injectedRet)
    assert ret == dcgm_structs.DCGM_ST_OK


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('Rubin.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_error_counter_per_link_fields(handle, gpuIds):
    gpuId = gpuIds[0]
    linkIndex = 18
    entity = _make_link_entity(gpuId, linkIndex)
    fieldMap = {
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_PER_LINK_TOTAL:
            dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_FLIT,
        dcgm_fields.DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_PER_LINK_TOTAL:
            dcgm_nvml.NVML_NVLINK_ERROR_DL_CRC_DATA,
        dcgm_fields.DCGM_FI_DEV_NVLINK_REPLAY_ERROR_PER_LINK_TOTAL:
            dcgm_nvml.NVML_NVLINK_ERROR_DL_REPLAY,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_PER_LINK_TOTAL:
            dcgm_nvml.NVML_NVLINK_ERROR_DL_RECOVERY,
    }

    for fieldId, counterType in fieldMap.items():
        expectedValue = 900000 + fieldId
        _inject_nvlink_error_counter(
            handle, gpuId, linkIndex, counterType, expectedValue)
        _assert_latest_link_i64_value(
            handle,
            entity,
            fieldId,
            dcgm_structs.DCGM_FV_FLAG_LIVE_DATA,
            expectedValue)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('Rubin.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_field_values_per_link_throughput_fields(handle, gpuIds):
    gpuId = gpuIds[0]
    entity = _make_link_entity(gpuId, 18)
    fieldIds = [
        dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK,
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_THROUGHPUT_PER_LINK,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_THROUGHPUT_PER_LINK,
        dcgm_fields.DCGM_FI_DEV_NVLINK_THROUGHPUT_PER_LINK_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PER_LINK_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PER_LINK_BYTES_PER_SECOND,
    ]

    for fieldId in fieldIds:
        value = _assert_latest_link_i64_value(
            handle, entity, fieldId, dcgm_structs.DCGM_FV_FLAG_LIVE_DATA)
        assert value >= 0, f"Field {fieldId} value was negative: {value}"


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('Rubin.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_gpm_per_link_prof_fields(handle, gpuIds):
    gpuId = gpuIds[0]
    linkIndex = 18
    linkEntity = _make_link_entity(gpuId, linkIndex)
    fieldIds = [
        dcgm_fields.DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND,
        dcgm_fields.DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND,
    ]

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    group = DcgmGroup.DcgmGroup(
        dcgmHandle, groupName="test_nvlink_gpm_per_link_prof_fields")
    group.AddEntity(dcgm_fields.DCGM_FE_LINK, linkEntity.entityId)
    fieldGroup = pydcgm.DcgmFieldGroup(
        dcgmHandle, "test_nvlink_gpm_per_link_prof_fields", fieldIds)

    # Make sure we fail when trying to watch too frequently
    watchFailed = False
    try:
        group.samples.WatchFields(fieldGroup, 1000, 3600.0, 0)
    except dcgm_structs.DCGMError_WatchFrequency:
        watchFailed = True

    assert watchFailed, "Should have failed to watch GPM fields at 1 ms interval"

    try:
        group.samples.WatchFields(fieldGroup, 100000, 3600.0, 0)

        for _ in range(20):
            dcgmSystem.UpdateAllFields(1)
            values = group.samples.GetLatest_v2(fieldGroup)
            linkValues = values.values.get(dcgm_fields.DCGM_FE_LINK, {}).get(
                linkEntity.entityId, {})

            if all(fieldId in linkValues and len(linkValues[fieldId]) > 0
                   and not linkValues[fieldId][0].isBlank
                   for fieldId in fieldIds):
                break
            time.sleep(0.1)
        else:
            raise AssertionError(
                "Link-scoped GPM NVLink prof fields did not update")

        for fieldId in fieldIds:
            sample = linkValues[fieldId][0]
            assert sample.value >= 0, (
                f"Field {fieldId} value was negative: {sample.value}")
    finally:
        group.samples.UnwatchFields(fieldGroup)
        fieldGroup.Delete()


@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_only_with_live_gpus()
def test_nvlink_count_perlink_real_hardware(handle, gpuIds):
    """
    Test NVLink COUNT fields per-link queries on real hardware.
    NVLink4-: expects NOT_SUPPORTED. NVLink5+: validates against nvidia-smi.
    """
    import subprocess

    def get_perlink_value(gpu_id, link_index, field_id):
        entity = dcgm_structs.c_dcgmGroupEntityPair_t()
        entity.entityGroupId = dcgm_fields.DCGM_FE_LINK
        entity.entityId = _encode_link_entity(gpu_id, link_index)
        try:
            fv = dcgm_agent.dcgmEntitiesGetLatestValues(
                handle, [entity], [field_id], dcgm_structs.DCGM_FV_FLAG_LIVE_DATA)
            val = fv[0].value.i64 if fv else None
            return val, val is None or dcgmvalue.DCGM_INT64_IS_BLANK(val)
        except dcgm_structs.DCGMError:
            return None, True

    def parse_nvlink_stats(output, pattern, link_index):
        link_filter = f"Link {link_index}:"
        for line in output.splitlines():
            if pattern.lower() in line.lower() and link_filter in line:
                try:
                    return int(line.split()[-1])
                except (ValueError, IndexError):
                    pass
        return None

    gpuId = gpuIds[0]
    chip_arch = dcgm_agent.dcgmGetGpuChipArchitecture(handle, gpuId)
    is_nvlink5 = chip_arch >= dcgm_structs.DCGM_CHIP_ARCH_BLACKWELL
    logger.info(
        f"GPU {gpuId} arch: {chip_arch} ({'NVLink5+' if is_nvlink5 else 'NVLink4-'})")

    test_fields = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL, "Tx packets"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL, "Tx bytes"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL, "Rx packets"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL, "Rx bytes"),
    ]

    nvml_output = None
    if is_nvlink5:
        try:
            result = subprocess.run(
                ["nvidia-smi", "nvlink", "-i", str(gpuId), "-e"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, timeout=10)
            nvml_output = result.stdout if result.returncode == 0 else None
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    results = {
        "validated": 0,
        "not_supported": 0,
        "not_active": 0,
        "skipped": 0}
    failed = []

    for link_idx in [0, 5, 17]:
        for field_id, name in test_fields:
            val, is_blank = get_perlink_value(gpuId, link_idx, field_id)

            if not is_nvlink5:
                results["not_supported" if is_blank else "skipped"] += 1
                continue

            if is_blank:
                results["not_active"] += 1
                continue

            nvml_val = parse_nvlink_stats(
                nvml_output, name, link_idx) if nvml_output else None
            if nvml_val is None:
                results["skipped"] += 1
                continue

            if abs(val - nvml_val) <= max(nvml_val * 0.1, 1000):
                results["validated"] += 1
            else:
                failed.append(
                    f"Link {link_idx} {name}: DCGM={val} vs nvml={nvml_val}")

    logger.info(f"Results: {results}, failures: {len(failed)}")
    if failed:
        raise AssertionError(
            "Per-link validation failed:\n  " +
            "\n  ".join(failed))


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('B200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_count_perlink_live_injection(handle, gpuIds):
    """
    Injection stand-in for test_nvlink_count_perlink_real_hardware.

    Live FE_LINK COUNT reads via DCGM_FV_FLAG_LIVE_DATA (no DCGM cache inject).
    B200.yaml supplies NVML FieldValues so this hits ReadAndCacheNvLinkFields /
    ReadAndCacheNvLinkCountField for per-link COUNT fields.
    """
    gpuId = gpuIds[0]
    # Link 0: B200.yaml has COUNT FieldValues with scopeId 0
    link_indices = [0]
    fields = [
        (dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL, "Tx packets"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL, "Tx bytes"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL, "Rx packets"),
        (dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL, "Rx bytes"),
    ]

    failed = []
    validated = 0
    for link_idx in link_indices:
        for field_id, name in fields:
            entity = dcgm_structs.c_dcgmGroupEntityPair_t()
            entity.entityGroupId = dcgm_fields.DCGM_FE_LINK
            entity.entityId = _encode_link_entity(gpuId, link_idx)
            values = dcgm_agent.dcgmEntitiesGetLatestValues(
                handle, [entity], [field_id], dcgm_structs.DCGM_FV_FLAG_LIVE_DATA)
            if not values:
                failed.append(f"Link {link_idx} {name}: no values returned")
                continue
            val = values[0].value.i64
            status = values[0].status
            blank = dcgmvalue.DCGM_INT64_IS_BLANK(
                val) or status != dcgm_structs.DCGM_ST_OK
            logger.info(
                f"Link {link_idx} {name}: value={val} status={status} blank={blank}")
            if blank:
                failed.append(
                    f"Link {link_idx} {name}: blank/failed "
                    f"(value={val}, status={status})")
            else:
                validated += 1

    logger.info(
        f"Validated {validated}/{len(link_indices) * len(fields)} live FE_LINK COUNT reads")
    if failed:
        raise AssertionError(
            "Per-link live COUNT validation failed (injection):\n  " +
            "\n  ".join(failed))


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('B200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_nvlink_count_perlink_injection(handle, gpuIds):
    """
    Test NVLink COUNT fields per-link injection and retrieval.
    Uses B200.yaml (Blackwell) to simulate NVLink5+ hardware.
    """
    gpuId = gpuIds[0]

    fields = [dcgm_fields.DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL,
              dcgm_fields.DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL,
              dcgm_fields.DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL,
              dcgm_fields.DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL,
              dcgm_fields.DCGM_FI_DEV_NVLINK_RX_ERROR_TOTAL,
              dcgm_fields.DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL,
              ] + [getattr(dcgm_fields,
                           f'DCGM_FI_DEV_NVLINK_COUNT_FEC_HISTORY_{i}') for i in range(16)]

    passed, failed = 0, []
    test_link_indices = [0, 5, 10, 17]

    for link_idx in test_link_indices:
        link_eid = _encode_link_entity(gpuId, link_idx)

        for fid in fields:
            test_val = 12345678 + link_idx * 10000 + fid
            try:
                ret = dcgm_field_injection_helpers.inject_field_value_i64(
                    handle, link_eid, fid, test_val, 0, dcgm_fields.DCGM_FE_LINK)
                if ret != dcgm_structs.DCGM_ST_OK:
                    failed.append((link_idx, fid, f"inject failed: {ret}"))
                    continue

                entity = dcgm_structs.c_dcgmGroupEntityPair_t()
                entity.entityGroupId = dcgm_fields.DCGM_FE_LINK
                entity.entityId = link_eid

                fv = dcgm_agent.dcgmEntitiesGetLatestValues(
                    handle, [entity], [fid], 0)
                actual = fv[0].value.i64

                if actual == test_val:
                    passed += 1
                else:
                    failed.append(
                        (link_idx, fid, f"expected {test_val}, got {actual}"))
            except Exception as e:
                failed.append((link_idx, fid, str(e)))

    logger.info(
        f"Per-link injection: {passed}/{len(test_link_indices) * len(fields)} passed")
    if failed:
        assert False, "Failed:\n" + \
            "\n".join(f"  L{l} F{f}: {r}" for l, f, r in failed)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_injection_nvml_using_specific_sku('H200.yaml')
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_fabric_info_v3_support(handle, gpuIds):
    """
    Verifies support for nvmlGpuFabricInfo_v3_t and the healthSummary field.

    This test uses NVML injection to ensure that DCGM:
    1. Correctly reads the healthSummary field when the driver supports the v3 struct.
    2. Treats NVML_ERROR_NOT_SUPPORTED as a per-device condition: when one GPU
       returns NOT_SUPPORTED, another GPU must still report v3 healthSummary.
    3. Falls back to v2 (reporting NOT_SUPPORTED for healthSummary) only when NVML
       signals a real driver-side struct version mismatch.

    Uses H200.yaml as the injection SKU.
    """
    assert len(gpuIds) >= 2, "test requires at least two injected GPUs"
    gpuIdA = gpuIds[0]
    gpuIdB = gpuIds[1]
    fieldId = dcgm_fields.DCGM_FI_DEV_FABRIC_HEALTH_SUMMARY
    manualUpdateIntervalUsec = 3_600_000_000
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    def watch_fields(gpuIdsToWatch):
        for gpuId in gpuIdsToWatch:
            dcgm_agent_internal.dcgmWatchFieldValue(
                dcgmHandle.handle, gpuId, fieldId, manualUpdateIntervalUsec, 1.0, 1)

    def update_and_check_field_values(expectedValues):
        dcgmSystem.UpdateAllFields(1)
        for gpuId, _, _ in expectedValues:
            dcgm_agent_internal.dcgmUnwatchFieldValue(
                dcgmHandle.handle, gpuId, fieldId, False)
        for gpuId, expectedValue, description in expectedValues:
            values = dcgm_agent_internal.dcgmGetLatestValuesForFields(
                dcgmHandle.handle, gpuId, [fieldId])
            assert values[0].value.i64 == expectedValue, \
                f"{description}: Expected {expectedValue}, got {values[0].value.i64}"

    # Scenario 1: V3 supported on gpuIdA, read Health Summary
    injectedRetsArray = nvml_injection.c_injectNvmlRet_t * 1
    injectedRets = injectedRetsArray()
    injectedRets[0].nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRets[0].valueCount = 1
    injectedRets[0].values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_GPUFABRICINFOV
    fabricInfo = injectedRets[0].values[0].value.GpuFabricInfoV
    fabricInfo.version = dcgm_nvml.nvmlGpuFabricInfo_v3
    fabricInfo.state = dcgm_nvml.NVML_GPU_FABRIC_STATE_COMPLETED
    fabricInfo.status = dcgm_nvml.NVML_SUCCESS
    fabricInfo.healthSummary = dcgm_nvml.NVML_GPU_FABRIC_HEALTH_SUMMARY_HEALTHY

    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIdA, "GpuFabricInfoV", None, 0, injectedRets[0])
    assert ret == dcgm_structs.DCGM_ST_OK

    watch_fields([gpuIdA])

    update_and_check_field_values([
        (gpuIdA, dcgm_nvml.NVML_GPU_FABRIC_HEALTH_SUMMARY_HEALTHY, "V3")])

    # Scenario 2: NVML_ERROR_NOT_SUPPORTED returned for gpuIdA must not latch
    # the process-wide v3 capability to false. A v3-success query for a
    # different GPU (gpuIdB) must still report healthSummary.
    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_ERROR_NOT_SUPPORTED
    injectedRet.valueCount = 0

    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIdA, "GpuFabricInfoV", None, 0, injectedRet)
    assert ret == dcgm_structs.DCGM_ST_OK

    injectedRet = nvml_injection.c_injectNvmlRet_t()
    injectedRet.nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRet.valueCount = 1
    injectedRet.values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_GPUFABRICINFOV
    fabricInfo = injectedRet.values[0].value.GpuFabricInfoV
    fabricInfo.version = dcgm_nvml.nvmlGpuFabricInfo_v3
    fabricInfo.state = dcgm_nvml.NVML_GPU_FABRIC_STATE_COMPLETED
    fabricInfo.status = dcgm_nvml.NVML_SUCCESS
    fabricInfo.healthSummary = dcgm_nvml.NVML_GPU_FABRIC_HEALTH_SUMMARY_HEALTHY

    ret = dcgm_agent_internal.dcgmInjectNvmlDevice(
        handle, gpuIdB, "GpuFabricInfoV", None, 0, injectedRet)
    assert ret == dcgm_structs.DCGM_ST_OK

    watch_fields([gpuIdA, gpuIdB])

    update_and_check_field_values([
        (gpuIdA, dcgmvalue.DCGM_INT64_NOT_SUPPORTED,
         "gpuIdA per-device NOT_SUPPORTED"),
        (gpuIdB, dcgm_nvml.NVML_GPU_FABRIC_HEALTH_SUMMARY_HEALTHY,
         "gpuIdB V3 after gpuIdA NOT_SUPPORTED"),
    ])

    # Scenario 3: V3 not supported, fallback to V2
    injectedRetsArray = nvml_injection.c_injectNvmlRet_t * 2
    injectedRets = injectedRetsArray()
    injectedRets[0].nvmlRet = dcgm_nvml.NVML_ERROR_ARGUMENT_VERSION_MISMATCH
    injectedRets[0].valueCount = 0
    injectedRets[1].nvmlRet = dcgm_nvml.NVML_SUCCESS
    injectedRets[1].valueCount = 1
    injectedRets[1].values[0].type = nvml_injection_structs.c_injectionArgType_t.INJECTION_GPUFABRICINFOV
    fabricInfo = injectedRets[1].values[0].value.GpuFabricInfoV
    fabricInfo.version = dcgm_nvml.nvmlGpuFabricInfo_v2
    fabricInfo.state = dcgm_nvml.NVML_GPU_FABRIC_STATE_COMPLETED
    fabricInfo.status = dcgm_nvml.NVML_SUCCESS

    ret = dcgm_agent_internal.dcgmInjectNvmlDeviceForFollowingCalls(
        handle, gpuIdA, "GpuFabricInfoV", None, 0, injectedRets, 2)
    assert ret == dcgm_structs.DCGM_ST_OK

    watch_fields([gpuIdA])

    update_and_check_field_values([
        (gpuIdA, dcgmvalue.DCGM_INT64_NOT_SUPPORTED, "V2 Fallback")])

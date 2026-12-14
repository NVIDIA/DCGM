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

import math
import os
import time

import dcgm_agent_internal
import dcgm_fields
import dcgm_nvml
import dcgm_structs
import nvml_injection
import pydcgm
import test_utils
from _test_helpers import skip_test_if_no_dcgm_nvml

_QUEUED_XID_DRAIN_TIMEOUT_SEC = 10.0


def _get_nvml_func_call_counts(handle):
    funcCallCounts = nvml_injection.c_injectNvmlFuncCallCounts_t()
    ret = dcgm_agent_internal.dcgmGetNvmlInjectFuncCallCount(
        handle, funcCallCounts)
    assert ret == dcgm_structs.DCGM_ST_OK

    return {
        funcCallCounts.funcCallInfo[index].funcName.decode("utf-8"):
            funcCallCounts.funcCallInfo[index].funcCallCount
        for index in range(funcCallCounts.numFuncs)
    }


def _write_event_file(content):
    eventFilePath = os.path.join(
        test_utils.NVML_INJECTION_FOLDER, "event.yaml")
    pendingEventFilePath = f"{eventFilePath}.tmp"
    with open(pendingEventFilePath, "w", encoding="utf-8") as eventFile:
        eventFile.write(content)
    os.replace(pendingEventFilePath, eventFilePath)


def _watch_xids(handle, gpuId):
    ret = dcgm_agent_internal.dcgmWatchFieldValue(
        handle,
        gpuId,
        dcgm_fields.DCGM_FI_DEV_XID_ERROR,
        1000000,
        600.0,
        0)
    assert ret == dcgm_structs.DCGM_ST_OK


def _wait_for_xid_and_calls(handle, gpuId, xid, expectedCalls, timeout=30.0):
    matchingXids = []
    funcCallCounts = {}
    # Allow scheduling delays when parallel no-hardware runs saturate the host.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        values = dcgm_agent_internal.dcgmGetMultipleValuesForField(
            handle,
            gpuId,
            dcgm_fields.DCGM_FI_DEV_XID_ERROR,
            100,
            0,
            0,
            dcgm_structs.DCGM_ORDER_ASCENDING)
        matchingXids = [
            value for value in values
            if value.status == dcgm_structs.DCGM_ST_OK
            and value.value.i64 == xid
        ]
        funcCallCounts = _get_nvml_func_call_counts(handle)
        if matchingXids and all(
                funcCallCounts.get(funcName, 0) > 0
                for funcName in expectedCalls):
            break
        time.sleep(0.1)

    assert len(matchingXids) == 1, (
        f"Expected one XID {xid} for GPU {gpuId} within {timeout}s, "
        f"found {len(matchingXids)}; NVML call counts: {funcCallCounts}")
    for funcName in expectedCalls:
        assert funcCallCounts.get(funcName, 0) > 0, (
            f"Cache manager did not call {funcName}")

    return funcCallCounts


def _assert_queued_xids_drained(handle, gpuId, xids, events, expectedCalls, unusedWait):
    _watch_xids(handle, gpuId)
    countBefore = _get_nvml_func_call_counts(
        handle).get("nvmlDeviceGetCount_v2", 0)
    startedAt = time.monotonic()
    _write_event_file("events:\n" + "".join(events))

    # The ten-second polling deadline allows scheduling jitter but rejects the
    # old behavior, which needs at least 31 seconds to reach the last event.
    funcCallCounts = _wait_for_xid_and_calls(
        handle, gpuId, xids[-1], expectedCalls,
        timeout=_QUEUED_XID_DRAIN_TIMEOUT_SEC)
    values = dcgm_agent_internal.dcgmGetMultipleValuesForField(
        handle, gpuId, dcgm_fields.DCGM_FI_DEV_XID_ERROR, 100, 0, 0,
        dcgm_structs.DCGM_ORDER_ASCENDING)
    observedXids = [value.value.i64 for value in values
                    if value.status == dcgm_structs.DCGM_ST_OK]
    assert sorted(observedXids) == xids, (
        f"Expected queued XIDs {xids}, received {observedXids}")
    assert funcCallCounts.get(unusedWait, 0) == 0

    # Device enumeration remains periodic while queued events drain. Allow an
    # in-flight check at the initial snapshot and one check per elapsed second.
    countAfter = funcCallCounts.get("nvmlDeviceGetCount_v2", 0)
    maxChecks = math.ceil(time.monotonic() - startedAt) + 1
    assert countAfter - countBefore <= maxChecks, (
        f"Device enumeration ran {countAfter - countBefore} times during the burst; "
        f"expected at most {maxChecks}")


def _get_gpu_uuid(handle, gpuId):
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    gpuAttributes = dcgmHandle.GetSystem().discovery.GetGpuAttributes(gpuId)
    return gpuAttributes.identifiers.uuid


def _assert_raw_goe_legacy_xid_fallback(handle, gpuIds):
    gpuId = gpuIds[0]
    gpuUuid = _get_gpu_uuid(handle, gpuId)
    xid = 81
    _watch_xids(handle, gpuId)

    _write_event_file(
        f"uuid: {gpuUuid}\n"
        "dataType: 1\n"
        "contexts:\n"
        "  - nvmlGpuOperationalEventContextType: 1\n"
        "    sourceEventContextType: 0\n"
        "    dataFormatVersion: 1\n"
        f"    data: [{xid}, 0, 0, 0]\n")

    funcCallCounts = _wait_for_xid_and_calls(
        handle,
        gpuId,
        xid,
        [
            "nvmlEventSetWait_v3",
            "nvmlEventSetGetContextCount_v1",
            "nvmlEventSetGetContextInfo_v1",
            "nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1",
            "nvmlEventSetGetContextData_v1",
        ])
    assert funcCallCounts.get("nvmlEventSetWait_v2", 0) == 0


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(
    120,
    heEnv={"NVML_INJECTION_LEGACY_XID_ACCESSOR_ERROR": "NOT_SUPPORTED"})
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_falls_back_when_goe_legacy_xid_accessor_not_supported(
        handle, gpuIds):
    """Verify an unsupported decoded accessor uses raw GOE legacy-XID data."""
    _assert_raw_goe_legacy_xid_fallback(handle, gpuIds)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(
    120,
    heEnv={"NVML_INJECTION_LEGACY_XID_ACCESSOR_ERROR": "FUNCTION_NOT_FOUND"})
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_falls_back_when_goe_legacy_xid_accessor_function_not_found(
        handle, gpuIds):
    """Verify a missing decoded accessor uses raw GOE legacy-XID data."""
    _assert_raw_goe_legacy_xid_fallback(handle, gpuIds)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_deduplicates_legacy_and_goe_xid_events(
        handle, gpuIds):
    """Verify the v3 cache-manager path stores one XID for both API copies."""
    gpuId = gpuIds[0]
    gpuUuid = _get_gpu_uuid(handle, gpuId)
    xid = 79
    _watch_xids(handle, gpuId)

    _write_event_file(
        "events:\n"
        f"  - uuid: {gpuUuid}\n"
        "    dataType: 0\n"
        f"    eventType: {dcgm_nvml.nvmlEventTypeXidCriticalError}\n"
        f"    eventData: {xid}\n"
        f"  - uuid: {gpuUuid}\n"
        "    dataType: 1\n"
        "    contexts:\n"
        "      - nvmlGpuOperationalEventContextType: 0\n"
        "        sourceEventContextType: 1\n"
        "        dataFormatVersion: 1\n"
        "        data: [170, 187]\n"
        "      - nvmlGpuOperationalEventContextType: 1\n"
        "        sourceEventContextType: 0\n"
        "        dataFormatVersion: 1\n"
        f"        data: [{xid}, 0, 0, 0]\n")

    funcCallCounts = _wait_for_xid_and_calls(
        handle,
        gpuId,
        xid,
        [
            "nvmlDeviceRegisterEvents",
            "nvmlEventSetRegisterGpuOperationalEvents_v1",
            "nvmlEventSetWait_v3",
            "nvmlEventSetGetContextCount_v1",
            "nvmlEventSetGetContextInfo_v1",
            "nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1",
        ])
    assert funcCallCounts.get("nvmlEventSetWait_v2", 0) == 0
    assert funcCallCounts.get("nvmlEventSetGetContextData_v1", 0) == 0


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(
    120,
    heEnv={"NVML_INJECTION_LEGACY_XID_ACCESSOR_ERROR": "NOT_FOUND"})
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_falls_back_to_raw_goe_legacy_xid_context(
        handle, gpuIds):
    """Verify a decoded-accessor failure uses raw GOE legacy-XID data."""
    _assert_raw_goe_legacy_xid_fallback(handle, gpuIds)


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_v3_xid_timestamps(handle, gpuIds):
    """Preserve valid event times and replace missing or future timestamps."""
    gpuId = gpuIds[0]
    gpuUuid = _get_gpu_uuid(handle, gpuId)
    _watch_xids(handle, gpuId)
    microsecondsPerSecond = int(1e6)
    recentAgeUsec = 60 * microsecondsPerSecond
    futureOffsetUsec = 11 * 24 * 60 * 60 * microsecondsPerSecond
    maxTimestampUsec = 2**64 - 1
    firstXid = 100
    maxSamples = 100
    xid = firstXid

    for index, dataType in enumerate((dcgm_nvml.NVML_EVENT_DATA_TYPE_NVML_EVENT,
                                     dcgm_nvml.NVML_EVENT_DATA_TYPE_GPU_OPERATIONAL_EVENT)):
        recentTimestamp = test_utils.get_usec_since_1970() - recentAgeUsec - \
            index * microsecondsPerSecond
        for timestamp, expectedTimestamp in (
                (0, None),
                (recentTimestamp, recentTimestamp),
                (test_utils.get_usec_since_1970() + futureOffsetUsec, None),
                (maxTimestampUsec, None)):
            xid += 1
            startTime = expectedTimestamp or test_utils.get_usec_since_1970()
            _write_event_file(
                f"uuid: {gpuUuid}\n"
                f"dataType: {dataType}\n"
                f"timestampUsec: {timestamp}\n"
                f"eventType: {dcgm_nvml.nvmlEventTypeXidCriticalError}\n"
                f"eventData: {xid}\n"
                "contexts:\n"
                f"  - nvmlGpuOperationalEventContextType: {dcgm_nvml.NVML_GPU_OPERATIONAL_EVENT_CONTEXT_TYPE_LEGACY_XID}\n"
                "    sourceEventContextType: 0\n"
                "    dataFormatVersion: 1\n"
                f"    data: [{xid}, 0, 0, 0]\n")
            _wait_for_xid_and_calls(handle, gpuId, xid, [
                                    "nvmlEventSetWait_v3"])
            values = dcgm_agent_internal.dcgmGetMultipleValuesForField(
                handle, gpuId, dcgm_fields.DCGM_FI_DEV_XID_ERROR, maxSamples,
                startTime, 0, dcgm_structs.DCGM_ORDER_ASCENDING)
            matchingXids = [value for value in values
                            if value.status == dcgm_structs.DCGM_ST_OK
                            and value.value.i64 == xid]
            assert len(matchingXids) == 1
            if expectedTimestamp is not None:
                assert matchingXids[0].ts == expectedTimestamp
            else:
                assert startTime <= matchingXids[0].ts <= test_utils.get_usec_since_1970(
                )


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(
    120, heEnv={"NVML_INJECTION_DISABLE_GOE_EVENTS": "1"})
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_falls_back_to_v2_events(handle, gpuIds):
    """Verify an unsupported GOE registration uses v2 and records its XID."""
    gpuId = gpuIds[0]
    gpuUuid = _get_gpu_uuid(handle, gpuId)
    xid = 80
    _watch_xids(handle, gpuId)

    _write_event_file(
        f"uuid: {gpuUuid}\n"
        f"eventType: {dcgm_nvml.nvmlEventTypeXidCriticalError}\n"
        f"eventData: {xid}\n")

    funcCallCounts = _wait_for_xid_and_calls(
        handle,
        gpuId,
        xid,
        [
            "nvmlDeviceRegisterEvents",
            "nvmlEventSetRegisterGpuOperationalEvents_v1",
            "nvmlEventSetWait_v2",
        ])
    assert funcCallCounts.get("nvmlEventSetWait_v3", 0) == 0


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(120)
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_drains_queued_xid_events(handle, gpuIds):
    """Verify a burst of legacy and GOE XIDs is drained without per-event waits."""
    gpuId = gpuIds[0]
    gpuUuid = _get_gpu_uuid(handle, gpuId)
    # Fast-run shares the hostengine, so avoid XIDs from the other event
    # tests that may still be in its cross-API deduplication window.
    xids = list(range(200, 232))

    events = []
    for index, xid in enumerate(xids):
        if index % 2 == 0:
            events.append(
                f"  - uuid: {gpuUuid}\n"
                "    dataType: 0\n"
                f"    eventType: {dcgm_nvml.nvmlEventTypeXidCriticalError}\n"
                f"    eventData: {xid}\n")
        else:
            events.append(
                f"  - uuid: {gpuUuid}\n"
                "    dataType: 1\n"
                "    contexts:\n"
                "      - nvmlGpuOperationalEventContextType: 1\n"
                "        sourceEventContextType: 0\n"
                "        dataFormatVersion: 1\n"
                f"        data: [{xid}, 0, 0, 0]\n")
    _assert_queued_xids_drained(
        handle, gpuId, xids, events,
        ["nvmlEventSetWait_v3",
         "nvmlEventSetGetGpuOperationalEventContextLegacyXid_v1"],
        "nvmlEventSetWait_v2")


# NO HARDWARE

@skip_test_if_no_dcgm_nvml()
@test_utils.run_with_nvml_injection_folder()
@test_utils.run_with_injection_nvml_using_specific_sku("H200.yaml")
@test_utils.run_with_standalone_host_engine(
    120, heEnv={"NVML_INJECTION_DISABLE_GOE_EVENTS": "1"})
@test_utils.run_with_nvml_injected_gpus()
def test_cache_manager_drains_queued_v2_xid_events(handle, gpuIds):
    """Verify queued legacy events drain promptly without GOE support."""
    gpuId = gpuIds[0]
    gpuUuid = _get_gpu_uuid(handle, gpuId)
    xids = list(range(300, 332))
    events = [
        f"  - uuid: {gpuUuid}\n"
        f"    eventType: {dcgm_nvml.nvmlEventTypeXidCriticalError}\n"
        f"    eventData: {xid}\n" for xid in xids
    ]
    _assert_queued_xids_drained(
        handle, gpuId, xids, events, ["nvmlEventSetWait_v2"],
        "nvmlEventSetWait_v3")

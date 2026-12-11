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
import dcgm_agent
from . import nvsdm_helpers
import dcgm_structs
import dcgm_structs_internal
import dcgm_fields
import test_utils
import time
import DcgmReader
import logging
logger = logging.getLogger(__name__)


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_list_switches(handle):
    """
    Try to list switches
    """
    flags = 0
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, flags)

    assert len(switchIds) > 0


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
@test_utils.run_only_with_nvml()
def test_nvsdm_live_port_telemetry(handle):
    """
    Read port telemetry from NVSDM
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    flags = 0
    linkIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_LINK, flags)
    linkStates = dcgm_agent.dcgmGetNvLinkLinkStatus(handle)
    assert len(linkIds) > 0

    linkEntities = []
    for link in linkIds:
        entityPair = dcgm_structs.c_dcgmGroupEntityPair_t()
        entityPair.entityGroupId = dcgm_fields.DCGM_FE_LINK
        entityPair.entityId = link
        linkEntities.append(entityPair)

    dcgmGroup = dcgmSystem.GetGroupWithEntities('linkGroup', linkEntities)

    fieldIds = [dcgm_fields.DCGM_FI_DEV_NVSWITCH_LINK_THROUGHPUT_TX,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_LINK_THROUGHPUT_RX,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_UUID,
                ]

    updateFrequencyUsec = 200000  # 200ms
    # Convert to seconds and sleep twice as long; ensures fresh sample
    sleepTime = updateFrequencyUsec / 1000000 * 2

    dr = DcgmReader.DcgmReader(
        fieldIds=fieldIds,
        updateFrequency=updateFrequencyUsec,
        maxKeepAge=30.0,
        entities=linkEntities)
    dr.SetHandle(handle)

    for i in range(5):
        time.sleep(sleepTime)

        linkLatest = dr.GetLatestEntityValuesAsFieldIdDict()[
            dcgm_fields.DCGM_FE_LINK]

        for linkId in linkIds:
            if not helper_is_active_link(linkId, linkStates):
                continue
            if len(linkLatest[linkId]) != len(fieldIds):
                missingFieldIds = []
                extraFieldIds = []
                for fieldId in fieldIds:
                    if fieldId not in linkLatest[linkId]:
                        missingFieldIds.append(fieldId)

                for fieldId in linkLatest[linkId]:
                    if fieldId not in fieldIds:
                        extraFieldIds.append(fieldId)

                errmsg = "i=%d, linkId %d, len %d != %d" % (
                    i, linkId, len(linkLatest[linkId]), len(fieldIds))
                if len(missingFieldIds) > 0:
                    errmsg = errmsg + \
                        " Link is missing entries for fields %s" % str(
                            missingFieldIds)
                if len(extraFieldIds) > 0:
                    errmsg = errmsg + \
                        " Link has extra entries for fields %s" % str(
                            extraFieldIds)

                assert len(linkLatest[linkId]) == len(fieldIds), errmsg

            # Verify the GUID for each NvLink
            receivedGUID = linkLatest[linkId][dcgm_fields.DCGM_FI_DEV_NVSWITCH_UUID]
            assert receivedGUID != "", "Received empty GUID"


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_platform_telemetry(handle):
    """
    Read platform telemetry from NVSDM
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    nvsdmDeviceTypeSwitch = 2
    nvsdmSwitchVendorID = 0xbaca

    flags = 0
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, flags)
    assert len(switchIds) > 0

    switchEntities = []
    for switch in switchIds:
        entityPair = dcgm_structs.c_dcgmGroupEntityPair_t()
        entityPair.entityGroupId = dcgm_fields.DCGM_FE_SWITCH
        entityPair.entityId = switch
        switchEntities.append(entityPair)

    dcgmGroup = dcgmSystem.GetGroupWithEntities('switchGroup', switchEntities)

    fieldIds = [dcgm_fields.DCGM_FI_DEV_NVSWITCH_POWER_VDD_WATTS,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_TEMP_CELSIUS,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_UUID,
                ]

    updateFrequencyUsec = 200000  # 200ms
    # Convert to seconds and sleep twice as long; ensures fresh sample
    sleepTime = updateFrequencyUsec / 1000000 * 2

    dr = DcgmReader.DcgmReader(
        fieldIds=fieldIds,
        updateFrequency=updateFrequencyUsec,
        maxKeepAge=30.0,
        entities=switchEntities)
    dr.SetHandle(handle)

    for i in range(5):
        time.sleep(sleepTime)

        switchLatest = dr.GetLatestEntityValuesAsFieldIdDict()[
            dcgm_fields.DCGM_FE_SWITCH]

        for switchId in switchIds:
            if len(switchLatest[switchId]) != len(fieldIds):
                missingFieldIds = []
                extraFieldIds = []
                for fieldId in fieldIds:
                    if fieldId not in switchLatest[switchId]:
                        missingFieldIds.append(fieldId)

                for fieldId in switchLatest[switchId]:
                    if fieldId not in fieldIds:
                        extraFieldIds.append(fieldId)

                errmsg = "i=%d, switchId %d, len %d != %d" % (
                    i, switchId, len(switchLatest[switchId]), len(fieldIds))
                if len(missingFieldIds) > 0:
                    errmsg = errmsg + \
                        " Switch is missing entries for fields %s" % str(
                            missingFieldIds)
                if len(extraFieldIds) > 0:
                    errmsg = errmsg + \
                        " Switch has extra entries for fields %s" % str(
                            extraFieldIds)

                assert len(switchLatest[switchId]) == len(fieldIds), errmsg

            # Verify the GUID for each NvSwitch.
            receivedGUID = switchLatest[switchId][dcgm_fields.DCGM_FI_DEV_NVSWITCH_UUID]
            assert receivedGUID != "", "Received empty GUID"


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_nvlink_status(handle):
    """
    Verify that dcgmGetNvLinkLinkStatus API executes successfully.
    """
    linkStatus = dcgm_agent.dcgmGetNvLinkLinkStatus(handle)
    assert linkStatus is not None


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_nvswitch_health_check(handle):
    """
    Verify NvSwitch health check API executes successfully.
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)

    dcgmGroup = pydcgm.DcgmGroup(dcgmHandle, groupName="switchGroup")
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, 0)
    assert len(switchIds) > 0, "No NvSwitches found in the system"

    for switchId in switchIds:
        dcgmGroup.AddEntity(dcgm_fields.DCGM_FE_SWITCH, switchId)

    # Add the health watches
    dcgmGroup.health.Set(dcgm_structs.DCGM_HEALTH_WATCH_NVSWITCH_FATAL)

    # Invoke Health check
    group_health = dcgmGroup.health.Check()
    # Verify we got a valid response
    assert group_health is not None, "Health check returned None"
    # Verify overallHealth is a valid enum value
    valid_health_results = {
        dcgm_structs.DCGM_HEALTH_RESULT_PASS,
        dcgm_structs.DCGM_HEALTH_RESULT_WARN,
        dcgm_structs.DCGM_HEALTH_RESULT_FAIL
    }
    assert group_health.overallHealth in valid_health_results, (
        f"Invalid health result: {group_health.overallHealth}")


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_composite_field_telemetry(handle):
    """
    Read composite field telemetry from NVSDM
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()

    flags = 0
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, flags)
    assert len(switchIds) > 0

    switchEntities = []
    for switch in switchIds:
        entityPair = dcgm_structs.c_dcgmGroupEntityPair_t()
        entityPair.entityGroupId = dcgm_fields.DCGM_FE_SWITCH
        entityPair.entityId = switch
        switchEntities.append(entityPair)

    dcgmGroup = dcgmSystem.GetGroupWithEntities('switchGroup', switchEntities)

    fieldIds = [dcgm_fields.DCGM_FI_DEV_NVSWITCH_THROUGHPUT_TX,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_THROUGHPUT_RX,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL,
                ]

    updateFrequencyUsec = 200000  # 200ms
    # Convert to seconds and sleep twice as long; ensures fresh sample
    sleepTime = updateFrequencyUsec / 1000000 * 2

    dr = DcgmReader.DcgmReader(
        fieldIds=fieldIds,
        updateFrequency=updateFrequencyUsec,
        maxKeepAge=30.0,
        entities=switchEntities)
    dr.SetHandle(handle)

    # The first composite sample can take longer than sleepTime on large fabrics
    initialDeadline = time.monotonic() + 10
    for i in range(5):
        while True:
            time.sleep(sleepTime)
            latest = dr.GetLatestEntityValuesAsFieldIdDict().get(
                dcgm_fields.DCGM_FE_SWITCH, {})
            switchLatest = {switchId: latest.get(
                switchId, {}) for switchId in switchIds}
            if i > 0 or time.monotonic() >= initialDeadline or all(
                    len(fields) == len(fieldIds) for fields in switchLatest.values()):
                break

        for switchId in switchIds:
            if len(switchLatest[switchId]) != len(fieldIds):
                missingFieldIds = []
                extraFieldIds = []
                for fieldId in fieldIds:
                    if fieldId not in switchLatest[switchId]:
                        missingFieldIds.append(fieldId)

                for fieldId in switchLatest[switchId]:
                    if fieldId not in fieldIds:
                        extraFieldIds.append(fieldId)

                errmsg = "i=%d, switchId %d, len %d != %d" % (
                    i, switchId, len(switchLatest[switchId]), len(fieldIds))
                if len(missingFieldIds) > 0:
                    errmsg = errmsg + \
                        " Switch is missing entries for fields %s" % str(
                            missingFieldIds)
                if len(extraFieldIds) > 0:
                    errmsg = errmsg + \
                        " Switch has extra entries for fields %s" % str(
                            extraFieldIds)

                assert len(switchLatest[switchId]) == len(fieldIds), errmsg

            for fieldId in fieldIds:
                assert fieldId in switchLatest[switchId], \
                    "Switch %d is missing field %d" % (switchId, fieldId)


def helper_is_active_link(linkId, linkStates):
    # linkId is a packed dcgm_link_t.raw value.
    # Bits 31-24 encode the owning switchId; bits 23-8 encode the port index on that switch.
    switchId = (linkId >> 24) & 0xFF
    portIndex = (linkId >> 8) & 0xFFFF

    # Locate the specific switch that owns this link; a linkId belongs to exactly one switch.
    switchIndex = None
    for i in range(linkStates.numNvSwitches):
        if linkStates.nvSwitches[i].entityId == switchId:
            switchIndex = i
            break
    if switchIndex is None:
        logger.warning("linkId=%d (0x%x) references switchId=%d not present in linkStates, skipping",
                       linkId, linkId, switchId)
        return False

    if portIndex >= dcgm_structs.DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH:
        logger.warning("linkId=%d (0x%x) switchId=%d portIndex=%d out of range [0,%d), skipping",
                       linkId, linkId, switchId, portIndex,
                       dcgm_structs.DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH)
        return False

    return linkStates.nvSwitches[switchIndex].linkState[portIndex] == dcgm_structs_internal.DcgmEntityStatusOk


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_pause_resume(handle):
    nvsdm_helpers.helper_nvsdm_pause_resume(handle)


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_switch_topology_fields(handle):
    """
    Read switch-level topology/info fields from live NVSDM.
    Tests fields 863 (PHYS_ID), 864 (RESET_REQUIRED), 866-869 (PCIe info),
    and 1524 (FIRMWARE_VERSION).
    """
    nvsdm_helpers.helper_nvsdm_switch_topology_fields(handle)


@test_utils.run_with_standalone_host_engine(initializedClient=True)
@test_utils.run_only_with_nvsdm_live()
def test_nvsdm_live_link_topology_fields(handle):
    """
    Read link-level topology/info fields from live NVSDM.
    Tests fields 865 (LINK_ID), 870-877 (link status, type, remote device info).
    """
    nvsdm_helpers.helper_nvsdm_link_topology_fields(handle)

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
import re

import pydcgm
import dcgm_agent
import dcgm_structs
import dcgm_fields
import dcgm_structs
import test_utils
import time
import DcgmReader
import logger
from . import nvsdm_helpers


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_list_switches(handle):
    flags = 0
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, flags)
    assert len(switchIds) > 0


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("five_switches_with_256_ports.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_large_fabric_link_enumeration(handle):
    switch_ids = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, 0)
    expected_link_count = (
        len(switch_ids) * dcgm_structs.DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH)
    assert expected_link_count > dcgm_structs.DCGM_GROUP_MAX_ENTITIES_V2

    link_ids = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_LINK, 0)

    assert len(link_ids) == expected_link_count, (
        f"Expected {expected_link_count} links, got {len(link_ids)}")
    assert len(set(link_ids)) == expected_link_count, (
        "Expected every large-fabric link entity ID to be unique")


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_cx.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_list_ib_cx(handle):
    flags = 0
    ibCxIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_CONNECTX, flags)
    assert len(ibCxIds) > 0


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_cx.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_dcgmi_discovery_lists_cx(handle):
    ibCxIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_CONNECTX, 0)
    assert len(ibCxIds) == 1

    nvsdmDeviceTypeCa = 1
    nvsdmCxDevId = 0
    nvsdmCxVendorId = 0xbaca
    expectedName = "IB-CX-0"
    expectedGuid = f"0x{((nvsdmCxVendorId << 32) | (nvsdmCxDevId << 16) | nvsdmDeviceTypeCa):016x}"

    _, stdoutLines, _ = test_utils.run_dcgmi_command(
        ["discovery", "--list"], validate=True)
    output = "\n".join(stdoutLines)

    assert "1 ConnectX found." in output
    assert "Device Information" in output
    expectedNameRow = (
        rf"\|\s*{ibCxIds[0]}\s*\|\s*Name:\s*{re.escape(expectedName)}\s*\|")
    expectedGuidRow = rf"\|\s*\|\s*GUID:\s*{re.escape(expectedGuid)}\s*\|"
    assert re.search(expectedNameRow, output), (
        f"Cannot find ConnectX entity {ibCxIds[0]} with name {expectedName} "
        f"in dcgmi discovery output:\n{output}")
    assert re.search(expectedGuidRow, output), (
        f"Cannot find ConnectX entity {ibCxIds[0]} with GUID {expectedGuid} "
        f"in dcgmi discovery output:\n{output}")


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_dcgmi_discovery_lists_switch(handle):
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, 0)
    assert len(switchIds) == 1

    nvsdmDeviceTypeSwitch = 2
    nvsdmSwitchVendorId = 0xbaca
    expectedName = f"SW-{switchIds[0]}"
    expectedUuid = f"0x{((nvsdmSwitchVendorId << 32) | (switchIds[0] << 16) | nvsdmDeviceTypeSwitch):016x}"

    _, stdoutLines, _ = test_utils.run_dcgmi_command(
        ["discovery", "--list"], validate=True)
    output = "\n".join(stdoutLines)

    assert "1 NvSwitch found." in output
    assert "Device Information" in output
    expectedNameRow = (
        rf"\|\s*{switchIds[0]}\s*\|\s*Name:\s*{re.escape(expectedName)}\s*\|")
    expectedUuidRow = rf"\|\s*\|\s*UUID:\s*{re.escape(expectedUuid)}\s*\|"
    assert re.search(expectedNameRow, output), (
        f"Cannot find NvSwitch entity {switchIds[0]} with name {expectedName} "
        f"in dcgmi discovery output:\n{output}")
    assert re.search(expectedUuidRow, output), (
        f"Cannot find NvSwitch entity {switchIds[0]} with UUID {expectedUuid} "
        f"in dcgmi discovery output:\n{output}")


# NO HARDWARE

@test_utils.run_with_injection_nvml_using_specific_sku('A100.yaml')
@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
@test_utils.run_only_with_nvml()
def test_nvsdm_port_telemetry(handle):
    """
    Read port telemetry from NVSDM
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    guidPortNumLshift = 32
    guidPortLidLshift = 16
    nvsdmPortLID = 1

    flags = 0
    linkIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_LINK, flags)
    assert len(linkIds) > 0

    linkEntities = []
    for link in linkIds:
        entityPair = dcgm_structs.c_dcgmGroupEntityPair_t()
        entityPair.entityGroupId = dcgm_fields.DCGM_FE_LINK
        entityPair.entityId = link
        linkEntities.append(entityPair)

    _dcgmGroup = dcgmSystem.GetGroupWithEntities('linkGroup', linkEntities)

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
            # linkId is a packed dcgm_link_t.raw value; bits 23-8 encode the port index (port.num).
            receivedGUID = linkLatest[linkId][dcgm_fields.DCGM_FI_DEV_NVSWITCH_UUID]
            nvsdmPortNum = nvsdmPortId = (linkId >> 8) & 0xFFFF
            expectedGUID = str((nvsdmPortNum << guidPortNumLshift) | (
                nvsdmPortLID << guidPortLidLshift) | nvsdmPortId)
            errmsg = "NvLink: Expected GUID=%s, received GUID=%s" % (
                expectedGUID, receivedGUID)
            assert expectedGUID == receivedGUID, errmsg


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_platform_telemetry(handle):
    """
    Read platform telemetry from NVSDM
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmSystem = dcgmHandle.GetSystem()
    guidDeviceVendorIDLshift = 32
    guidDeviceDevIDLshift = 16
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

    _dcgmGroup = dcgmSystem.GetGroupWithEntities('switchGroup', switchEntities)

    fieldIds = [dcgm_fields.DCGM_FI_DEV_NVSWITCH_VOLTAGE_MVOLT,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_POWER_VDD_WATTS,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_TEMP_CELSIUS,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_UUID,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_NAME,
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
            expectedGUID = str((nvsdmSwitchVendorID << guidDeviceVendorIDLshift) | (
                switchId << guidDeviceDevIDLshift) | nvsdmDeviceTypeSwitch)
            errmsg = "NvSwitch: Expected GUID=%s, received GUID=%s" % (
                expectedGUID, receivedGUID)
            assert expectedGUID == receivedGUID, errmsg

            receivedName = switchLatest[switchId][dcgm_fields.DCGM_FI_DEV_NVSWITCH_NAME]
            expectedName = "SW-%d" % switchId
            errmsg = "NvSwitch: Expected name=%s, received name=%s" % (
                expectedName, receivedName)
            assert expectedName == receivedName, errmsg


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_nvlink_status(handle):
    """
    Get nvlink status for each nvswitch using NVSDM stub and assert if it's down
    """
    linkStatus = dcgm_agent.dcgmGetNvLinkLinkStatus(handle)

    for i in range(linkStatus.numNvSwitches):
        for j in range(dcgm_structs.DCGM_NVLINK_MAX_LINKS_PER_NVSWITCH):
            if linkStatus.nvSwitches[i].linkState[j] == dcgm_structs.DcgmNvLinkLinkStateDown:
                errmsg = "LinkStatus for NvSwitch=%d's link=%d is down." % (
                    i, j)
                assert (linkStatus.nvSwitches[i].linkState[j] !=
                        dcgm_structs.DcgmNvLinkLinkStateDown), errmsg


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_nvswitch_health_check(handle):
    """
    Test NvSwitch health check and assert if overall health result doesn't pass.
    """
    dcgmHandle = pydcgm.DcgmHandle(handle=handle)

    dcgmGroup = pydcgm.DcgmGroup(dcgmHandle, groupName="switchGroup")
    switchIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_SWITCH, 0)
    assert len(switchIds) > 0

    for switchId in switchIds:
        dcgmGroup.AddEntity(dcgm_fields.DCGM_FE_SWITCH, switchId)

    # Add the health watches
    dcgmGroup.health.Set(dcgm_structs.DCGM_HEALTH_WATCH_NVSWITCH_FATAL)

    # Invoke Health check
    group_health = dcgmGroup.health.Check()
    assert (group_health.overallHealth == dcgm_structs.DCGM_HEALTH_RESULT_PASS)


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_composite_field_telemetry(handle):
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

    _dcgmGroup = dcgmSystem.GetGroupWithEntities('switchGroup', switchEntities)

    fieldIds = [dcgm_fields.DCGM_FI_DEV_NVSWITCH_THROUGHPUT_TX,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_THROUGHPUT_RX,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL,
                # This isn't composite nvsdm field. Adding here to test mixed
                # fields.
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_VOLTAGE_MVOLT,
                dcgm_fields.DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS,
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

            for fieldId in fieldIds:
                assert fieldId in switchLatest[switchId], \
                    "Switch %d is missing field %d" % (switchId, fieldId)


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch_and_one_cx.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_mock_pause_resume(handle):
    nvsdm_helpers.helper_nvsdm_pause_resume(handle)


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_cx_with_errors.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_connectx_error_injection(handle):
    """Test ConnectX error injection with PCIe AER compliant masking and severity classification."""

    cxIds = dcgm_agent.dcgmGetEntityGroupEntities(
        handle, dcgm_fields.DCGM_FE_CONNECTX, 0)
    cxEntities = [dcgm_structs.c_dcgmGroupEntityPair_t(
        dcgm_fields.DCGM_FE_CONNECTX, cxId) for cxId in cxIds]

    fieldIds = [
        dcgm_fields.DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS,
        dcgm_fields.DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK,
        dcgm_fields.DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY,
    ]
    dr = DcgmReader.DcgmReader(
        fieldIds=fieldIds,
        updateFrequency=200000,
        maxKeepAge=30.0,
        entities=cxEntities)
    dr.SetHandle(handle)

    cxLatest = dr.GetLatestEntityValuesAsFieldIdDict()[
        dcgm_fields.DCGM_FE_CONNECTX]
    for cxId in cxIds:
        assert cxLatest[cxId][dcgm_fields.DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_STATUS] == 104856
        assert cxLatest[cxId][dcgm_fields.DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_MASK] == 1572864
        assert cxLatest[cxId][dcgm_fields.DCGM_FI_DEV_CONNECTX_UNCORRECTABLE_ERROR_SEVERITY] == 4599824

    dcgmHandle = pydcgm.DcgmHandle(handle=handle)
    dcgmGroup = pydcgm.DcgmGroup(dcgmHandle, groupName="cxGroup")
    for cxId in cxIds:
        dcgmGroup.AddEntity(dcgm_fields.DCGM_FE_CONNECTX, cxId)

    dcgmGroup.health.Set(dcgm_structs.DCGM_HEALTH_WATCH_CONNECTX)
    group_health = dcgmGroup.health.Check()

    assert group_health.incidentCount == 2, (
        f"Expected 2 incidents, got {group_health.incidentCount}")
    assert group_health.overallHealth == dcgm_structs.DCGM_HEALTH_RESULT_FAIL

    expectedIncidents = {
        'fatal': ('0x1010', dcgm_structs.DCGM_HEALTH_RESULT_FAIL),
        'non-fatal': ('0x18988', dcgm_structs.DCGM_HEALTH_RESULT_WARN),
    }

    incidentsSeen = {}
    for i in range(group_health.incidentCount):
        incident = group_health.incidents[i]
        errorMsg = str(incident.error.msg)

        assert incident.entityInfo.entityGroupId == dcgm_fields.DCGM_FE_CONNECTX
        assert incident.system == dcgm_structs.DCGM_HEALTH_WATCH_CONNECTX

        for keyword, (value, expectedSeverity) in expectedIncidents.items():
            if keyword in errorMsg.lower() and value in errorMsg:
                incidentsSeen[keyword] = incident.health
                assert incident.health == expectedSeverity, (
                    f"{keyword}: expected severity {expectedSeverity}, "
                    f"got {incident.health}")
                break

    assert len(incidentsSeen) == 2, (
        f"Expected 2 incident types, saw: "
        f"{list(incidentsSeen.keys())}")


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_switch_topology_fields(handle):
    """
    Read switch-level topology/info fields from NVSDM mock.
    Tests fields 863 (PHYS_ID), 864 (RESET_REQUIRED), PCIe (866-869)
    and 1524 (FIRMWARE_VERSION).
    """
    nvsdm_helpers.helper_nvsdm_switch_topology_fields(handle)


# NO HARDWARE

@test_utils.run_with_nvsdm_mock_config("one_switch_and_one_cx.yaml")
@test_utils.run_with_standalone_host_engine()
def test_nvsdm_link_topology_fields(handle):
    """
    Read link-level topology/info fields from NVSDM mock.
    Tests fields 865 (LINK_ID) and 870-877 (link status, type, remote device info).
    """
    nvsdm_helpers.helper_nvsdm_link_topology_fields(handle)

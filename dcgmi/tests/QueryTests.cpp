/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <CerrCapture.hpp>
#include <CoutCapture.hpp>

#include <DcgmStringHelpers.h>
#include <DcgmVariantHelper.hpp>
#include <DcgmiOutput.h>
#include <MockDcgmOps.h>
#include <Query.h>
#include <dcgm_agent.h>
#include <dcgm_fields.h>
#include <dcgmi_common.h>

#include <fmt/format.h>

#include <cstring>
#include <memory>
#include <string.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct CpuRangeCase
{
    uint64_t bitmask[DCGM_MAX_NUM_CPU_CORES / sizeof(uint64_t) / CHAR_BIT];
    uint32_t bitmaskNumBits;
    std::vector<std::pair<uint32_t, uint32_t>> rangeSet;
};

TEST_CASE("HelperGetCpuRangesFromBitmask")
{
    CpuRangeCase testRanges[]
        = { /* Nominal cases here are defined as having a valid range and a configuration
             * of CPUs, of which there are nearly infinite so we will take ranges that
             * check the counts, range widths, firsts/lasts, and gaps.
             */
            { { 0xFFFFFFFFFFFFFFFFull, 0x00000000000000FFull }, DCGM_MAX_NUM_CPU_CORES, { { 0, 71 } } },
            { { 0x0F0E0C08ull }, DCGM_MAX_NUM_CPU_CORES, { { 3, 3 }, { 10, 11 }, { 17, 19 }, { 24, 27 } } },
            /* Edge cases here are defined as having a valid bitmask, but an unusual
             * characteristic. E.g.: having no CPUs specified, extremas of the mask,
             * and being completely full.
             */
            { { 0ull }, DCGM_MAX_NUM_CPU_CORES, {} },
            { { 1ull, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x8000000000000000ull },
              DCGM_MAX_NUM_CPU_CORES,
              { { 0, 0 }, { 1023, 1023 } } },
            { { (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull),
                (-1ull) },
              DCGM_MAX_NUM_CPU_CORES,
              { { 0, 1023 } } },
            { // special edge case where the mask size is zero, should just return no ranges
              { 0ull },
              0,
              {} }
          };

    for (unsigned long i = 0; i < (sizeof(testRanges) / sizeof(CpuRangeCase)); i++)
    {
        CpuRangeCase tc = testRanges[i];
        auto ranges     = HelperGetCpuRangesFromBitmask(tc.bitmask, tc.bitmaskNumBits);
        REQUIRE(ranges == tc.rangeSet);
    }
}

TEST_CASE("HelperBuildCpuListFromRanges")
{
    GIVEN("CPU core ranges")
    {
        SECTION("No ranges")
        {
            CHECK(HelperBuildCpuListFromRanges({}).empty());
        }

        SECTION("Single range")
        {
            CHECK(HelperBuildCpuListFromRanges({ { 4, 9 } }) == "Cores: 4-9");
        }

        SECTION("Multiple ranges")
        {
            CHECK(HelperBuildCpuListFromRanges({ { 0, 0 }, { 2, 5 }, { 9, 11 } }) == "Cores: 0-0,2-5,9-11");
        }
    }
}

TEST_CASE("HelperPopulateGpuDeviceOutput")
{
    dcgmDeviceAttributes_t attrs {};
    attrs.version = dcgmDeviceAttributes_version;
    std::strncpy(attrs.identifiers.deviceName, "TestGPU", sizeof(attrs.identifiers.deviceName) - 1);
    std::strncpy(attrs.identifiers.pciBusId, "0000:01:00.0", sizeof(attrs.identifiers.pciBusId) - 1);
    std::strncpy(attrs.identifiers.uuid, "GPU-12345678", sizeof(attrs.identifiers.uuid) - 1);

    auto getOutput = [&](DcgmEntityStatus_t status, bool showAll) {
        DcgmiOutputTree tree(20, 60);
        HelperPopulateGpuDeviceOutput(tree, 0, status, attrs, showAll);
        return tree.str();
    };

    SECTION("Device info always present")
    {
        auto output = getOutput(DcgmEntityStatusOk, false);
        CHECK(output.find("TestGPU") != std::string::npos);
        CHECK(output.find("0000:01:00.0") != std::string::npos);
        CHECK(output.find("GPU-12345678") != std::string::npos);
    }

    SECTION("Status shown only when showAll=true and status != OK")
    {
        CHECK(getOutput(DcgmEntityStatusOk, false).find("Status:") == std::string::npos);
        CHECK(getOutput(DcgmEntityStatusOk, true).find("Status:") == std::string::npos);
        CHECK(getOutput(DcgmEntityStatusDetached, false).find("Status:") == std::string::npos);
        CHECK(getOutput(DcgmEntityStatusDetached, true).find("Status: DETACHED") != std::string::npos);
    }

    SECTION("Cached suffix shown for non-OK, non-Fake status")
    {
        CHECK(getOutput(DcgmEntityStatusOk, false).find("(last known)") == std::string::npos);
        CHECK(getOutput(DcgmEntityStatusFake, true).find("(last known)") == std::string::npos);
        CHECK(getOutput(DcgmEntityStatusDetached, true).find("(last known)") != std::string::npos);
    }
}

TEST_CASE("Query::DisplayDeviceInfo rejects invalid attribute flags before querying DCGM")
{
    GIVEN("a Query object and an invalid attribute selector")
    {
        DcgmNs::MockDcgmOps mockDcgmOps;
        Query query(mockDcgmOps);

        SECTION("Duplicate attribute")
        {
            WHEN("device info is requested")
            {
                CHECK(query.DisplayDeviceInfo(0, 0, "aa") == DCGM_ST_BADPARAM);
            }
        }

        SECTION("Unknown attribute")
        {
            WHEN("device info is requested")
            {
                CHECK(query.DisplayDeviceInfo(0, 0, "az") == DCGM_ST_BADPARAM);
            }
        }

        SECTION("Too many attributes")
        {
            WHEN("device info is requested")
            {
                CHECK(query.DisplayDeviceInfo(0, 0, "aptcwa") == DCGM_ST_BADPARAM);
            }
        }
    }
}

TEST_CASE("Query::DisplayDeviceInfo")
{
    GIVEN("a Query object and mocked GPU attributes")
    {
        DcgmNs::MockDcgmOps mockDcgmOps;
        mockDcgmOps.m_deviceAttributesState.overrideAttributes = DcgmNs::MockDcgmOps::MakeDefaultDeviceAttributes();
        Query query(mockDcgmOps);
        auto handle = static_cast<dcgmHandle_t>(0x90);

        SECTION("Identifier attributes are displayed")
        {
            CoutCapture capture;

            CHECK(query.DisplayDeviceInfo(handle, 0, "a") == DCGM_ST_OK);
            CHECK(capture.str().find("GPU ID: 0") != std::string::npos);
            CHECK(capture.str().find("Mock GPU") != std::string::npos);
            CHECK(capture.str().find("GPU-mock-uuid") != std::string::npos);
        }

        SECTION("Power, thermal, and workload attributes are displayed")
        {
            CoutCapture capture;

            CHECK(query.DisplayDeviceInfo(handle, 0, "ptw") == DCGM_ST_OK);
            CHECK(mockDcgmOps.m_queryState.workloadCallCount == 1);
            CHECK(capture.str().find("Power") != std::string::npos);
            CHECK(capture.str().find("Temperature") != std::string::npos);
        }

        SECTION("Workload power profile failures do not fail the outer device info request")
        {
            mockDcgmOps.m_queryState.workloadReturn = DCGM_ST_BADPARAM;
            CoutCapture capture;

            CHECK(query.DisplayDeviceInfo(handle, 0, "w") == DCGM_ST_OK);
            CHECK(mockDcgmOps.m_queryState.workloadCallCount == 1);
            CHECK(capture.str().find("Unable to get GPU info") != std::string::npos);
        }
    }
}

TEST_CASE("Query::DisplayDiscoveredDevices")
{
    GIVEN("a Query object and mocked entity lists")
    {
        DcgmNs::MockDcgmOps mockDcgmOps;
        Query query(mockDcgmOps);
        auto handle = static_cast<dcgmHandle_t>(0x93);

        SECTION("Empty entity lists are displayed successfully")
        {
            mockDcgmOps.m_entityListState.returnCode  = DCGM_ST_OK;
            mockDcgmOps.m_entityListState.gpuEntities = std::vector<dcgm_field_eid_t> {};
            CoutCapture capture;

            CHECK(query.DisplayDiscoveredDevices(handle, false) == DCGM_ST_OK);
            CHECK(capture.str().find("0 NvSwitches found.") != std::string::npos);
            CHECK(capture.str().find("0 ConnectX found.") != std::string::npos);
            CHECK(capture.str().find("0 CPUs found.") != std::string::npos);
        }

        SECTION("GPU list errors are returned")
        {
            mockDcgmOps.m_entityListState.returnCode  = DCGM_ST_BADPARAM;
            mockDcgmOps.m_entityListState.gpuEntities = std::vector<dcgm_field_eid_t> {};
            CoutCapture capture;

            CHECK(query.DisplayDiscoveredDevices(handle, false) == DCGM_ST_BADPARAM);
            CHECK(capture.str().find("Cannot get GPU list") != std::string::npos);
        }

        SECTION("ConnectX names and GUIDs are sanitized and displayed")
        {
            constexpr dcgm_field_eid_t c_connectXId  = 3;
            constexpr char c_connectXName[]          = "ConnectX\nDevice\x7f";
            constexpr char c_connectXGuid[]          = "0x80000001\t00010001";
            constexpr char c_sanitizedConnectXName[] = "ConnectX?Device?";
            constexpr char c_sanitizedConnectXGuid[] = "0x80000001?00010001";
            DcgmNs::MockDcgmEntity connectX({ DCGM_FE_CONNECTX, c_connectXId });
            dcgmFieldValue_v2 nameValue {};
            nameValue.version       = dcgmFieldValue_version2;
            nameValue.entityGroupId = DCGM_FE_CONNECTX;
            nameValue.entityId      = c_connectXId;
            nameValue.fieldId       = DCGM_FI_DEV_CONNECTX_NAME;
            nameValue.fieldType     = DCGM_FT_STRING;
            nameValue.status        = DCGM_ST_OK;
            SafeCopyTo(nameValue.value.str, c_connectXName);
            connectX.InjectFieldValue(DCGM_FI_DEV_CONNECTX_NAME, nameValue);
            dcgmFieldValue_v2 guidValue {};
            guidValue.version       = dcgmFieldValue_version2;
            guidValue.entityGroupId = DCGM_FE_CONNECTX;
            guidValue.entityId      = c_connectXId;
            guidValue.fieldId       = DCGM_FI_DEV_CONNECTX_GUID;
            guidValue.fieldType     = DCGM_FT_STRING;
            guidValue.status        = DCGM_ST_OK;
            SafeCopyTo(guidValue.value.str, c_connectXGuid);
            connectX.InjectFieldValue(DCGM_FI_DEV_CONNECTX_GUID, guidValue);
            mockDcgmOps.AddMockedEntity(connectX);
            CoutCapture capture;

            CHECK(query.DisplayDiscoveredDevices(mockDcgmOps.m_handleId, false) == DCGM_ST_OK);
            CHECK(capture.str().find("1 ConnectX found.") != std::string::npos);
            CHECK(capture.str().find("Device Information") != std::string::npos);
            CHECK(capture.str().find(fmt::format("Name: {}", c_sanitizedConnectXName)) != std::string::npos);
            CHECK(capture.str().find(fmt::format("GUID: {}", c_sanitizedConnectXGuid)) != std::string::npos);
            CHECK(mockDcgmOps.m_entitiesGetLatestValuesState.callCount == 1);
            CHECK(mockDcgmOps.m_entitiesGetLatestValuesState.lastFlags == 0);
            CHECK(mockDcgmOps.m_entitiesGetLatestValuesState.lastFields
                  == std::vector<unsigned short> { DCGM_FI_DEV_CONNECTX_NAME, DCGM_FI_DEV_CONNECTX_GUID });
            CHECK(mockDcgmOps.m_groupManagementState.createCallCount == 1);
            CHECK(mockDcgmOps.m_groupManagementState.addCallCount == 1);
            CHECK(mockDcgmOps.m_groupManagementState.destroyCallCount == 1);
            CHECK(mockDcgmOps.m_fieldGroupState.createCallCount == 1);
            CHECK(mockDcgmOps.m_fieldGroupState.watchCallCount == 1);
            CHECK(mockDcgmOps.m_fieldGroupState.unwatchCallCount == 1);
            CHECK(mockDcgmOps.m_fieldGroupState.destroyCallCount == 1);
            CHECK(mockDcgmOps.m_updateAllFieldsState.callCount == 0);
        }

        SECTION("ConnectX values are retried until every entity has every field")
        {
            constexpr dcgm_field_eid_t c_connectXId       = 5;
            constexpr dcgm_field_eid_t c_secondConnectXId = 6;
            constexpr char c_connectXName[]               = "Delayed ConnectX Device";
            constexpr char c_connectXGuid[]               = "0x8000000100010002";
            constexpr char c_secondConnectXName[]         = "Second ConnectX Device";
            constexpr char c_secondConnectXGuid[]         = "0x8000000100010003";
            mockDcgmOps.AddMockedEntity(DcgmNs::MockDcgmEntity({ DCGM_FE_CONNECTX, c_connectXId }));
            mockDcgmOps.AddMockedEntity(DcgmNs::MockDcgmEntity({ DCGM_FE_CONNECTX, c_secondConnectXId }));

            dcgmFieldValue_v2 nameValue {};
            nameValue.version       = dcgmFieldValue_version2;
            nameValue.entityGroupId = DCGM_FE_CONNECTX;
            nameValue.entityId      = c_connectXId;
            nameValue.fieldId       = DCGM_FI_DEV_CONNECTX_NAME;
            nameValue.fieldType     = DCGM_FT_STRING;
            nameValue.status        = DCGM_ST_OK;
            SafeCopyTo(nameValue.value.str, c_connectXName);

            dcgmFieldValue_v2 guidValue {};
            guidValue.version       = dcgmFieldValue_version2;
            guidValue.entityGroupId = DCGM_FE_CONNECTX;
            guidValue.entityId      = c_connectXId;
            guidValue.fieldId       = DCGM_FI_DEV_CONNECTX_GUID;
            guidValue.fieldType     = DCGM_FT_STRING;
            guidValue.status        = DCGM_ST_OK;
            SafeCopyTo(guidValue.value.str, c_connectXGuid);

            auto secondNameValue     = nameValue;
            secondNameValue.entityId = c_secondConnectXId;
            SafeCopyTo(secondNameValue.value.str, c_secondConnectXName);

            auto secondGuidValue     = guidValue;
            secondGuidValue.entityId = c_secondConnectXId;
            SafeCopyTo(secondGuidValue.value.str, c_secondConnectXGuid);

            mockDcgmOps.m_entitiesGetLatestValuesState.handler = [&](dcgmHandle_t,
                                                                     dcgmGroupEntityPair_t *,
                                                                     unsigned int,
                                                                     unsigned short *,
                                                                     unsigned int,
                                                                     unsigned int,
                                                                     dcgmFieldValue_v2 *values) {
                values[0] = nameValue;
                values[1] = guidValue;
                values[2] = secondNameValue;
                if (mockDcgmOps.m_entitiesGetLatestValuesState.callCount > 3)
                {
                    values[3] = secondGuidValue;
                }
                return DCGM_ST_OK;
            };
            CoutCapture capture;

            CHECK(query.DisplayDiscoveredDevices(mockDcgmOps.m_handleId, false) == DCGM_ST_OK);
            CHECK(capture.str().find(fmt::format("Name: {}", c_connectXName)) != std::string::npos);
            CHECK(capture.str().find(fmt::format("GUID: {}", c_connectXGuid)) != std::string::npos);
            CHECK(capture.str().find(fmt::format("Name: {}", c_secondConnectXName)) != std::string::npos);
            CHECK(capture.str().find(fmt::format("GUID: {}", c_secondConnectXGuid)) != std::string::npos);
            CHECK(mockDcgmOps.m_entitiesGetLatestValuesState.callCount == 4);
            CHECK(mockDcgmOps.m_updateAllFieldsState.callCount == 0);
        }

        SECTION("Unavailable ConnectX names and GUIDs are displayed as N/A")
        {
            constexpr dcgm_field_eid_t c_connectXId = 4;
            DcgmNs::MockDcgmEntity connectX({ DCGM_FE_CONNECTX, c_connectXId });
            dcgmFieldValue_v2 unsupportedName {};
            unsupportedName.version       = dcgmFieldValue_version2;
            unsupportedName.entityGroupId = DCGM_FE_CONNECTX;
            unsupportedName.entityId      = c_connectXId;
            unsupportedName.fieldId       = DCGM_FI_DEV_CONNECTX_NAME;
            unsupportedName.fieldType     = DCGM_FT_STRING;
            unsupportedName.status        = DCGM_ST_NOT_SUPPORTED;
            connectX.InjectFieldValue(DCGM_FI_DEV_CONNECTX_NAME, unsupportedName);

            auto unsupportedGuid    = unsupportedName;
            unsupportedGuid.fieldId = DCGM_FI_DEV_CONNECTX_GUID;
            connectX.InjectFieldValue(DCGM_FI_DEV_CONNECTX_GUID, unsupportedGuid);
            mockDcgmOps.AddMockedEntity(connectX);
            CoutCapture capture;

            CHECK(query.DisplayDiscoveredDevices(mockDcgmOps.m_handleId, false) == DCGM_ST_OK);
            CHECK(capture.str().find("1 ConnectX found.") != std::string::npos);
            CHECK(capture.str().find("Name: N/A") != std::string::npos);
            CHECK(capture.str().find("GUID: N/A") != std::string::npos);
            CHECK(mockDcgmOps.m_entitiesGetLatestValuesState.callCount == 1);
        }

        SECTION("Only unavailable ConnectX fields are displayed as N/A")
        {
            constexpr dcgm_field_eid_t c_connectXId = 7;
            constexpr char c_connectXName[]         = "Partially Available ConnectX Device";
            constexpr char c_connectXGuid[]         = "0x8000000100010004";
            auto const isNameUnavailable            = GENERATE(false, true);
            DcgmNs::MockDcgmEntity connectX({ DCGM_FE_CONNECTX, c_connectXId });

            dcgmFieldValue_v2 nameValue {};
            nameValue.version       = dcgmFieldValue_version2;
            nameValue.entityGroupId = DCGM_FE_CONNECTX;
            nameValue.entityId      = c_connectXId;
            nameValue.fieldId       = DCGM_FI_DEV_CONNECTX_NAME;
            nameValue.fieldType     = DCGM_FT_STRING;
            nameValue.status        = isNameUnavailable ? DCGM_ST_NOT_SUPPORTED : DCGM_ST_OK;
            SafeCopyTo(nameValue.value.str, c_connectXName);
            connectX.InjectFieldValue(DCGM_FI_DEV_CONNECTX_NAME, nameValue);

            auto guidValue    = nameValue;
            guidValue.fieldId = DCGM_FI_DEV_CONNECTX_GUID;
            guidValue.status  = isNameUnavailable ? DCGM_ST_OK : DCGM_ST_NOT_SUPPORTED;
            SafeCopyTo(guidValue.value.str, c_connectXGuid);
            connectX.InjectFieldValue(DCGM_FI_DEV_CONNECTX_GUID, guidValue);
            mockDcgmOps.AddMockedEntity(connectX);
            CoutCapture capture;

            CHECK(query.DisplayDiscoveredDevices(mockDcgmOps.m_handleId, false) == DCGM_ST_OK);
            CHECK(capture.str().find(fmt::format("Name: {}", isNameUnavailable ? "N/A" : c_connectXName))
                  != std::string::npos);
            CHECK(capture.str().find(fmt::format("GUID: {}", isNameUnavailable ? c_connectXGuid : "N/A"))
                  != std::string::npos);
            CHECK(mockDcgmOps.m_entitiesGetLatestValuesState.callCount == 1);
        }
    }
}

struct QueryTestFixture
{
    struct DiscoveryOutput
    {
        dcgmReturn_t result;
        std::string output;
    };

    void AddCpuWithoutModel()
    {
        mockDcgmOps.AddMockedEntity(DcgmNs::MockDcgmEntity(c_cpuEntity));
    }

    void AddCpuWithModel(char const *model)
    {
        DcgmNs::MockDcgmEntity cpu(c_cpuEntity);
        dcgmFieldValue_v2 modelValue {};
        modelValue.version       = dcgmFieldValue_version2;
        modelValue.entityGroupId = c_cpuEntity.entityGroupId;
        modelValue.entityId      = c_cpuEntity.entityId;
        modelValue.fieldId       = DCGM_FI_DEV_CPU_MODEL;
        modelValue.fieldType     = DCGM_FT_STRING;
        modelValue.status        = DCGM_ST_OK;
        SafeCopyTo(modelValue.value.str, model);
        cpu.InjectFieldValue(DCGM_FI_DEV_CPU_MODEL, modelValue);
        mockDcgmOps.AddMockedEntity(cpu);
    }

    static dcgmFieldValue_v2 MakeStringFieldValue(dcgm_field_entity_group_t entityGroupId,
                                                  dcgm_field_eid_t entityId,
                                                  unsigned short fieldId,
                                                  dcgmReturn_t status,
                                                  char const *value)
    {
        dcgmFieldValue_v2 fieldValue {};
        fieldValue.version       = dcgmFieldValue_version2;
        fieldValue.entityGroupId = entityGroupId;
        fieldValue.entityId      = entityId;
        fieldValue.fieldId       = fieldId;
        fieldValue.fieldType     = DCGM_FT_STRING;
        fieldValue.status        = status;
        SafeCopyTo(fieldValue.value.str, value);
        return fieldValue;
    }

    void AddNvSwitch(dcgm_field_eid_t switchId,
                     char const *name,
                     char const *uuid,
                     dcgmReturn_t nameStatus = DCGM_ST_OK,
                     dcgmReturn_t uuidStatus = DCGM_ST_OK)
    {
        DcgmNs::MockDcgmEntity nvSwitch({ DCGM_FE_SWITCH, switchId });
        nvSwitch.InjectFieldValue(
            DCGM_FI_DEV_NVSWITCH_NAME,
            MakeStringFieldValue(DCGM_FE_SWITCH, switchId, DCGM_FI_DEV_NVSWITCH_NAME, nameStatus, name));
        nvSwitch.InjectFieldValue(
            DCGM_FI_DEV_NVSWITCH_UUID,
            MakeStringFieldValue(DCGM_FE_SWITCH, switchId, DCGM_FI_DEV_NVSWITCH_UUID, uuidStatus, uuid));
        mockDcgmOps.AddMockedEntity(nvSwitch);
    }

    void AddNvSwitchWithoutValues(dcgm_field_eid_t switchId)
    {
        mockDcgmOps.AddMockedEntity(DcgmNs::MockDcgmEntity({ DCGM_FE_SWITCH, switchId }));
    }

    void AddConnectX(dcgm_field_eid_t connectXId, char const *name, char const *guid)
    {
        DcgmNs::MockDcgmEntity connectX({ DCGM_FE_CONNECTX, connectXId });
        connectX.InjectFieldValue(
            DCGM_FI_DEV_CONNECTX_NAME,
            MakeStringFieldValue(DCGM_FE_CONNECTX, connectXId, DCGM_FI_DEV_CONNECTX_NAME, DCGM_ST_OK, name));
        connectX.InjectFieldValue(
            DCGM_FI_DEV_CONNECTX_GUID,
            MakeStringFieldValue(DCGM_FE_CONNECTX, connectXId, DCGM_FI_DEV_CONNECTX_GUID, DCGM_ST_OK, guid));
        mockDcgmOps.AddMockedEntity(connectX);
    }

    void SetLatestValuesResponse(std::vector<dcgmFieldValue_v2> values)
    {
        mockDcgmOps.m_entitiesGetLatestValuesState.values = std::move(values);
    }

    static std::string_view GetOutputBetween(std::string_view output, std::string_view begin, std::string_view end)
    {
        auto const beginPos = output.find(begin);
        if (beginPos == std::string_view::npos)
        {
            return {};
        }
        auto const endPos = output.find(end, beginPos);
        return output.substr(beginPos, endPos == std::string_view::npos ? std::string_view::npos : endPos - beginPos);
    }

    static std::string_view GetNvSwitchSection(std::string_view output)
    {
        return GetOutputBetween(output, "NvSwitch", "ConnectX found.");
    }

    static std::string_view GetConnectXSection(std::string_view output)
    {
        return GetOutputBetween(output, "ConnectX found.", "CPU");
    }

    static std::string_view GetEntityRows(std::string_view section, dcgm_field_eid_t entityId)
    {
        return GetOutputBetween(section, fmt::format("| {} ", entityId), "+-");
    }

    DiscoveryOutput RunDiscovery()
    {
        CoutCapture capture;
        dcgmReturn_t const result = query.DisplayDiscoveredDevices(mockDcgmOps.m_handleId, false);
        return { result, capture.str() };
    }

    static constexpr dcgmGroupEntityPair_t c_cpuEntity { .entityGroupId = DCGM_FE_CPU, .entityId = 0 };
    DcgmNs::MockDcgmOps mockDcgmOps;
    Query query { mockDcgmOps };
};

SCENARIO_METHOD(QueryTestFixture, "Query: displays the CPU model during discovery")
{
    constexpr char c_testCpuModel[]       = "Test CPU Model";
    constexpr char c_unknownModelOutput[] = "Name: Unknown";

    GIVEN("a CPU with a model value")
    {
        AddCpuWithModel(c_testCpuModel);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the model is displayed")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find(std::string("Name: ") + c_testCpuModel) != std::string::npos);
            }
        }
    }

    GIVEN("a CPU whose model field has no cached data")
    {
        AddCpuWithoutModel();

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the model is reported as unknown")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find(c_unknownModelOutput) != std::string::npos);
            }
        }
    }

    GIVEN("a CPU whose model field is queried")
    {
        AddCpuWithModel(c_testCpuModel);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the temporary CPU model watch is removed before returning")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(mockDcgmOps.m_fieldGroupState.watchCallCount == 1);
                CHECK(mockDcgmOps.m_fieldGroupState.unwatchCallCount == 1);
                CHECK(mockDcgmOps.m_fieldGroupState.lastUnwatchedGroupId
                      == mockDcgmOps.m_fieldGroupState.lastWatchedGroupId);
                CHECK(mockDcgmOps.m_fieldGroupState.lastUnwatchedFieldGroupId
                      == mockDcgmOps.m_fieldGroupState.lastWatchedFieldGroupId);
            }
        }
    }

    GIVEN("a CPU whose model field contains the DCGM blank string")
    {
        AddCpuWithModel(DCGM_STR_BLANK);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the model is reported as unknown")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find(c_unknownModelOutput) != std::string::npos);
            }
        }
    }
}

SCENARIO_METHOD(QueryTestFixture, "Query: displays NvSwitch identity during discovery")
{
    GIVEN("an NvSwitch with a name and a UUID")
    {
        constexpr dcgm_field_eid_t c_switchId = 2;
        constexpr char c_switchName[]         = "NVSwitch\tNode";
        auto const [uuid, expectedUuid]       = GENERATE(Catch::Generators::table<char const *, char const *>({
            { "1234605616436508552", "0x1122334455667788" },
            { "255", "0x00000000000000ff" },
            { "0", "0x0000000000000000" },
            { "1", "0x0000000000000001" },
            { "18446744073709551614", "0xfffffffffffffffe" },
            { "18446744073709551615", "0xffffffffffffffff" },
            { "18446744073709551616", "18446744073709551616" },
            { "0x8000000100010001", "0x8000000100010001" },
            { "SW-UUID-1", "SW-UUID-1" },
            { "-1", "-1" },
            { "000255", "0x00000000000000ff" },
            { "255abc", "255abc" },
            { "+255", "+255" },
        }));
        CAPTURE(uuid, expectedUuid);
        AddNvSwitch(c_switchId, c_switchName, uuid);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the sanitized name and the formatted UUID are displayed")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find("1 NvSwitch found.") != std::string::npos);
                CHECK(discovery.output.find("Device Information") != std::string::npos);
                CHECK(discovery.output.find("Name: NVSwitch?Node") != std::string::npos);
                CHECK(discovery.output.find(c_switchName) == std::string::npos);
                CHECK(discovery.output.find(fmt::format("UUID: {} ", expectedUuid)) != std::string::npos);
                auto const hasRawUuid = discovery.output.find(fmt::format("UUID: {} ", uuid)) != std::string::npos;
                CHECK(hasRawUuid == (std::string_view { uuid } == expectedUuid));
            }

            THEN("every discovery resource that was created is released")
            {
                CHECK(mockDcgmOps.m_groupManagementState.destroyCallCount
                      == mockDcgmOps.m_groupManagementState.createCallCount);
                CHECK(mockDcgmOps.m_fieldGroupState.destroyCallCount == mockDcgmOps.m_fieldGroupState.createCallCount);
                CHECK(mockDcgmOps.m_fieldGroupState.unwatchCallCount == mockDcgmOps.m_fieldGroupState.watchCallCount);
            }
        }
    }

    GIVEN("an NvSwitch whose name and UUID are unavailable")
    {
        constexpr dcgm_field_eid_t c_switchId = 1;
        auto const [description, status, nameValue, uuidValue]
            = GENERATE(Catch::Generators::table<char const *, dcgmReturn_t, char const *, char const *>({
                { "not supported with a stale value", DCGM_ST_NOT_SUPPORTED, "stale-value", "stale-value" },
                { "blank placeholders", DCGM_ST_OK, DCGM_STR_BLANK, DCGM_STR_NOT_SUPPORTED },
                { "empty string", DCGM_ST_OK, "", "" },
            }));
        CAPTURE(description, status, nameValue, uuidValue);
        AddNvSwitch(c_switchId, nameValue, uuidValue, status, status);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the name and UUID are displayed as N/A")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find("1 NvSwitch found.") != std::string::npos);
                CHECK(discovery.output.find("Name: N/A") != std::string::npos);
                CHECK(discovery.output.find("UUID: N/A") != std::string::npos);
                CHECK(discovery.output.find(fmt::format("Name: {} ", nameValue)) == std::string::npos);
                CHECK(discovery.output.find(fmt::format("UUID: {} ", uuidValue)) == std::string::npos);
            }
        }
    }

    GIVEN("an NvSwitch whose values are blank on the first read")
    {
        constexpr dcgm_field_eid_t c_switchId    = 7;
        constexpr char c_switchName[]            = "Delayed NvSwitch";
        auto const [description, firstReadValue] = GENERATE(Catch::Generators::table<char const *, char const *>({
            { "blank placeholder", DCGM_STR_BLANK },
            { "not-supported placeholder", DCGM_STR_NOT_SUPPORTED },
            { "empty string", "" },
        }));
        CAPTURE(description, firstReadValue);
        auto const blankName
            = MakeStringFieldValue(DCGM_FE_SWITCH, c_switchId, DCGM_FI_DEV_NVSWITCH_NAME, DCGM_ST_OK, firstReadValue);
        auto const blankUuid
            = MakeStringFieldValue(DCGM_FE_SWITCH, c_switchId, DCGM_FI_DEV_NVSWITCH_UUID, DCGM_ST_OK, firstReadValue);
        auto const realName
            = MakeStringFieldValue(DCGM_FE_SWITCH, c_switchId, DCGM_FI_DEV_NVSWITCH_NAME, DCGM_ST_OK, c_switchName);
        auto const realUuid
            = MakeStringFieldValue(DCGM_FE_SWITCH, c_switchId, DCGM_FI_DEV_NVSWITCH_UUID, DCGM_ST_OK, "255");
        AddNvSwitchWithoutValues(c_switchId);
        mockDcgmOps.m_entitiesGetLatestValuesState.handler = [&](dcgmHandle_t,
                                                                 dcgmGroupEntityPair_t *,
                                                                 unsigned int,
                                                                 unsigned short *,
                                                                 unsigned int,
                                                                 unsigned int,
                                                                 dcgmFieldValue_v2 *values) {
            bool const isFirstRead = mockDcgmOps.m_entitiesGetLatestValuesState.callCount == 1;
            values[0]              = isFirstRead ? blankName : realName;
            values[1]              = isFirstRead ? blankUuid : realUuid;
            return DCGM_ST_OK;
        };

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the values from the later read are displayed")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find(fmt::format("Name: {}", c_switchName)) != std::string::npos);
                CHECK(discovery.output.find("UUID: 0x00000000000000ff") != std::string::npos);
                CHECK(discovery.output.find("N/A") == std::string::npos);
                CHECK(discovery.output.find("<<<") == std::string::npos);
            }
        }
    }

    GIVEN("an NvSwitch with only one available field")
    {
        constexpr dcgm_field_eid_t c_switchId = 3;
        constexpr char c_switchName[]         = "Partially Available NvSwitch";
        constexpr char c_displayedUuid[]      = "0x00000000000000ff";
        auto const isNameUnavailable          = GENERATE(false, true);
        CAPTURE(isNameUnavailable);
        AddNvSwitch(c_switchId,
                    c_switchName,
                    "255",
                    isNameUnavailable ? DCGM_ST_NOT_SUPPORTED : DCGM_ST_OK,
                    isNameUnavailable ? DCGM_ST_OK : DCGM_ST_NOT_SUPPORTED);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("only the unavailable field is displayed as N/A")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find(fmt::format("Name: {}", isNameUnavailable ? "N/A" : c_switchName))
                      != std::string::npos);
                CHECK(discovery.output.find(fmt::format("UUID: {}", isNameUnavailable ? c_displayedUuid : "N/A"))
                      != std::string::npos);
                CHECK(discovery.output.find(isNameUnavailable ? c_switchName : c_displayedUuid) == std::string::npos);
            }
        }
    }

    GIVEN("an NvSwitch whose returned values are not usable strings")
    {
        constexpr dcgm_field_eid_t c_switchId = 5;
        constexpr char c_unusableValue[]      = "unusable-value";
        auto const [description, status, fieldType]
            = GENERATE(Catch::Generators::table<char const *, dcgmReturn_t, unsigned short>({
                { "no data status", DCGM_ST_NO_DATA, DCGM_FT_STRING },
                { "non-string field type", DCGM_ST_OK, DCGM_FT_INT64 },
            }));
        CAPTURE(description, status, fieldType);
        AddNvSwitchWithoutValues(c_switchId);
        auto nameValue
            = MakeStringFieldValue(DCGM_FE_SWITCH, c_switchId, DCGM_FI_DEV_NVSWITCH_NAME, status, c_unusableValue);
        nameValue.fieldType = fieldType;
        auto uuidValue      = nameValue;
        uuidValue.fieldId   = DCGM_FI_DEV_NVSWITCH_UUID;
        SetLatestValuesResponse({ nameValue, uuidValue });

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the name and UUID are displayed as N/A")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find("Name: N/A") != std::string::npos);
                CHECK(discovery.output.find("UUID: N/A") != std::string::npos);
                CHECK(discovery.output.find(c_unusableValue) == std::string::npos);
            }
        }
    }

    GIVEN("two NvSwitches where the response omits the second switch")
    {
        constexpr dcgm_field_eid_t c_firstSwitchId  = 6;
        constexpr dcgm_field_eid_t c_secondSwitchId = 7;
        constexpr char c_firstSwitchName[]          = "First NvSwitch";
        AddNvSwitchWithoutValues(c_firstSwitchId);
        AddNvSwitchWithoutValues(c_secondSwitchId);
        SetLatestValuesResponse({
            MakeStringFieldValue(
                DCGM_FE_SWITCH, c_firstSwitchId, DCGM_FI_DEV_NVSWITCH_NAME, DCGM_ST_OK, c_firstSwitchName),
            MakeStringFieldValue(DCGM_FE_SWITCH, c_firstSwitchId, DCGM_FI_DEV_NVSWITCH_UUID, DCGM_ST_OK, "16"),
        });

        WHEN("discovered devices are displayed")
        {
            auto const discovery     = RunDiscovery();
            auto const switchSection = GetNvSwitchSection(discovery.output);
            auto const firstRows     = GetEntityRows(switchSection, c_firstSwitchId);
            auto const secondRows    = GetEntityRows(switchSection, c_secondSwitchId);
            CAPTURE(discovery.output);

            THEN("the returned switch shows its values and the omitted switch shows N/A")
            {
                REQUIRE(!firstRows.empty());
                REQUIRE(!secondRows.empty());
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find("2 NvSwitches found.") != std::string::npos);
                CHECK(firstRows.find(fmt::format("Name: {}", c_firstSwitchName)) != std::string_view::npos);
                CHECK(firstRows.find("UUID: 0x0000000000000010") != std::string_view::npos);
                CHECK(firstRows.find("N/A") == std::string_view::npos);
                CHECK(secondRows.find("Name: N/A") != std::string_view::npos);
                CHECK(secondRows.find("UUID: N/A") != std::string_view::npos);
                CHECK(secondRows.find(c_firstSwitchName) == std::string_view::npos);
            }
        }
    }

    GIVEN("an NvSwitch whose discovery setup fails at one step")
    {
        constexpr dcgm_field_eid_t c_switchId = 4;
        enum class FailedStep
        {
            GroupCreate,
            GroupAdd,
            FieldGroupCreate,
            FieldWatch,
            LatestValuesRead,
        };
        auto const [failedStep, failedStepName, groupDestroys, fieldGroupDestroys, unwatches]
            = GENERATE(Catch::Generators::table<FailedStep, char const *, int, int, int>({
                { FailedStep::GroupCreate, "entity group create", 0, 0, 0 },
                { FailedStep::GroupAdd, "entity group add", 1, 0, 0 },
                { FailedStep::FieldGroupCreate, "field group create", 1, 0, 0 },
                { FailedStep::FieldWatch, "field watch", 1, 1, 0 },
                { FailedStep::LatestValuesRead, "latest values read", 1, 1, 1 },
            }));
        CAPTURE(failedStepName);
        switch (failedStep)
        {
            case FailedStep::GroupCreate:
                mockDcgmOps.m_groupManagementState.createReturn = DCGM_ST_GENERIC_ERROR;
                break;
            case FailedStep::GroupAdd:
                mockDcgmOps.m_groupManagementState.addReturn = DCGM_ST_BADPARAM;
                break;
            case FailedStep::FieldGroupCreate:
                mockDcgmOps.m_fieldGroupState.createReturn = DCGM_ST_BADPARAM;
                break;
            case FailedStep::FieldWatch:
                mockDcgmOps.m_fieldGroupState.watchReturn = DCGM_ST_NOT_SUPPORTED;
                break;
            case FailedStep::LatestValuesRead:
                mockDcgmOps.m_entitiesGetLatestValuesState.returnCode = DCGM_ST_CONNECTION_NOT_VALID;
                break;
        }
        AddNvSwitchWithoutValues(c_switchId);

        WHEN("discovered devices are displayed")
        {
            auto const discovery = RunDiscovery();

            THEN("the switch is listed with N/A values and the created resources are released")
            {
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(discovery.output.find("1 NvSwitch found.") != std::string::npos);
                CHECK(discovery.output.find("Name: N/A") != std::string::npos);
                CHECK(discovery.output.find("UUID: N/A") != std::string::npos);
                CHECK(mockDcgmOps.m_groupManagementState.destroyCallCount == groupDestroys);
                CHECK(mockDcgmOps.m_fieldGroupState.destroyCallCount == fieldGroupDestroys);
                CHECK(mockDcgmOps.m_fieldGroupState.unwatchCallCount == unwatches);
            }
        }
    }

    GIVEN("an NvSwitch and a ConnectX with the same entity ID")
    {
        constexpr dcgm_field_eid_t c_entityId    = 0;
        constexpr char c_switchName[]            = "SW-0";
        constexpr char c_switchDisplayedUuid[]   = "UUID: 0x0000000000000010";
        constexpr char c_connectXName[]          = "IB-CX-0";
        constexpr char c_connectXDisplayedGuid[] = "GUID: 16 ";
        AddNvSwitch(c_entityId, c_switchName, "16");
        AddConnectX(c_entityId, c_connectXName, "16");

        WHEN("discovered devices are displayed")
        {
            auto const discovery       = RunDiscovery();
            auto const switchSection   = GetNvSwitchSection(discovery.output);
            auto const connectXSection = GetConnectXSection(discovery.output);
            CAPTURE(discovery.output);

            THEN("each device shows only the values of its own entity group")
            {
                REQUIRE(!switchSection.empty());
                REQUIRE(!connectXSection.empty());
                CHECK(discovery.result == DCGM_ST_OK);
                CHECK(switchSection.find(fmt::format("Name: {}", c_switchName)) != std::string_view::npos);
                CHECK(switchSection.find(c_switchDisplayedUuid) != std::string_view::npos);
                CHECK(switchSection.find(c_connectXName) == std::string_view::npos);
                CHECK(switchSection.find("GUID:") == std::string_view::npos);
                CHECK(connectXSection.find(fmt::format("Name: {}", c_connectXName)) != std::string_view::npos);
                CHECK(connectXSection.find(c_connectXDisplayedGuid) != std::string_view::npos);
                CHECK(connectXSection.find(c_switchName) == std::string_view::npos);
                CHECK(connectXSection.find("UUID:") == std::string_view::npos);
            }
        }
    }
}

TEST_CASE("Query::DisplayCpuInfo")
{
    GIVEN("a Query object and mocked CPU hierarchy")
    {
        DcgmNs::MockDcgmOps mockDcgmOps;
        Query query(mockDcgmOps);
        auto handle = static_cast<dcgmHandle_t>(0x91);

        SECTION("CPU attributes are displayed")
        {
            CoutCapture capture;

            CHECK(query.DisplayCpuInfo(handle, 0, "a") == DCGM_ST_OK);
            CHECK(mockDcgmOps.m_queryState.cpuHierarchyCallCount == 1);
            CHECK(capture.str().find("CPU ID: 0") != std::string::npos);
            CHECK(capture.str().find("cpu-serial-0") != std::string::npos);
            CHECK(capture.str().find("Cores: 0-3") != std::string::npos);
        }

        SECTION("Missing CPUs are rejected")
        {
            CoutCapture capture;

            CHECK(query.DisplayCpuInfo(handle, 3, "a") == DCGM_ST_BADPARAM);
            CHECK(mockDcgmOps.m_queryState.cpuHierarchyCallCount == 1);
        }

        SECTION("CPU hierarchy failures are returned")
        {
            mockDcgmOps.m_queryState.cpuHierarchyReturn = DCGM_ST_BADPARAM;
            CoutCapture capture;

            CHECK(query.DisplayCpuInfo(handle, 0, "a") == DCGM_ST_BADPARAM);
            CHECK(mockDcgmOps.m_queryState.cpuHierarchyCallCount == 1);
        }
    }
}

TEST_CASE("Query::DisplayGroupInfo")
{
    GIVEN("a Query object and mocked group info")
    {
        DcgmNs::MockDcgmOps mockDcgmOps;
        mockDcgmOps.m_deviceAttributesState.overrideAttributes = DcgmNs::MockDcgmOps::MakeDefaultDeviceAttributes();
        Query query(mockDcgmOps);
        auto handle = static_cast<dcgmHandle_t>(0x92);
        mockDcgmOps.m_groupInfoState.overrideInfo
            = DcgmNs::MockDcgmOps::MakeGroupInfo("query-group", { { DCGM_FE_GPU, 0 }, { DCGM_FE_CPU, 1 } });

        SECTION("Verbose group output displays GPU details and non-GPU entities")
        {
            CoutCapture capture;

            CHECK(query.DisplayGroupInfo(handle, 7, "a", true) == DCGM_ST_OK);
            CHECK(mockDcgmOps.m_groupInfoState.callCount == 1);
            CHECK(mockDcgmOps.m_groupInfoState.lastGroupId == 7);
            CHECK(capture.str().find("Device info") != std::string::npos);
            CHECK(capture.str().find("GPU ID: 0") != std::string::npos);
            CHECK(capture.str().find("CPU id: 1") != std::string::npos);
        }

        SECTION("Non-verbose group output summarizes shared attributes")
        {
            CoutCapture capture;

            CHECK(query.DisplayGroupInfo(handle, 7, "a", false) == DCGM_ST_OK);
            CHECK(mockDcgmOps.m_groupInfoState.callCount == 1);
            CHECK(capture.str().find("Group of 2 GPUs") != std::string::npos);
            CHECK(capture.str().find("Non-homogenous settings across group. Use with -v flag") != std::string::npos);
        }

        SECTION("Empty groups are accepted")
        {
            mockDcgmOps.m_groupInfoState.overrideInfo = DcgmNs::MockDcgmOps::MakeGroupInfo("query-group");
            CoutCapture capture;

            CHECK(query.DisplayGroupInfo(handle, 7, "a", false) == DCGM_ST_OK);
            CHECK(capture.str().find("No devices in group") != std::string::npos);
        }

        SECTION("Group lookup failures are returned")
        {
            mockDcgmOps.m_groupInfoState.returnCode = DCGM_ST_NOT_CONFIGURED;
            CoutCapture capture;

            CHECK(query.DisplayGroupInfo(handle, 7, "a", false) == DCGM_ST_NOT_CONFIGURED);
            CHECK(capture.str().find("The Group is not found") != std::string::npos);
        }
    }
}

TEST_CASE("FormatMigHierarchy")
{
    GIVEN("a MIG hierarchy with a GPU instance and compute instance")
    {
        dcgmMigHierarchy_v2 hierarchy {};
        hierarchy.version = dcgmMigHierarchy_version2;

        auto &instance                = hierarchy.entityList[hierarchy.count++];
        instance.entity.entityGroupId = DCGM_FE_GPU_I;
        instance.entity.entityId      = 11;
        instance.parent.entityGroupId = DCGM_FE_GPU;
        instance.parent.entityId      = 3;
        std::strncpy(instance.info.gpuUuid, "GPU-test-uuid", sizeof(instance.info.gpuUuid) - 1);
        instance.info.nvmlGpuIndex          = 7;
        instance.info.nvmlInstanceId        = 2;
        instance.info.nvmlComputeInstanceId = static_cast<unsigned int>(-1);

        auto &computeInstance                      = hierarchy.entityList[hierarchy.count++];
        computeInstance.entity.entityGroupId       = DCGM_FE_GPU_CI;
        computeInstance.entity.entityId            = 12;
        computeInstance.parent.entityGroupId       = DCGM_FE_GPU_I;
        computeInstance.parent.entityId            = 11;
        computeInstance.info.nvmlGpuIndex          = 7;
        computeInstance.info.nvmlInstanceId        = 2;
        computeInstance.info.nvmlComputeInstanceId = 4;

        WHEN("the hierarchy is formatted")
        {
            auto output = FormatMigHierarchy(hierarchy);

            CHECK(output.find("Instance Hierarchy") != std::string::npos);
            CHECK(output.find("GPU GPU-test-uuid (EntityID: 3)") != std::string::npos);
            CHECK(output.find("GPU Instance (EntityID: 11)") != std::string::npos);
            CHECK(output.find("Compute Instance (EntityID: 12)") != std::string::npos);
            CHECK(output.find("CI 7/2/4") != std::string::npos);
        }
    }
}

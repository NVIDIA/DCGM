/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
/*
 * Query.cpp
 *
 */

#include "Query.h"

#include "CommandOutputController.h"
#include "DcgmiOutput.h"
#include "dcgmi_common.h"

#include <DcgmStringHelpers.h>
#include <Defer.hpp>
#include <EntityListHelpers.h>
#include <dcgm_agent.h>
#include <dcgm_fields.h>
#include <dcgm_structs.h>
#include <dcgm_structs_internal.h>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string.h>
#include <string_view>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_map>


/**************************************************************************************/

const static char c_GpuIdTag[]      = "GPU ID";
const static char c_DeviceInfoTag[] = "Device Information";

#define GPU_BUS_ID_TAG "<GPU_PCI_BUS_ID"
#define GPU_UUID_TAG   "<GPU_UUID"
#define GPU_ID_TAG     "<GPUID"
#define GPU_NAME_TAG   "<GPU_NAME"

static const char c_name[]        = "Name";
static const char c_busId[]       = "PCI Bus ID";
static const char c_deviceUuid[]  = "Device UUID";
static const char c_cores[]       = "Cores";
static const char c_gpuAffinity[] = "GPU Affinity";

#define ERROR_RETURN_TAG  "<ERROR_RETURN_STRING"
#define ERROR_MESSAGE_TAG "<ERROR_MESSAGE"


/* Device Info */
static const char QUERY_DEVICE_HEADER[]
    = "+--------------------------+-------------------------------------------------+\n"
      "| <HEADER_INFO           > | Device Information                              |\n"
      "+==========================+=================================================+\n";

static const char QUERY_ATTRIBUTE_DATA[]
    = "| <ATTRIBUTE              >| <DEVICE_ATTRIBUTE_INFO                         >|\n";

static const char QUERY_ATTRIBUTE_FOOTER[]
    = "+--------------------------+-------------------------------------------------+\n";

#define HEADER_TAG         "<HEADER_INFO"
#define ATTRIBUTE_TAG      "<ATTRIBUTE"
#define ATTRIBUTE_DATA_TAG "<DEVICE_ATTRIBUTE_INFO"

static const char c_gpuId[] = "GPU ID";
static const char c_info[]  = "Device Information";

static const char c_switchId[] = "Switch ID";
static char const c_uuid[]     = "UUID";

static const char c_cxId[] = "ConnectX";
static char const c_guid[] = "GUID";

static const char c_cpuId[] = "CPU ID";

/*****************************************************************************************/

Query::Query(DcgmNs::DcgmOpsAnyRef dcgmOps)
    : m_dcgmOps(dcgmOps)
{}

Query::~Query()
{
    // TODO Auto-generated destructor stub
}

/********************************************************************************/
static std::unordered_map<dcgm_field_eid_t, std::string> HelperGetCpuModels(
    dcgmHandle_t dcgmHandle,
    std::vector<dcgm_field_eid_t> const &entityIds,
    DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    std::unordered_map<dcgm_field_eid_t, std::string> cpuModels;
    cpuModels.reserve(entityIds.size());
    if (entityIds.empty())
    {
        return cpuModels;
    }

    std::vector<dcgmGroupEntityPair_t> entities;
    entities.reserve(entityIds.size());
    for (auto const entityId : entityIds)
    {
        entities.push_back({ .entityGroupId = DCGM_FE_CPU, .entityId = entityId });
    }

    dcgmGpuGrp_t groupId = DCGM_GROUP_NULL;
    DcgmNs::Defer destroyGroup([&dcgmOps, &groupId, dcgmHandle] {
        if (groupId == DCGM_GROUP_NULL)
        {
            return;
        }

        dcgmReturn_t const destroyResult = dcgmOps.dcgmGroupDestroy(dcgmHandle, groupId);
        if (destroyResult != DCGM_ST_OK)
        {
            log_warning("Unable to destroy temporary CPU discovery group {}: {}", groupId, errorString(destroyResult));
        }
    });

    dcgmReturn_t result = dcgmi_create_entity_group(dcgmHandle, DCGM_GROUP_EMPTY, &groupId, entities, dcgmOps);
    if (result != DCGM_ST_OK)
    {
        log_warning("Unable to create temporary CPU discovery group: {}", errorString(result));
        return cpuModels;
    }

    unsigned short fieldId = DCGM_FI_DEV_CPU_MODEL;
    std::vector<unsigned short> const fieldIds { fieldId };
    dcgmFieldGrp_t fieldGroupId {};
    result = dcgmi_create_field_group(dcgmHandle, &fieldGroupId, fieldIds, dcgmOps);
    if (result != DCGM_ST_OK)
    {
        log_warning("Unable to create a temporary CPU model field group: {}", errorString(result));
        return cpuModels;
    }

    DcgmNs::Defer destroyFieldGroup([&dcgmOps, dcgmHandle, fieldGroupId] {
        dcgmReturn_t const destroyResult = dcgmOps.dcgmFieldGroupDestroy(dcgmHandle, fieldGroupId);
        if (destroyResult != DCGM_ST_OK)
        {
            log_warning(
                "Unable to destroy temporary CPU model field group {}: {}", fieldGroupId, errorString(destroyResult));
        }
    });

    result = dcgmOps.dcgmWatchFields(dcgmHandle, groupId, fieldGroupId, 1000000, 30.0, 1);
    if (result != DCGM_ST_OK)
    {
        log_warning("Unable to watch the CPU model field: {}", errorString(result));
        return cpuModels;
    }

    DcgmNs::Defer unwatchFields([&dcgmOps, dcgmHandle, groupId, fieldGroupId] {
        dcgmReturn_t const unwatchResult = dcgmOps.dcgmUnwatchFields(dcgmHandle, groupId, fieldGroupId);
        if (unwatchResult != DCGM_ST_OK)
        {
            log_warning("Unable to unwatch the CPU model field: {}", errorString(unwatchResult));
        }
    });

    // Force the first watched sample and wait for collection to finish before querying it.
    result = dcgmOps.dcgmUpdateAllFields(dcgmHandle, 1);
    if (result != DCGM_ST_OK)
    {
        log_warning("Unable to update watched fields before retrieving CPU models: {}", errorString(result));
        return cpuModels;
    }

    std::vector<dcgmFieldValue_v2> values(entityIds.size());
    result = dcgmOps.dcgmEntitiesGetLatestValues(
        dcgmHandle, entities.data(), entities.size(), &fieldId, 1, 0, values.data());
    if (result != DCGM_ST_OK)
    {
        log_warning("Unable to retrieve CPU model values: {}", errorString(result));
        return cpuModels;
    }

    for (auto const &value : values)
    {
        if (value.status != DCGM_ST_OK || value.fieldType != DCGM_FT_STRING || value.value.str[0] == '\0'
            || DCGM_STR_IS_BLANK(value.value.str))
        {
            log_debug("Ignoring CPU {} model value: status={} ({}), fieldType='{}'",
                      value.entityId,
                      value.status,
                      errorString(static_cast<dcgmReturn_t>(value.status)),
                      value.fieldType);
            continue;
        }

        cpuModels[value.entityId] = value.value.str;
    }

    return cpuModels;
}

/********************************************************************************/
dcgmReturn_t Query::HelperDisplayDiscoveredCpus(dcgmHandle_t dcgmHandle)
{
    std::vector<dcgm_field_eid_t> entityIds;
    dcgmCpuHierarchy_t stCpuHierarchy {};
    stCpuHierarchy.version = dcgmCpuHierarchy_version2;
    DcgmiOutputColumns outColumns;
    DcgmiOutput &out = outColumns;

    DcgmiOutputFieldSelector cpuIdSelector   = DcgmiOutputFieldSelector().child(c_cpuId);
    DcgmiOutputFieldSelector cpuInfoSelector = DcgmiOutputFieldSelector().child(c_info);

    out.setOption(DCGMI_OUTPUT_OPTIONS_SEPARATE_SECTIONS, true);

    out.addColumn(8, c_cpuId, cpuIdSelector);
    out.addColumn(70, c_info, cpuInfoSelector);

    /* Display the CPUs in the system */
    dcgmReturn_t result = HelperGetEntityList(dcgmHandle, DCGM_FE_CPU, entityIds);
    if (DCGM_ST_OK != result)
    {
        if (result == DCGM_ST_MODULE_NOT_LOADED)
        {
            log_debug("No Nvidia CPUs found on this system.");
        }
        else
        {
            SHOW_AND_LOG_ERROR << fmt::format(
                "Cannot get CPU list from remote node. Error: {}: {}", result, errorString(result));
            return result;
        }
    }
    else
    {
        result = m_dcgmOps.dcgmGetCpuHierarchy_v2(dcgmHandle, &stCpuHierarchy);
        if (result != DCGM_ST_OK)
        {
            SHOW_AND_LOG_ERROR << fmt::format(
                "Unable to get CPU hierarchy. Error: {}: {}", result, errorString(result));
            return result;
        }
    }

    auto const cpuModels = HelperGetCpuModels(dcgmHandle, entityIds, m_dcgmOps);

    std::cout << fmt::format("{} CPU{} found.", entityIds.size(), (entityIds.size() == 1 ? "" : "s")) << std::endl;
    for (auto const &entityId : entityIds)
    {
        std::string idStr   = std::to_string(entityId);
        out[idStr][c_cpuId] = idStr;

        if (entityId >= stCpuHierarchy.numCpus)
        {
            out[idStr][c_info].setOrAppend("Error: Entity ID exceeded the number of known CPUs.");
            log_error("Error: Entity ID {} exceeded the number of known CPUs.", entityId);
            continue;
        }

        auto coreMap = HelperBuildCpuListFromRanges(
            HelperGetCpuRangesFromBitmask(stCpuHierarchy.cpus[entityId].ownedCores.bitmask, DCGM_MAX_NUM_CPU_CORES));
        auto const model = cpuModels.find(entityId);
        out[idStr][c_info].setOrAppend(
            fmt::format("{}: {}", c_name, model == cpuModels.end() ? "Unknown" : model->second));
        out[idStr][c_info].setOrAppend(std::string("Serial number : ") + stCpuHierarchy.cpus[entityId].serial);
        out[idStr][c_info].setOrAppend(coreMap);
    }
    std::cout << out.str();

    return DCGM_ST_OK;
}

/********************************************************************************/
auto HelperGetFilteredGpuStatuses(dcgmHandle_t dcgmHandle,
                                  std::vector<dcgm_field_eid_t> const &entityIds,
                                  bool showAll,
                                  DcgmNs::DcgmOpsAnyRef &dcgmOps) noexcept
{
    assert(std::ranges::is_sorted(entityIds));

    using StatusPair_t = std::pair<dcgm_field_eid_t, DcgmEntityStatus_t>;

    auto getGpuStatus = [dcgmHandle, dcgmOps](dcgm_field_eid_t entityId) mutable -> StatusPair_t {
        DcgmEntityStatus_t gpuStatus = DcgmEntityStatusUnknown;
        dcgmOps.dcgmGetGpuStatus(dcgmHandle, entityId, &gpuStatus);
        return { entityId, gpuStatus };
    };

    auto const isOk = [](StatusPair_t const &pair) {
        return pair.second == DcgmEntityStatusOk;
    };
    auto const isNotFake = [](StatusPair_t const &pair) {
        return pair.second != DcgmEntityStatusFake;
    };

    return entityIds | std::views::transform(getGpuStatus) | std::views::filter(showAll ? +isNotFake : +isOk);
}

/********************************************************************************/
void HelperPopulateGpuDeviceOutput(DcgmiOutput &out,
                                   dcgm_field_eid_t gpuId,
                                   DcgmEntityStatus_t status,
                                   dcgmDeviceAttributes_t const &attributes,
                                   bool showAll)
{
    std::string const entityId = std::to_string(gpuId);

    out[entityId][c_gpuId] = gpuId;

    bool const showCachedSuffix = (status != DcgmEntityStatusOk && status != DcgmEntityStatusFake);

    // When showing all GPUs, display status for non-OK statuses
    if (showAll && status != DcgmEntityStatusOk)
    {
        out[entityId][c_info].setOrAppend(fmt::format("Status: {}", DcgmNs::DcgmEntityStatusToString(status)));
    }

    // Display device information
    out[entityId][c_info].setOrAppend(
        fmt::format("{}: {}{}", c_name, attributes.identifiers.deviceName, showCachedSuffix ? " (last known)" : ""));
    out[entityId][c_info].setOrAppend(
        fmt::format("{}: {}{}", c_busId, attributes.identifiers.pciBusId, showCachedSuffix ? " (last known)" : ""));
    out[entityId][c_info].setOrAppend(fmt::format("{}: {}", c_deviceUuid, attributes.identifiers.uuid));
}

/********************************************************************************/
using FieldValues      = std::map<unsigned short, std::string>;
using ValuesByEntityId = std::map<dcgm_field_eid_t, FieldValues>;
using CompletedFields  = std::set<std::pair<dcgm_field_eid_t, unsigned short>>;

constexpr unsigned int c_valueRetryCount = 3;
constexpr auto c_valueRetryDelay         = std::chrono::milliseconds { 100 };

constexpr std::array<unsigned short, 2> c_connectXInfoFieldIds { DCGM_FI_DEV_CONNECTX_NAME, DCGM_FI_DEV_CONNECTX_GUID };
constexpr std::array<unsigned short, 2> c_nvSwitchInfoFieldIds { DCGM_FI_DEV_NVSWITCH_NAME, DCGM_FI_DEV_NVSWITCH_UUID };

static void ValidateAndStoreFieldValues(std::span<dcgmFieldValue_v2 const> values,
                                        dcgm_field_entity_group_t entityGroupId,
                                        std::span<unsigned short const> fieldIds,
                                        ValuesByEntityId &fieldValues,
                                        CompletedFields &completedFields)
{
    for (auto const &value : values)
    {
        if (value.entityGroupId != entityGroupId
            || std::ranges::find(fieldIds, static_cast<unsigned short>(value.fieldId)) == fieldIds.end())
        {
            continue;
        }

        if (value.status == DCGM_ST_NOT_SUPPORTED)
        {
            completedFields.emplace(value.entityId, value.fieldId);
            continue;
        }

        if (value.fieldType != DCGM_FT_STRING || value.status != DCGM_ST_OK)
        {
            continue;
        }

        if (value.value.str[0] == '\0' || DCGM_STR_IS_BLANK(value.value.str))
        {
            continue;
        }

        fieldValues[value.entityId][value.fieldId] = value.value.str;
        completedFields.emplace(value.entityId, value.fieldId);
    }
}

static ValuesByEntityId GetValuesByEntityId(dcgmHandle_t dcgmHandle,
                                            dcgm_field_entity_group_t entityGroupId,
                                            std::vector<dcgm_field_eid_t> const &entityIds,
                                            std::span<unsigned short const> requestedFieldIds,
                                            DcgmNs::DcgmOpsAnyRef dcgmOps)
{
    ValuesByEntityId fieldValues;
    if (entityIds.empty())
    {
        return fieldValues;
    }

    auto const *entityGroupName = DcgmFieldsGetEntityGroupString(entityGroupId);

    std::vector<dcgmGroupEntityPair_t> entities;
    entities.reserve(entityIds.size());
    for (auto const entityId : entityIds)
    {
        entities.push_back({ entityGroupId, entityId });
    }

    static unsigned int requestCount = 0;
    auto const requestId             = requestCount++;
    auto const groupName             = fmt::format("dcgmi_{}_{}_{}", entityGroupName, getpid(), requestId);
    dcgmGpuGrp_t groupId;
    auto fieldResult = dcgmOps.dcgmGroupCreate(dcgmHandle, DCGM_GROUP_EMPTY, groupName.c_str(), &groupId);
    if (fieldResult != DCGM_ST_OK)
    {
        log_debug("Cannot create an entity group for {} discovery. Return: {}", entityGroupName, fieldResult);
        return fieldValues;
    }

    DcgmNs::Defer destroyGroup([&dcgmOps, dcgmHandle, groupId, entityGroupName] {
        auto const destroyResult = dcgmOps.dcgmGroupDestroy(dcgmHandle, groupId);
        if (destroyResult != DCGM_ST_OK)
        {
            log_debug("Cannot destroy the {} discovery entity group. Return: {}", entityGroupName, destroyResult);
        }
    });

    for (auto const entityId : entityIds)
    {
        fieldResult = dcgmOps.dcgmGroupAddEntity(dcgmHandle, groupId, entityGroupId, entityId);
        if (fieldResult != DCGM_ST_OK)
        {
            log_debug(
                "Cannot add {} {} to the discovery entity group. Return: {}", entityGroupName, entityId, fieldResult);
            return fieldValues;
        }
    }

    std::vector<unsigned short> fieldIds(requestedFieldIds.begin(), requestedFieldIds.end());
    dcgmFieldGrp_t fieldGroupId;
    auto const fieldGroupName = fmt::format("dcgmi_{}_info_{}_{}", entityGroupName, getpid(), requestId);
    fieldResult               = dcgmOps.dcgmFieldGroupCreate(
        dcgmHandle, static_cast<int>(fieldIds.size()), fieldIds.data(), fieldGroupName.c_str(), &fieldGroupId);
    if (fieldResult != DCGM_ST_OK)
    {
        log_debug("Cannot create a field group for {} discovery. Return: {}", entityGroupName, fieldResult);
        return fieldValues;
    }

    DcgmNs::Defer destroyFieldGroup([&dcgmOps, dcgmHandle, fieldGroupId, entityGroupName] {
        auto const destroyResult = dcgmOps.dcgmFieldGroupDestroy(dcgmHandle, fieldGroupId);
        if (destroyResult != DCGM_ST_OK)
        {
            log_debug("Cannot destroy the {} discovery field group. Return: {}", entityGroupName, destroyResult);
        }
    });

    fieldResult = dcgmOps.dcgmWatchFields(dcgmHandle, groupId, fieldGroupId, 1000000, 60.0, 1);
    if (fieldResult != DCGM_ST_OK)
    {
        log_debug("Cannot watch {} discovery fields. Return: {}", entityGroupName, fieldResult);
        return fieldValues;
    }

    DcgmNs::Defer unwatchFields([&dcgmOps, dcgmHandle, groupId, fieldGroupId, entityGroupName] {
        auto const unwatchResult = dcgmOps.dcgmUnwatchFields(dcgmHandle, groupId, fieldGroupId);
        if (unwatchResult != DCGM_ST_OK)
        {
            log_debug("Cannot unwatch {} discovery fields. Return: {}", entityGroupName, unwatchResult);
        }
    });

    std::vector<dcgmFieldValue_v2> values(entityIds.size() * fieldIds.size());
    CompletedFields completedFields;
    for (unsigned int retry = 0; retry <= c_valueRetryCount; ++retry)
    {
        values.assign(values.size(), dcgmFieldValue_v2 {});
        fieldResult = dcgmOps.dcgmEntitiesGetLatestValues(dcgmHandle,
                                                          entities.data(),
                                                          static_cast<unsigned int>(entities.size()),
                                                          fieldIds.data(),
                                                          static_cast<unsigned int>(fieldIds.size()),
                                                          0,
                                                          values.data());
        if (fieldResult == DCGM_ST_OK)
        {
            ValidateAndStoreFieldValues(values, entityGroupId, fieldIds, fieldValues, completedFields);

            auto const hasAllFields = std::ranges::all_of(entityIds, [&](dcgm_field_eid_t entityId) {
                return std::ranges::all_of(
                    fieldIds, [&](unsigned short fieldId) { return completedFields.contains({ entityId, fieldId }); });
            });
            if (hasAllFields)
            {
                break;
            }
        }
        else if (fieldResult != DCGM_ST_NO_DATA)
        {
            log_debug("Cannot get {} discovery fields from remote node. Return: {}", entityGroupName, fieldResult);
            break;
        }

        if (retry < c_valueRetryCount)
        {
            std::this_thread::sleep_for(c_valueRetryDelay);
        }
    }
    return fieldValues;
}

/**
 * Returns a printable field value for discovery output.
 *
 * @param[in] valuesByEntityId Values returned by GetValuesByEntityId().
 * @param[in] entityId         Entity whose value is displayed.
 * @param[in] fieldId          Field whose value is displayed.
 *
 * @return The value with non-printable characters replaced by '?', or "N/A" when the value is unavailable.
 *
 * @note A value is unavailable when it was not returned, was not supported, or had a non-OK status.
 */
[[nodiscard]] static std::string GetDisplayFieldValue(ValuesByEntityId const &valuesByEntityId,
                                                      dcgm_field_eid_t entityId,
                                                      unsigned short fieldId)
{
    auto const entityIt = valuesByEntityId.find(entityId);
    if (entityIt == valuesByEntityId.end())
    {
        return "N/A";
    }

    auto const valueIt = entityIt->second.find(fieldId);
    if (valueIt == entityIt->second.end())
    {
        return "N/A";
    }

    auto fieldValue = valueIt->second;
    std::ranges::replace_if(fieldValue, [](unsigned char character) { return std::isprint(character) == 0; }, '?');
    return fieldValue;
}

/**
 * Formats an NvSwitch UUID for display, converting a decimal 64-bit value to zero-padded hexadecimal.
 *
 * @param[in] value NvSwitch UUID field value.
 *
 * @return "0x" followed by 16 hexadecimal digits when @p value is a decimal uint64, otherwise @p value unchanged.
 */
[[nodiscard]] static std::string FormatNvSwitchUuid(std::string_view value)
{
    std::uint64_t uuid     = 0;
    auto const *const last = value.data() + value.size();
    auto const [ptr, ec]   = std::from_chars(value.data(), last, uuid);
    if (ec != std::errc {} || ptr != last)
    {
        return std::string { value };
    }

    return fmt::format("0x{:016x}", uuid);
}

/********************************************************************************/
dcgmReturn_t Query::DisplayDiscoveredDevices(dcgmHandle_t dcgmHandle, bool showAll)
{
    dcgmReturn_t result;
    dcgmDeviceAttributes_t stDeviceAttributes;
    std::vector<dcgm_field_eid_t> entityIds;

    std::string entityId;

    {
        DcgmiOutputColumns outColumns;
        DcgmiOutput &out = outColumns;

        DcgmiOutputFieldSelector gpuIdSelector   = DcgmiOutputFieldSelector().child(c_gpuId);
        DcgmiOutputFieldSelector gpuInfoSelector = DcgmiOutputFieldSelector().child(c_info);

        out.setOption(DCGMI_OUTPUT_OPTIONS_SEPARATE_SECTIONS, true);

        out.addColumn(8, c_gpuId, gpuIdSelector);
        out.addColumn(70, c_info, gpuInfoSelector);

        /* Display the GPUs in the system */

        result = HelperGetEntityList(dcgmHandle, DCGM_FE_GPU, entityIds);
        if (DCGM_ST_OK != result)
        {
            std::cout << "Error: Cannot get GPU list from remote node. Return: " << errorString(result) << std::endl;
            log_error("Cannot get GPU list from remote node. Return: {}", result);
            return result;
        }

        // Get total count for the note message
        std::size_t const totalGpuCount = entityIds.size();

        // Sort entity IDs for consistent output ordering
        std::ranges::sort(entityIds);

        // Get filtered GPU statuses as lazy view
        auto filteredGpus = HelperGetFilteredGpuStatuses(dcgmHandle, entityIds, showAll, m_dcgmOps);

        // Iterate and count as we go
        std::size_t filteredCount = 0;
        for (auto const &[gpuId, finalStatus] : filteredGpus)
        {
            ++filteredCount;

            stDeviceAttributes.version = dcgmDeviceAttributes_version;
            result                     = m_dcgmOps.dcgmGetDeviceAttributes(dcgmHandle, gpuId, &stDeviceAttributes);

            if (DCGM_ST_OK != result)
            {
                entityId               = std::to_string(gpuId);
                out[entityId][c_gpuId] = gpuId;
                out[entityId][c_info].setOrAppend("Error: Cannot get device attributes for GPU.");
                out[entityId][c_info].setOrAppend(fmt::format("Return: {}", errorString(result)));
                log_error("Error getting device attributes with GPU ID: {}. Return: {}", gpuId, result);
            }
            else
            {
                HelperPopulateGpuDeviceOutput(out, gpuId, finalStatus, stDeviceAttributes, showAll);
            }
        }

        fmt::print("{} GPU{} found ({}).\n", filteredCount, filteredCount == 1 ? "" : "s", showAll ? "All" : "Active");

        if (!showAll && filteredCount != totalGpuCount)
        {
            std::cout << "Note: Use -a flag to show all GPUs, including those that are not active." << std::endl;
        }

        std::cout << out.str();
    }

    {
        DcgmiOutputColumns outColumns;
        DcgmiOutput &out = outColumns;

        DcgmiOutputFieldSelector switchIdSelector = DcgmiOutputFieldSelector().child(c_switchId);
        DcgmiOutputFieldSelector infoSelector     = DcgmiOutputFieldSelector().child(c_info);

        out.setOption(DCGMI_OUTPUT_OPTIONS_SEPARATE_SECTIONS, true);

        out.addColumn(11, c_switchId, switchIdSelector);
        out.addColumn(70, c_info, infoSelector);
        /* display the NvSwitches in the system */

        result = HelperGetEntityList(dcgmHandle, DCGM_FE_SWITCH, entityIds);
        if (DCGM_ST_OK != result)
        {
            std::cout << "Error: Cannot get NvSwitch list from remote node. Return: " << errorString(result)
                      << std::endl;
            log_error("Cannot get NvSwitch list from remote node. Return: {}", result);
            return result;
        }

        std::cout << entityIds.size() << " NvSwitch" << (entityIds.size() == 1 ? "" : "es") << " found." << std::endl;
        auto const valuesByEntityId
            = GetValuesByEntityId(dcgmHandle, DCGM_FE_SWITCH, entityIds, c_nvSwitchInfoFieldIds, m_dcgmOps);

        for (auto const &entityId : entityIds)
        {
            auto const entityKey       = std::to_string(entityId);
            out[entityKey][c_switchId] = entityId;
            out[entityKey][c_info].setOrAppend(fmt::format(
                "{}: {}", c_name, GetDisplayFieldValue(valuesByEntityId, entityId, DCGM_FI_DEV_NVSWITCH_NAME)));
            out[entityKey][c_info].setOrAppend(fmt::format(
                "{}: {}",
                c_uuid,
                FormatNvSwitchUuid(GetDisplayFieldValue(valuesByEntityId, entityId, DCGM_FI_DEV_NVSWITCH_UUID))));
        }
        std::cout << out.str();
    }

    {
        DcgmiOutputColumns outColumns;
        DcgmiOutput &out = outColumns;

        DcgmiOutputFieldSelector ibCxIdSelector = DcgmiOutputFieldSelector().child(c_cxId);
        DcgmiOutputFieldSelector infoSelector   = DcgmiOutputFieldSelector().child(c_info);

        out.setOption(DCGMI_OUTPUT_OPTIONS_SEPARATE_SECTIONS, true);

        out.addColumn(10, c_cxId, ibCxIdSelector);
        out.addColumn(70, c_info, infoSelector);
        /* Display the ConnectX devices in the system. */

        result = HelperGetEntityList(dcgmHandle, DCGM_FE_CONNECTX, entityIds);
        if (DCGM_ST_OK != result && DCGM_ST_NOT_SUPPORTED != result && DCGM_ST_FUNCTION_NOT_FOUND != result)
        {
            std::cout << "Error: Cannot get ConnectX list from remote node. Return: " << errorString(result)
                      << std::endl;
            log_error("Cannot get ConnectX list from remote node. Return: {}", result);
            return result;
        }

        std::cout << entityIds.size() << " ConnectX found." << std::endl;
        auto const valuesByEntityId
            = GetValuesByEntityId(dcgmHandle, DCGM_FE_CONNECTX, entityIds, c_connectXInfoFieldIds, m_dcgmOps);

        for (auto const &entityId : entityIds)
        {
            out[std::to_string(entityId)][c_cxId] = entityId;
            out[std::to_string(entityId)][c_info].setOrAppend(fmt::format(
                "{}: {}", c_name, GetDisplayFieldValue(valuesByEntityId, entityId, DCGM_FI_DEV_CONNECTX_NAME)));
            out[std::to_string(entityId)][c_info].setOrAppend(fmt::format(
                "{}: {}", c_guid, GetDisplayFieldValue(valuesByEntityId, entityId, DCGM_FI_DEV_CONNECTX_GUID)));
        }
        std::cout << out.str();
    }

    return HelperDisplayDiscoveredCpus(dcgmHandle);
}
/********************************************************************************/
dcgmReturn_t Query::DisplayDeviceInfo(dcgmHandle_t dcgmHandle,
                                      unsigned int requestedGpuId,
                                      std::string const &attributes)
{
    dcgmDeviceAttributes_t stDeviceAttributes;
    stDeviceAttributes.version      = dcgmDeviceAttributes_version;
    CommandOutputController cmdView = CommandOutputController();
    std::stringstream ss;

    // Check if input attribute flags are valid
    dcgmReturn_t result = HelperValidInput(attributes);
    if (DCGM_ST_OK != result)
    {
        std::cout << "Error: Invalid flags detected. Return: " << errorString(result) << std::endl;
        return result;
    }

    result = m_dcgmOps.dcgmGetDeviceAttributes(dcgmHandle, requestedGpuId, &stDeviceAttributes);

    if (result != DCGM_ST_OK)
    {
        std::cout << "Error: Unable to get GPU info. Return: " << errorString(result) << std::endl;
        DCGM_LOG_ERROR << "Error getting device attributes with GPU ID: " << requestedGpuId << ". Return: " << result;
        return result;
    }
    else if (!stDeviceAttributes.identifiers.brandName[0])
    { // This should be there if the gpu was found
        std::cout << "Error: Unable to get GPU info. Return: Bad parameter passed to function.\n";
        DCGM_LOG_ERROR << "Error getting device attributes with GPU ID: " << requestedGpuId << ". Return: " << result;
        return DCGM_ST_BADPARAM;
    }
    else
    {
        // Parse tags and output selected parameters
        cmdView.setDisplayStencil(QUERY_DEVICE_HEADER);
        ss << "GPU ID: " << requestedGpuId;
        cmdView.addDisplayParameter(HEADER_TAG, ss.str());
        cmdView.display();

        for (char attribute : attributes)
        {
            switch (attribute)
            {
                case 'p':

                    HelperDisplayPowerLimits(stDeviceAttributes.powerLimits, 0);
                    std::cout << QUERY_ATTRIBUTE_FOOTER;

                    break;
                case 't':

                    HelperDisplayThermals(stDeviceAttributes.thermalSettings, 0);
                    std::cout << QUERY_ATTRIBUTE_FOOTER;

                    break;
                case 'c':

                    HelperDisplayClocks(stDeviceAttributes.clockSets);
                    std::cout << QUERY_ATTRIBUTE_FOOTER;

                    break;
                case 'a':

                    HelperDisplayIdentifiers(stDeviceAttributes.identifiers, 0);
                    std::cout << QUERY_ATTRIBUTE_FOOTER;

                    break;
                case 'w':

                    HelperDisplayWorkloadPowerProfiles(dcgmHandle, requestedGpuId);
                    std::cout << QUERY_ATTRIBUTE_FOOTER;

                    break;
                default:
                    // Should never run
                    DCGM_LOG_ERROR << "Unexpected error in querying GPU " << requestedGpuId << ".";
                    break;
            }
        }
    }

    return DCGM_ST_OK;
}

/********************************************************************************/
dcgmReturn_t Query::DisplayCpuInfo(dcgmHandle_t dcgmHandle, unsigned int requestedCpuId, std::string const &attributes)
{
    dcgmCpuHierarchy_t stCpuHierarchy {};
    stCpuHierarchy.version          = dcgmCpuHierarchy_version2;
    CommandOutputController cmdView = CommandOutputController();

    // Check if input attribute flags are valid
    dcgmReturn_t result = DCGM_ST_OK;

    result = m_dcgmOps.dcgmGetCpuHierarchy_v2(dcgmHandle, &stCpuHierarchy);
    if (result != DCGM_ST_OK)
    {
        SHOW_AND_LOG_ERROR << fmt::format("Unable to get CPU hierarchy. Error: {}: {}", result, errorString(result));
        return result;
    }
    else if (requestedCpuId >= stCpuHierarchy.numCpus)
    {
        SHOW_AND_LOG_ERROR << "Requested CPU ID not found: " << requestedCpuId;
        return DCGM_ST_BADPARAM;
    }

    auto coreMap = HelperBuildCpuListFromRanges(
        HelperGetCpuRangesFromBitmask(stCpuHierarchy.cpus[requestedCpuId].ownedCores.bitmask, DCGM_MAX_NUM_CPU_CORES));

    cmdView.setDisplayStencil(QUERY_DEVICE_HEADER);
    cmdView.addDisplayParameter(HEADER_TAG, fmt::format("CPU ID: {}", requestedCpuId));
    cmdView.display();
    for (char attribute : attributes)
    {
        switch (attribute)
        {
            // TODO: Requires some work on these codes and deconflicting with GPU info attributes
            case 'a':
                cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);
                cmdView.addDisplayParameter(ATTRIBUTE_TAG, "CPU Ranges");
                cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, coreMap);
                cmdView.display();
                cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Serial number");
                cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, stCpuHierarchy.cpus[requestedCpuId].serial);
                cmdView.display();
                std::cout << QUERY_ATTRIBUTE_FOOTER;
                break;
            default:
                DCGM_LOG_ERROR << "Unexpected error in querying CPU " << requestedCpuId << ".";
                break;
        }
    }

    return DCGM_ST_OK;
}

/********************************************************************************/

dcgmReturn_t Query::DisplayGroupInfo(dcgmHandle_t mNvcmHandle,
                                     unsigned int requestedGroupId,
                                     std::string const &attributes,
                                     bool verbose)
{
    dcgmReturn_t result                              = DCGM_ST_OK;
    std::unique_ptr<dcgmGroupInfo_t> stNvcmGroupInfo = std::make_unique<dcgmGroupInfo_t>();

    stNvcmGroupInfo->version = dcgmGroupInfo_version;
    result = m_dcgmOps.dcgmGroupGetInfo(mNvcmHandle, (dcgmGpuGrp_t)(long long)requestedGroupId, stNvcmGroupInfo.get());
    if (DCGM_ST_OK != result)
    {
        std::string error = (result == DCGM_ST_NOT_CONFIGURED) ? "The Group is not found" : errorString(result);
        std::cout << "Error: Cannot get group info from remote node. Return: " << error << std::endl;
        log_error("Error getting group info with Group ID: {}. Return: {}", requestedGroupId, result);
        return result;
    }

    if (stNvcmGroupInfo->count == 0)
    {
        std::cout << "No devices in group.\n";
    }
    else if (!verbose)
    {
        result = HelperDisplayNonVerboseGroup(mNvcmHandle, *(stNvcmGroupInfo), attributes);
    }
    else
    {
        std::cout << "Device info: " << std::endl;
        for (unsigned int i = 0; i < stNvcmGroupInfo->count; i++)
        {
            if (stNvcmGroupInfo->entityList[i].entityGroupId != DCGM_FE_GPU)
            {
                std::cout << DcgmFieldsGetEntityGroupString(stNvcmGroupInfo->entityList[i].entityGroupId)
                          << " id: " << stNvcmGroupInfo->entityList[i].entityId << std::endl;
                continue;
            }

            result = DisplayDeviceInfo(mNvcmHandle, stNvcmGroupInfo->entityList[i].entityId, attributes);

            if (result != DCGM_ST_OK)
            {
                break;
            }
        }
    }

    return result;
}

/********************************************************************************/
dcgmReturn_t Query::HelperDisplayNonVerboseGroup(dcgmHandle_t mNvcmHandle,
                                                 dcgmGroupInfo_t &stNvcmGroupInfo,
                                                 std::string attributes)
{
    dcgmReturn_t result;
    std::unique_ptr<dcgmDeviceAttributes_t[]> stDeviceAttributes { new dcgmDeviceAttributes_t[stNvcmGroupInfo.count] };
    CommandOutputController cmdView = CommandOutputController();
    std::stringstream ss;
    bool allTheSame = true;
    unsigned int bitvector;

    // Check if input attribute flags are valid
    result = HelperValidInput(attributes);
    if (DCGM_ST_OK != result)
    {
        std::cout << "Error: Invalid flags detected. Return: " << errorString(result) << std::endl;
        return result;
    }

    for (unsigned int i = 0; i < stNvcmGroupInfo.count; i++)
    {
        if (stNvcmGroupInfo.entityList[i].entityGroupId != DCGM_FE_GPU)
        {
            std::cout << DcgmFieldsGetEntityGroupString(stNvcmGroupInfo.entityList[i].entityGroupId)
                      << " id: " << stNvcmGroupInfo.entityList[i].entityId << std::endl;
            continue;
        }

        stDeviceAttributes[i].version = dcgmDeviceAttributes_version;
        result                        = m_dcgmOps.dcgmGetDeviceAttributes(
            mNvcmHandle, stNvcmGroupInfo.entityList[i].entityId, &stDeviceAttributes[i]);

        if (result != DCGM_ST_OK)
        {
            std::cout << "Error: Unable to get GPU info. Return: " << errorString(result) << std::endl;
            log_error("Error getting device attributes with GPU ID: {}. Return: {}",
                      stNvcmGroupInfo.entityList[i].entityId,
                      result);
            return result;
        }
    }

    // Parse tags and output selected parameters
    cmdView.setDisplayStencil(QUERY_DEVICE_HEADER);
    ss << "Group of " << stNvcmGroupInfo.count << " GPUs";
    cmdView.addDisplayParameter(HEADER_TAG, ss.str());
    cmdView.display();

    cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);
    // Display Info
    for (unsigned int i = 0; i < attributes.length(); i++)
    {
        switch (attributes.at(i))
        {
            case 'p':
                bitvector = 0;

                // See if all GPUS match
                for (unsigned int i = 1; i < stNvcmGroupInfo.count; i++)
                {
                    if (stDeviceAttributes[0].powerLimits.curPowerLimit
                        != stDeviceAttributes[i].powerLimits.curPowerLimit)
                    {
                        bitvector |= (1 << 0); // flip bit for curPower limit to be replaced with **** in display
                    }
                    if (stDeviceAttributes[0].powerLimits.defaultPowerLimit
                        != stDeviceAttributes[i].powerLimits.defaultPowerLimit)
                    {
                        bitvector |= (1 << 1);
                    }
                    if (stDeviceAttributes[0].powerLimits.maxPowerLimit
                        != stDeviceAttributes[i].powerLimits.maxPowerLimit)
                    {
                        bitvector |= (1 << 2);
                    }
                    if (stDeviceAttributes[0].powerLimits.minPowerLimit
                        != stDeviceAttributes[i].powerLimits.minPowerLimit)
                    {
                        bitvector |= (1 << 3);
                    }
                    if (stDeviceAttributes[0].powerLimits.enforcedPowerLimit
                        != stDeviceAttributes[i].powerLimits.enforcedPowerLimit)
                    {
                        bitvector |= (1 << 4);
                    }
                }

                HelperDisplayPowerLimits(stDeviceAttributes[0].powerLimits, bitvector);

                std::cout << QUERY_ATTRIBUTE_FOOTER;

                break;

            case 't':
                bitvector = 0;

                // See if all GPUS match
                for (unsigned int i = 1; i < stNvcmGroupInfo.count; i++)
                {
                    if (stDeviceAttributes[0].thermalSettings.shutdownTemp
                        != stDeviceAttributes[i].thermalSettings.shutdownTemp)
                    {
                        bitvector |= (1 << 0); // flip bit for shutdown limit to be replaced with **** in display
                    }
                    if (stDeviceAttributes[0].thermalSettings.slowdownTemp
                        != stDeviceAttributes[i].thermalSettings.slowdownTemp)
                    {
                        bitvector |= (1 << 1);
                    }
                }

                HelperDisplayThermals(stDeviceAttributes[0].thermalSettings, bitvector);

                std::cout << QUERY_ATTRIBUTE_FOOTER;

                break;

            case 'c':

                allTheSame = true;

                // See if all GPUS match
                for (unsigned int i = 1; i < stNvcmGroupInfo.count; i++)
                {
                    if (stDeviceAttributes[0].clockSets.count != stDeviceAttributes[i].clockSets.count)
                    {
                        allTheSame = false;
                        break;
                    }
                    else if (stDeviceAttributes[0].clockSets.version != stDeviceAttributes[i].clockSets.version)
                    {
                        allTheSame = false;
                        break;
                    }
                }

                // Now check if all clocks match
                if (allTheSame)
                {
                    std::multimap<unsigned int, unsigned int> clocksMap;
                    for (unsigned int j = 0; j < stDeviceAttributes[0].clockSets.count; j++)
                    {
                        clocksMap.insert(std::make_pair(stDeviceAttributes[0].clockSets.clockSet[j].memClock,
                                                        stDeviceAttributes[0].clockSets.clockSet[j].smClock));
                    }

                    for (unsigned int i = 1; i < stNvcmGroupInfo.count; i++)
                    {
                        for (unsigned int j = 0; j < stDeviceAttributes[i].clockSets.count; j++)
                        {
                            if (clocksMap.find(stDeviceAttributes[i].clockSets.clockSet[j].memClock) == clocksMap.end())
                            {
                                allTheSame = false;
                                break;
                            }
                            else
                            {
                                std::pair<std::multimap<unsigned int, unsigned int>::iterator,
                                          std::multimap<unsigned int, unsigned int>::iterator>
                                    ret;
                                ret = clocksMap.equal_range(stDeviceAttributes[i].clockSets.clockSet[j].memClock);
                                bool matchedClock = false;
                                for (std::multimap<unsigned int, unsigned int>::iterator it = ret.first;
                                     it != ret.second;
                                     ++it)
                                {
                                    if (stDeviceAttributes[i].clockSets.clockSet[j].smClock == it->second)
                                    {
                                        matchedClock = true;
                                        break;
                                    }
                                }

                                if (!matchedClock)
                                {
                                    allTheSame = false;
                                    break;
                                }
                            }
                        }
                    }
                }


                if (allTheSame)
                {
                    HelperDisplayClocks(stDeviceAttributes[0].clockSets);
                }
                else
                {
                    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Supported Clocks (MHz)");
                    cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
                    cmdView.display();
                }

                std::cout << QUERY_ATTRIBUTE_FOOTER;

                break;

            case 'a':
                bitvector = 0;
                // See if all GPUS match
                for (unsigned int i = 1; i < stNvcmGroupInfo.count; i++)
                {
                    if (strcmp(stDeviceAttributes[0].identifiers.deviceName,
                               stDeviceAttributes[i].identifiers.deviceName))
                    {
                        bitvector |= (1 << 0); // flip bit for deviceName to be replaced with **** in display
                    }
                    if (strcmp(stDeviceAttributes[0].identifiers.serial, stDeviceAttributes[i].identifiers.serial))
                    {
                        bitvector |= (1 << 3);
                    }
                    if (strcmp(stDeviceAttributes[0].identifiers.inforomImageVersion,
                               stDeviceAttributes[i].identifiers.inforomImageVersion))
                    {
                        bitvector |= (1 << 4);
                    }
                    if (strcmp(stDeviceAttributes[0].identifiers.vbios, stDeviceAttributes[i].identifiers.vbios))
                    {
                        bitvector |= (1 << 5);
                    }
                }
                // UUID and BusID will always be different so we switch on their bits
                if (stNvcmGroupInfo.count >= 2)
                {
                    bitvector |= ((1 << 1) | (1 << 2));
                }

                HelperDisplayIdentifiers(stDeviceAttributes[0].identifiers, bitvector);
                std::cout << QUERY_ATTRIBUTE_FOOTER;

                break;

            case 'w':

                for (unsigned int i = 0; i < stNvcmGroupInfo.count; i++)
                {
                    std::stringstream ssD;
                    cmdView.setDisplayStencil(QUERY_DEVICE_HEADER);
                    ssD << "GPU ID: " << stNvcmGroupInfo.entityList[i].entityId;
                    cmdView.addDisplayParameter(HEADER_TAG, ssD.str());
                    cmdView.display();

                    if (stNvcmGroupInfo.entityList[i].entityGroupId != DCGM_FE_GPU)
                    {
                        std::cout << DcgmFieldsGetEntityGroupString(stNvcmGroupInfo.entityList[i].entityGroupId)
                                  << " id: " << stNvcmGroupInfo.entityList[i].entityId << std::endl;
                        continue;
                    }

                    HelperDisplayWorkloadPowerProfiles(mNvcmHandle, stNvcmGroupInfo.entityList[i].entityId);
                    std::cout << QUERY_ATTRIBUTE_FOOTER;
                }

                break;

            default:
                // Should never run
                log_error("Unexpected Error.");
                break;
        }
    }

    std::cout << "**** Non-homogenous settings across group. Use with -v flag to see details.\n";

    return DCGM_ST_OK;
}

void Query::HelperDisplayWorkloadPowerProfiles(dcgmHandle_t dcgmHandle, unsigned int gpuId)
{
    dcgmReturn_t result;

    dcgmWorkloadPowerProfileProfilesInfo_v1 profilesInfo   = {};
    dcgmDeviceWorkloadPowerProfilesStatus_v1 profileStatus = {};

    profilesInfo.version  = dcgmWorkloadPowerProfileProfilesInfo_version1;
    profileStatus.version = dcgmDeviceWorkloadPowerProfilesStatus_version1;

    result = m_dcgmOps.dcgmGetDeviceWorkloadPowerProfileInfo(dcgmHandle, gpuId, &profilesInfo, &profileStatus);

    if (result != DCGM_ST_OK)
    {
        std::cout << "Error: Unable to get GPU info. Return: " << errorString(result) << std::endl;
        log_error("Error getting workload power profiles for GPU ID: {}. Return: {}", gpuId, result);
        return;
    }

    std::string profileMask;

    CommandOutputController cmdView = CommandOutputController();
    cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Supported Profiles");
    profileMask = DcgmNs::Utils::HelperDisplayPowerBitmask(profileStatus.profileMask);
    cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, profileMask);
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Requested Profiles");
    profileMask = DcgmNs::Utils::HelperDisplayPowerBitmask(profileStatus.requestedProfileMask);
    cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, profileMask);
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Enforced Profiles");
    profileMask = DcgmNs::Utils::HelperDisplayPowerBitmask(profileStatus.enforcedProfileMask);
    cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, std::move(profileMask));
    cmdView.display();
}

void Query::HelperDisplayClocks(dcgmDeviceSupportedClockSets_t &clocks)
{
    CommandOutputController cmdView = CommandOutputController();
    cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);
    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Supported Clocks (MHz)");
    cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "Memory Clock, SM Clock");
    cmdView.display();

    if (clocks.count == 0)
    {
        cmdView.addDisplayParameter(ATTRIBUTE_TAG, "");
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, DCGM_INT32_NOT_SUPPORTED);
        cmdView.display();
    }

    for (unsigned int k = 0; k < clocks.count; k++)
    {
        cmdView.addDisplayParameter(ATTRIBUTE_TAG, "");
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, HelperFormatClock(clocks.clockSet[k]));
        cmdView.display();
    }
}

void Query::HelperDisplayThermals(dcgmDeviceThermals_t thermals, unsigned int bitvector)
{
    CommandOutputController cmdView = CommandOutputController();
    cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Shutdown Temperature (C)");
    if (bitvector & (1 << 0))
    { // check if bit for shutdown temp is flipped
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, thermals.shutdownTemp);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Slowdown Temperature (C)");
    if (bitvector & (1 << 1))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, thermals.slowdownTemp);
    }
    cmdView.display();
}
void Query::HelperDisplayPowerLimits(dcgmDevicePowerLimits_t powerLimits, unsigned int bitvector)
{
    CommandOutputController cmdView = CommandOutputController();
    cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Current Power Limit (W)");
    if (bitvector & (1 << 0))
    { // check if bit for pwr limit is flipped
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, powerLimits.curPowerLimit);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Default Power Limit (W)");
    if (bitvector & (1 << 1))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, powerLimits.defaultPowerLimit);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Max Power Limit (W)");
    if (bitvector & (1 << 2))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, powerLimits.maxPowerLimit);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Min Power Limit (W)");
    if (bitvector & (1 << 3))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, powerLimits.minPowerLimit);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Enforced Power Limit (W)");
    if (bitvector & (1 << 4))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, powerLimits.enforcedPowerLimit);
    }
    cmdView.display();
}
void Query::HelperDisplayIdentifiers(dcgmDeviceIdentifiers_t &identifiers, unsigned int bitvector)
{
    CommandOutputController cmdView = CommandOutputController();
    cmdView.setDisplayStencil(QUERY_ATTRIBUTE_DATA);

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Device Name");
    if (bitvector & (1 << 0))
    { // check if bit for device name is flipped
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, identifiers.deviceName);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "PCI Bus ID");
    if (bitvector & (1 << 1))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, identifiers.pciBusId);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "UUID");
    if (bitvector & (1 << 2))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, identifiers.uuid);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "Serial Number");
    if (bitvector & (1 << 3))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, identifiers.serial);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "InfoROM Version");
    if (bitvector & (1 << 4))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, identifiers.inforomImageVersion);
    }
    cmdView.display();

    cmdView.addDisplayParameter(ATTRIBUTE_TAG, "VBIOS");
    if (bitvector & (1 << 5))
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, "****");
    }
    else
    {
        cmdView.addDisplayParameter(ATTRIBUTE_DATA_TAG, identifiers.vbios);
    }
    cmdView.display();
}

/********************************************************************************/
dcgmReturn_t Query::DisplayHierarchyInfo(dcgmHandle_t handle)
{
    dcgmMigHierarchy_v2 hierarchy {};
    hierarchy.version = dcgmMigHierarchy_version2;

    dcgmReturn_t ret = m_dcgmOps.dcgmGetGpuInstanceHierarchy(handle, &hierarchy);
    if (ret != DCGM_ST_OK)
    {
        std::cout << "Error: Cannot get hierarchy information from the hostengine. Return: " << errorString(ret)
                  << std::endl;
        DCGM_LOG_ERROR << "Error discovering hierarchy information from the hostengine. Return: " << ret;
        return ret;
    }

    std::cout << FormatMigHierarchy(hierarchy);

    return DCGM_ST_OK;
}


/********************************************************************************/
dcgmReturn_t Query::HelperGetEntityList(dcgmHandle_t dcgmHandle,
                                        dcgm_field_entity_group_t entityGroup,
                                        std::vector<dcgm_field_eid_t> &entityIds)
{
    dcgmReturn_t result;
    dcgm_field_eid_t entities[DCGM_MAX_NUM_DEVICES];
    int numItems = DCGM_MAX_NUM_DEVICES;
    int i;

    entityIds.clear();

    result = m_dcgmOps.dcgmGetEntityGroupEntities(dcgmHandle, entityGroup, entities, &numItems, 0);
    if (DCGM_ST_OK != result)
    {
        if (result != DCGM_ST_MODULE_NOT_LOADED && DCGM_ST_NOT_SUPPORTED != result
            && DCGM_ST_FUNCTION_NOT_FOUND != result)
        {
            std::cout << "Error: Cannot get devices from remote node. Return: " << errorString(result) << std::endl;
            log_error("Error discovering devices from remote node. Return: {}", result);
        }
        return result;
    }

    for (i = 0; i < numItems; i++)
    {
        entityIds.push_back(entities[i]);
    }

    return DCGM_ST_OK;
}

/********************************************************************************/
std::string Query::HelperFormatClock(dcgmClockSet_v1 clock)
{
    std::stringstream ss;

    ss << clock.memClock;
    ss << ",";
    ss << clock.smClock;

    return ss.str();
}

/********************************************************************************/
dcgmReturn_t Query::HelperValidInput(std::string const &attributes)
{
    char matches[] = "aptcw";

    // Check for valid input
    if (attributes.length() > strlen(matches))
    {
        std::cout
            << "Error: Invalid input. Please include only one of each valid tag.\n Example:./dcgmi discovery --gpuid 1 -i apt\n";
        log_error("Error parsing for attributes. Invalid input detected: {}", attributes);
        return DCGM_ST_BADPARAM;
    }

    bool hasBeenSeen[5] = { false };
    unsigned int count  = 0;
    for (unsigned int j = 0; j < attributes.length(); j++)
    {
        for (unsigned int i = 0; i < strlen(matches); i++)
        {
            if (attributes.at(j) == matches[i])
            {
                if (hasBeenSeen[i])
                {
                    std::cout
                        << "Error: Invalid input. Please include only one of each tag.\n Example:./dcgmi discovery --gpuid 1 -i apt\n";
                    log_error("Error parsing for attributes. Invalid input detected: {}", attributes);
                    return DCGM_ST_BADPARAM;
                }
                else
                {
                    hasBeenSeen[i] = true;
                    count++;
                }
            }
        }
    }

    if (count != attributes.length())
    {
        std::cout
            << "Invalid input. Please include only valid tags.\n Example:./dcgmi discovery --gpuid 1 -i a \n Type ./dcgmi discovery -h for more help.\n";
        log_error("Error parsing for attributes. Invalid input detected: {}", attributes);
        return DCGM_ST_BADPARAM;
    }

    return DCGM_ST_OK;
}

/********************************************************************************/
std::string HelperBuildCpuListFromRanges(std::vector<std::pair<uint32_t, uint32_t>> ranges)
{
    std::string coreMap;
    for (auto range : ranges)
    {
        if (coreMap.empty())
        {
            coreMap = fmt::format("Cores: {}-{}", range.first, range.second);
        }
        else
        {
            coreMap = fmt::format("{},{}-{}", coreMap, range.first, range.second);
        }
    }
    return coreMap;
}

/********************************************************************************/
static bool getBit(uint8_t *bitmask, uint32_t bit)
{
    uint8_t relativeBitPos = bit % 8;
    uint8_t *relativeMask  = bitmask + (bit / 8);
    return 0 != ((*relativeMask) & (1 << relativeBitPos));
}

std::vector<std::pair<uint32_t, uint32_t>> HelperGetCpuRangesFromBitmask(uint64_t *bitmask, uint32_t numBits)
{
    const int SENTINEL = -1;
    int currRangeFirst = SENTINEL;
    int currRangeLast  = SENTINEL;
    bool currentBit    = false;
    std::vector<std::pair<uint32_t, uint32_t>> ranges {};
    for (uint32_t bitIndex = 0; bitIndex < numBits; ++bitIndex)
    {
        currentBit = getBit((uint8_t *)bitmask, bitIndex);

        if (currRangeFirst == SENTINEL && currentBit == true)
        {
            // found the beginning of a range
            currRangeFirst = static_cast<int>(bitIndex);
        }
        else if (currRangeFirst != SENTINEL && currentBit == false)
        {
            // found the end of a range
            currRangeLast = static_cast<int>(bitIndex - 1);
        }

        if (currRangeFirst != SENTINEL && bitIndex == numBits - 1)
        {
            // edge case, we aren't going to find an end
            currRangeLast = static_cast<int>(bitIndex);
        }
        // we don't need to track first==sentinel, currentBit==false because
        // that means the range hasn't started yet
        // we don't need to track first!=sentinel, currentBit==true because
        // that means the range is continuing but hasn't ended yet

        if (currRangeFirst != SENTINEL && currRangeLast != SENTINEL)
        {
            // we have a complete range
            ranges.emplace_back(currRangeFirst, currRangeLast);
            currRangeFirst = SENTINEL;
            currRangeLast  = SENTINEL;
        }
    }
    return ranges;
}

/*****************************************************************************
 *****************************************************************************
 *Query Device Info Invoker
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
QueryDeviceInfo::QueryDeviceInfo(std::string hostname,
                                 unsigned int device,
                                 std::string attributes,
                                 DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
    , queryObj(dcgmOps)
    , deviceNum(device)
    , attributes(std::move(attributes))
{
    m_hostName = std::move(hostname);
}

/*****************************************************************************/
dcgmReturn_t QueryDeviceInfo::DoExecuteConnected()
{
    return queryObj.DisplayDeviceInfo(m_dcgmHandle, deviceNum, attributes);
}

/*****************************************************************************
 *****************************************************************************
 *Query CPU Info Invoker
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
QueryCpuInfo::QueryCpuInfo(std::string hostname,
                           unsigned int cpu,
                           std::string attributes,
                           DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
    , queryObj(dcgmOps)
    , cpuNum(cpu)
    , attributes(std::move(attributes))
{
    m_hostName = std::move(hostname);
}

/*****************************************************************************/
dcgmReturn_t QueryCpuInfo::DoExecuteConnected()
{
    return queryObj.DisplayCpuInfo(m_dcgmHandle, cpuNum, attributes);
}

/*****************************************************************************
 *****************************************************************************
 *Query Group Info Invoker
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
QueryGroupInfo::QueryGroupInfo(std::string hostname,
                               unsigned int group,
                               std::string attributes,
                               bool verbose,
                               DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
    , queryObj(dcgmOps)
    , groupNum(group)
    , attributes(std::move(attributes))
    , verbose(verbose)
{
    m_hostName = std::move(hostname);
}

/*****************************************************************************/
dcgmReturn_t QueryGroupInfo::DoExecuteConnected()
{
    return queryObj.DisplayGroupInfo(m_dcgmHandle, groupNum, attributes, verbose);
}


/*****************************************************************************
 *****************************************************************************
 * Query Device List
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
QueryDeviceList::QueryDeviceList(std::string hostname, bool showAll, DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
    , queryObj(dcgmOps)
    , m_showAll(showAll)
{
    m_hostName = std::move(hostname);
}

/*****************************************************************************/
dcgmReturn_t QueryDeviceList::DoExecuteConnected()
{
    return queryObj.DisplayDiscoveredDevices(m_dcgmHandle, m_showAll);
}

/*****************************************************************************
 *****************************************************************************
 * Query Hierarchy Info
 *****************************************************************************
 *****************************************************************************/

/*****************************************************************************/
QueryHierarchyInfo::QueryHierarchyInfo(std::string hostname, DcgmNs::DcgmOpsAnyRef dcgmOps)
    : Command(dcgmOps)
    , m_queryObj(dcgmOps)
{
    m_hostName = std::move(hostname);
}

/*****************************************************************************/
dcgmReturn_t QueryHierarchyInfo::DoExecuteConnected()
{
    return m_queryObj.DisplayHierarchyInfo(m_dcgmHandle);
}

std::string FormatMigHierarchy(dcgmMigHierarchy_v2 &hierarchy)
{
    DcgmiOutputTree outTree(20, 70);
    DcgmiOutput &out = outTree;

    out.setOption(DCGMI_OUTPUT_OPTIONS_SEPARATE_SECTIONS, true);

    DcgmNs::TopologicalSort(hierarchy);

    out.addHeader("Instance Hierarchy");

    std::set<unsigned int> printedGpus;
    std::string gpuId;
    std::string instanceId;

    for (unsigned int i = 0; i < hierarchy.count; i++)
    {
        auto const &entity   = hierarchy.entityList[i];
        const auto &entityId = entity.entity.entityId;
        switch (entity.entity.entityGroupId)
        {
            case DCGM_FE_GPU_I:
            {
                // Display the GPU the first time we see it
                if (printedGpus.insert(entity.parent.entityId).second == true)
                {
                    gpuId      = "GPU " + std::to_string(entity.info.nvmlGpuIndex);
                    out[gpuId] = "GPU " + std::string(entity.info.gpuUuid)
                                 + " (EntityID: " + std::to_string(entity.parent.entityId) + ")";
                }

                // Display the Instance
                instanceId             = "I " + std::to_string(entity.info.nvmlGpuIndex) + "/"
                                         + std::to_string(entity.info.nvmlInstanceId);
                out[gpuId][instanceId] = "GPU Instance (EntityID: " + std::to_string(entityId) + ")";
                break;
            }
            case DCGM_FE_GPU_CI:
            {
                const std::string computeInstanceId = "CI " + std::to_string(entity.info.nvmlGpuIndex) + "/"
                                                      + std::to_string(entity.info.nvmlInstanceId) + "/"
                                                      + std::to_string(entity.info.nvmlComputeInstanceId);
                out[gpuId][instanceId][computeInstanceId]
                    = "Compute Instance (EntityID: " + std::to_string(entityId) + ")";
                break;
            }
            default:
                // Should never get here
                DCGM_LOG_ERROR << "Incorrect entity group " << entity.entity.entityGroupId
                               << " detected when displaying hierarchy";
                break;
        }
    }

    return out.str();
}

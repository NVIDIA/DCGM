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
#pragma once

#include "DcgmGroupEntityPairHelpers.h"
#include "DcgmUtilities.h"
#include "MigIdParser.hpp"

#include <DcgmOpsAnyRef.hpp>
#include <dcgm_structs.h>

#include <functional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace DcgmNs
{

using EntityMap = std::unordered_map<DcgmNs::ParseResult, dcgmGroupEntityPair_t>;

/** Substring shared by oversize parse errors; used to map them to DCGM_ST_MAX_LIMIT. */
inline constexpr std::string_view TooManyEntitiesMessageFragment = "too many entities";

namespace EntityPrefixes
{
    constexpr std::array GpuPrefixes { "gpu:", "g:" };

    constexpr std::array CpuPrefixes { "cpu:", "core:" };

    constexpr std::array MigPrefixes { "instance:", "i:", "compute_instance:", "c:" };

    constexpr std::array SwitchNetworkPrefixes { "nvswitch:", "n:", "cx:" };

    constexpr std::array VGpuPrefixes { "vgpu:", "v:" };

    constexpr std::array LinkPrefixes { "link:", "l:" };

    constexpr bool IsNonGpuPrefix(std::string_view token)
    {
        for (auto const &prefix : CpuPrefixes)
        {
            if (token.starts_with(prefix))
                return true;
        }
        for (auto const &prefix : MigPrefixes)
        {
            if (token.starts_with(prefix))
                return true;
        }
        for (auto const &prefix : SwitchNetworkPrefixes)
        {
            if (token.starts_with(prefix))
                return true;
        }
        for (auto const &prefix : VGpuPrefixes)
        {
            if (token.starts_with(prefix))
                return true;
        }
        for (auto const &prefix : LinkPrefixes)
        {
            if (token.starts_with(prefix))
                return true;
        }
        return false;
    }
} //namespace EntityPrefixes


EntityMap &operator<<(EntityMap &entityMap, dcgmMigHierarchyInfo_v2 const &info);

/**
 * This function acquires list of valid Entity Ids for GPUs and MIG instances from a hostengine and tries to
 * parse the provided string with entities list validating that every entity is known to the hostengine.
 * @param dcgmHandle A handle to a live connection to the hostengine
 * @param ids Comma separated list of entity ids
 * @param dcgmOps DCGM API adapter used to query hostengine state
 * @return Tuple of two things: <br>
 *          1) vector of validated entities <br>
 *          2) a comma separated list of unrecognized entities.
 */
[[nodiscard]] std::tuple<std::vector<dcgmGroupEntityPair_t>, std::string> TryParseEntityList(dcgmHandle_t dcgmHandle,
                                                                                             std::string const &ids,
                                                                                             DcgmOpsAnyRef dcgmOps);

/**
 * This function acquires list of valid Entity Ids for GPUs and MIG instances from a hostengine and tries to
 * parse the provided string with entities list validating that every entity is known to the hostengine.
 * @param entities Entity map contains system GPU information.
 * @param ids Comma separated list of entity ids
 * @return Tuple of two things: <br>
 *          1) vector of validated entities <br>
 *          2) a comma separated list of unrecognized entities.
 */
[[nodiscard]] std::tuple<std::vector<dcgmGroupEntityPair_t>, std::string> TryParseEntityList(EntityMap entities,
                                                                                             std::string const &ids);

namespace detail
{
    /**
     * @brief Result type for the `HandleWildcard()` function
     * @see `HandleWildcard()` for details about each value meaning.
     */
    enum class HandleWildcardResult
    {
        Handled,   /*!< Wildcards were found */
        Unhandled, /*!< No Wildcards were found */
        Error,     /*!< Error during parsing */
    };

    using EntityGroupContainer = std::unordered_set<dcgmGroupEntityPair_t>;

    /**
     * @brief Handles cases if \a value has wildcards in one of its fields.
     *
     * @param[in]   value       Parsed Entity
     * @param[in]   entities    Entities that will be used to satisfy wildcards
     * @param[out]  result      Final list of entity pairs after the wildcards are unrolled
     * @return \c `HandleWildcardResult::Handled` - if wildcards were found and the \a result was updated
     * @return \c `HandleWildcardResult::Unhandled` - no wildcards were found and the \a result was unchanged
     * @return \c `HandleWildcardResult::Error` - an error happened in the process. The state of the \a result is
     *                                            undefined
     */
    HandleWildcardResult HandleWildcard(ParseResult const &value,
                                        EntityMap const &entities,
                                        EntityGroupContainer &result);
} //namespace detail

/**
 * Fills in a lookup table from input
 * @param migHierarchy GPU instance hierachy.
 * @param gpuIdUuids GPU ID and UUID pairs in this system.
 * @return A map from ParseResult to entity pairs.
 * @note This function writes to stdout in case of errors
 */
[[nodiscard]] EntityMap PopulateEntitiesMap(dcgmMigHierarchy_v2 const &migHierarchy,
                                            std::vector<std::pair<unsigned, std::string>> const &gpuIdUuids);

/**
 * Parameterized cardinality limits for entity-list range expansion.
 *
 * Defaults align with DCGM_GROUP_MAX_ENTITIES_V2 (1024) so parse fail-fast
 * matches group and diagnostic buffer contracts.
 */
struct EntityListParseLimits
{
    std::size_t maxRangeExpansion { DCGM_GROUP_MAX_ENTITIES_V2 };
    std::size_t maxLinkProduct { DCGM_GROUP_MAX_ENTITIES_V2 };
    std::size_t maxTotalEntities { DCGM_GROUP_MAX_ENTITIES_V2 };
};

/**
 * Callable that returns the CPU entity IDs a `cpu:*` wildcard expands to.
 */
using CpuIdsProvider = std::function<std::vector<dcgm_field_eid_t>()>;

/**
 * Query the hostengine for the CPU entities it manages.
 *
 * @param[in] dcgmHandle    A handle to a live connection to the hostengine
 * @param[in] dcgmOps       DCGM API adapter used to query hostengine state
 * @return CPU entity IDs on success, or the dcgmReturn_t reported by dcgmGetEntityGroupEntities.
 */
[[nodiscard]] DcgmResult<std::vector<dcgm_field_eid_t>> GetCpuEntityIds(dcgmHandle_t dcgmHandle, DcgmOpsAnyRef dcgmOps);

/**
 * Parse entity list string to entity group vector.
 *
 * @param[in] entityList        Entity list
 * @param[out] entityGroups     Parsed results
 * @param[in] limits            Expansion budgets (defaults: group-aligned 1024)
 * @param[in] cpuIdsProvider    Source of CPU IDs for `cpu:*`. When empty, the local system is inspected directly.
 * @return A string to indicate error message.
 */
std::string EntityListParser(std::string const &entityList,
                             std::vector<dcgmGroupEntityPair_t> &entityGroups,
                             EntityListParseLimits const &limits  = {},
                             CpuIdsProvider const &cpuIdsProvider = {});

/**
 * Parse entity list string to entity group vector. This function will use dcgmHandle to get the system current known
 * GPU and MIG instances.
 *
 * @param[in] dcgmHandle       A handle to a live connection to the hostengine
 * @param[in] entityList        Entity list
 * @param[out] entityGroups     Parsed results
 * @param[in] dcgmOps           DCGM API adapter used to query hostengine state
 * @return Empty string on success; otherwise, a non-empty descriptive error string.
 */
std::string EntityListWithMigAndUuidParser(dcgmHandle_t dcgmHandle,
                                           std::string const &entityList,
                                           std::vector<dcgmGroupEntityPair_t> &entityGroups,
                                           DcgmOpsAnyRef dcgmOps);

/**
 * Parse entity-id text and return the GPU entity IDs present in the result.
 *
 * GPU ids are reported in first-seen order with duplicates removed. Oversize
 * input is rejected against the parse budget before this unique-ing.
 *
 * @param[in] migHierarchy  MIG hierarchy used to resolve MIG / UUID tokens
 * @param[in] gpuIdUuids    GPU id/UUID pairs used to resolve GPU tokens
 * @param[in] entityIds     Entity-id selector string
 * @return GPU ids on success, or a dcgmReturn_t on parse failure (including oversize).
 */
DcgmResult<std::vector<std::uint32_t>> ParseEntityIdsAndFilterGpu(
    dcgmMigHierarchy_v2 const &migHierarchy,
    std::vector<std::pair<unsigned, std::string>> const &gpuIdUuids,
    std::string_view entityIds);


/**
 * Parse number of entities string for the number of GPUs.
 *
 * @param[in] expectedNumEntities supported string format "gpu:N"
 * @param[out] gpuCount the number of GPUs parsed from the string
 * @return A string with error message if any.
 */
std::string ParseExpectedNumEntitiesForGpus(std::string const &expectedNumEntities, unsigned int &gpuCount);

void TopologicalSort(dcgmMigHierarchy_v2 &hierarchy);

/** dcgmi diag default for `-i` when the user does not specify `--entity-id`. */
inline constexpr std::string_view c_defaultDiagEntityIds = "*,cpu:*";

/**
 * True when @p entityIds is empty or the dcgmi default wildcard (no explicit `-i`).
 *
 * The CLI always copies the TCLAP default `*,cpu:*` into run-diag requests even
 * when the user did not pass `-i`. Treat that sentinel as "no entity selection"
 * for ConnectX dispatch and nic_eud validation.
 */
[[nodiscard]] inline bool IsDefaultDiagEntitySelection(std::string_view entityIds) noexcept
{
    return entityIds.empty() || entityIds == c_defaultDiagEntityIds;
}

} //namespace DcgmNs

/**
 * Format entity group as string.
 * @note This function must be the same namespace as dcgm_field_entity_group_t.
 * @param entityGroup Entity group.
 * @return Entity group string.
 */
fmt::string_view format_as(dcgm_field_entity_group_t entityGroup);

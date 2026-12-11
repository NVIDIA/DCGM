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

#include "EntityListHelpers.h"

#include "CpuHelpers.h"
#include "DcgmGroupEntityPairHelpers.h"
#include "DcgmLogging.h"
#include "DcgmStringHelpers.h"

#include <DcgmOpsAnyRef.hpp>
#include <dcgm_agent.h>
#include <dcgm_structs.h>

#include <fmt/core.h>
#include <fmt/format.h>
#include <fmt/ostream.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <tuple>
#include <unordered_set>

using namespace DcgmNs;

namespace
{
constexpr char const *kTooManyEntitiesInContextFmt = "Error: {} in {}";

bool AllDigits(std::string const &str)
{
    if (str.empty())
    {
        return false;
    }

    for (auto const c : str)
    {
        if (!isdigit(c))
        {
            return false;
        }
    }
    return true;
}

/**
 * Parses a single link component (deviceId or linkIndex) from either a plain
 * decimal string "N" or a brace-enclosed range "{N-M}".
 *
 * @param[in]  part           The component string to parse (e.g. "3" or "{0-5}")
 * @param[in]  componentName  Human-readable name used in error messages (e.g. "gpuId")
 * @param[in]  fullSpec       The full original entity spec, used in error messages for context
 * @param[out] out            Parsed value(s) are appended here on success
 * @return An empty string on success, or a non-empty error message on failure
 */
std::string ParseLinkComponent(std::string const &part,
                               std::string const &componentName,
                               std::string const &fullSpec,
                               std::vector<unsigned int> &out,
                               std::size_t maxCount)
{
    if (!part.empty() && part.front() == '{')
    {
        size_t close = part.find('}');
        if (close == std::string::npos)
        {
            return fmt::format("Error: malformed range (no closing '}}') in {} {}: {}", fullSpec, componentName, part);
        }
        if (close != part.size() - 1)
        {
            return fmt::format("Error: unexpected characters after '}}' in {} {}: {}", fullSpec, componentName, part);
        }
        if (auto const ret = ParseRangeString(part.substr(1, close - 1), out, maxCount); ret != DCGM_ST_OK)
        {
            if (ret == DCGM_ST_MAX_LIMIT)
            {
                return fmt::format(
                    "Error: {} in {} {}: {}", TooManyEntitiesMessageFragment, fullSpec, componentName, part);
            }
            return fmt::format("Error: invalid range in {} {}: {}", fullSpec, componentName, part);
        }
    }
    else if (AllDigits(part))
    {
        unsigned int val = 0;
        auto [_, ec]     = std::from_chars(part.data(), part.data() + part.size(), val);
        if (ec != std::errc {})
        {
            return fmt::format("Error: value out of range in {} {}: {}", fullSpec, componentName, part);
        }
        if (out.size() >= maxCount)
        {
            return fmt::format("Error: {} in {} {}: {}", TooManyEntitiesMessageFragment, fullSpec, componentName, part);
        }
        out.push_back(val);
    }
    else
    {
        return fmt::format("Error: invalid {} {} (expected digits or {{N-M}}): {}", fullSpec, componentName, part);
    }
    return {};
}

/**
 * Shared implementation for "gpu_link" and "switch_link" entity parsing.
 *
 * Parses "<deviceId>:<linkIndex>" from @p remainder (the text after the first colon in the
 * original entity spec), validates that both components fit their field widths, then
 * appends one dcgmGroupEntityPair_t per (deviceId, linkIndex) combination to @p entityGroups.
 *
 * @param[in]  remainder     Text after "gpu_link:" / "switch_link:", e.g. "0:5" or "{0-1}:{0-3}".
 * @param[in]  fullSpec      Full original entity spec (e.g. "gpu_link:0:5") — used in errors.
 * @param[in]  keyword       Human-readable keyword for error messages ("gpu_link" or "switch_link").
 * @param[in]  deviceIdName  Human-readable component name ("gpuId" or "switchId").
 * @param[in]  linkType      DCGM_FE_GPU or DCGM_FE_SWITCH — written into dcgm_link_t.parsed.type.
 * @param[out] entityGroups  Parsed entities are appended here on success.
 * @return An empty string on success, or a non-empty error message on failure.
 */
std::string ParseDeviceLink(std::string const &remainder,
                            std::string const &fullSpec,
                            std::string const &keyword,
                            std::string const &deviceIdName,
                            dcgm_field_entity_group_t linkType,
                            std::vector<dcgmGroupEntityPair_t> &entityGroups,
                            EntityListParseLimits const &limits)
{
    size_t sep = remainder.find(':');
    if (sep == std::string::npos)
    {
        log_error("Error: {} requires {}:<{}>:<linkIndex>, got: {}", keyword, keyword, deviceIdName, fullSpec);
        return fmt::format(
            "Error: invalid {} format: {}, expected {}:<{}>:<linkIndex> where each component is N or {{{{N-M}}}}",
            keyword,
            fullSpec,
            keyword,
            deviceIdName);
    }

    std::string devPart = remainder.substr(0, sep);
    std::string lnkPart = remainder.substr(sep + 1);

    std::size_t const remaining
        = (entityGroups.size() >= limits.maxTotalEntities) ? 0 : (limits.maxTotalEntities - entityGroups.size());
    std::size_t const componentBudget = std::min(limits.maxRangeExpansion, remaining);

    std::vector<unsigned int> deviceIds, linkIndices;
    if (auto err = ParseLinkComponent(devPart, deviceIdName, fullSpec, deviceIds, componentBudget); !err.empty())
    {
        log_error(err);
        return err;
    }
    if (auto err = ParseLinkComponent(lnkPart, "linkIndex", fullSpec, linkIndices, componentBudget); !err.empty())
    {
        log_error(err);
        return err;
    }

    // Validate all values before writing anything, to avoid
    // leaving entityGroups in a partially-populated state on error.
    for (auto const devIdVal : deviceIds)
    {
        if (devIdVal > std::numeric_limits<uint8_t>::max())
        {
            log_error("Error: {} out of range in: {}", deviceIdName, fullSpec);
            return fmt::format("Error: values out of range in: {}", fullSpec);
        }
    }
    for (auto const linkIdxVal : linkIndices)
    {
        if (linkIdxVal > std::numeric_limits<uint16_t>::max())
        {
            log_error("Error: linkIndex out of range in: {}", fullSpec);
            return fmt::format("Error: values out of range in: {}", fullSpec);
        }
    }

    std::uint64_t const product
        = static_cast<std::uint64_t>(deviceIds.size()) * static_cast<std::uint64_t>(linkIndices.size());
    std::size_t const productLimit = std::min(limits.maxLinkProduct, remaining);
    if (product > productLimit)
    {
        std::string err = fmt::format("Error: {} from {} in: {}", TooManyEntitiesMessageFragment, keyword, fullSpec);
        log_error(err);
        return err;
    }

    for (auto const devIdVal : deviceIds)
    {
        for (auto const linkIdxVal : linkIndices)
        {
            dcgm_link_t link {};
            link.parsed.type  = linkType;
            link.parsed.gpuId = static_cast<uint8_t>(devIdVal); // gpuId and switchId are the same union field
            link.parsed.index = static_cast<uint16_t>(linkIdxVal);
            entityGroups.push_back({ DCGM_FE_LINK, link.raw });
        }
    }
    return {};
}

/**
 * Parses a decimal or hex ("0x"/"0X" prefix) entity id into a dcgm_field_eid_t.
 * Rejects malformed input and values outside [0, UINT32_MAX].
 */
std::optional<dcgm_field_eid_t> ParseIntegerEntityId(std::string_view s)
{
    if (s.empty())
    {
        return std::nullopt;
    }

    unsigned long parsed   = 0;
    char const *const data = s.data();
    auto const *const end  = data + s.size();

    constexpr size_t c_hexPrefixLen = 2; // length of "0x" / "0X"
    bool const isHex                = s.size() >= c_hexPrefixLen && s[0] == '0' && (s[1] == 'x' || s[1] == 'X');

    // from_chars does not accept the "0x" prefix — skip it for hex literals.
    auto const result = std::from_chars(isHex ? data + c_hexPrefixLen : data, end, parsed, isHex ? 16 : 10);

    if (result.ec != std::errc {} || result.ptr != end)
    {
        return std::nullopt;
    }

    if (parsed > std::numeric_limits<dcgm_field_eid_t>::max())
    {
        return std::nullopt;
    }

    return static_cast<dcgm_field_eid_t>(parsed);
}

} //namespace

namespace DcgmNs
{

struct EntityMapTypedSentinel
{};

template <typename T>
struct EntityMapTypedIterator
{
    using iterator_category = std::forward_iterator_tag;
    using value_type        = T;
    using difference_type   = std::ptrdiff_t;
    using pointer           = T *;
    using reference         = T &;

    EntityMapTypedIterator() = default;

    explicit EntityMapTypedIterator(EntityMap const &map)
    {
        m_it  = cbegin(map);
        m_end = cend(map);

        while (m_it != m_end && !std::holds_alternative<T>(m_it->first))
        {
            ++m_it;
        }
    }

    auto const &operator*() const noexcept
    {
        return *m_it;
    }

    auto const *operator->() const noexcept
    {
        return m_it.operator->();
    }

    bool operator==(EntityMapTypedSentinel const &) const
    {
        return m_it == m_end;
    }

    bool operator==(EntityMapTypedIterator const &other) const
    {
        return m_it == other.it;
    }

    template <typename Y>
    bool operator!=(Y const &other) const
    {
        return !(*this == other);
    }

    EntityMapTypedIterator &operator++()
    {
        if (m_it != m_end)
        {
            do
            {
                ++m_it;
            } while (m_it != m_end && !std::holds_alternative<T>(m_it->first));
        }
        return *this;
    }

private:
    EntityMap::const_iterator m_it;
    EntityMap::const_iterator m_end;
};

template <typename T>
auto typed_begin(EntityMap const &map)
{
    return EntityMapTypedIterator<T> { map };
}

auto typed_end(EntityMap const &)
{
    return EntityMapTypedSentinel {};
}

EntityMap &operator<<(EntityMap &entityMap, dcgmMigHierarchyInfo_v2 const &info)
{
    auto const uuid = CutUuidPrefix(info.info.gpuUuid);
    switch (info.entity.entityGroupId)
    {
        case DCGM_FE_GPU_I:
            entityMap.insert_or_assign(ParsedGpuI { std::string { uuid }, info.info.nvmlInstanceId }, info.entity);
            entityMap.insert_or_assign(ParsedGpuI { std::to_string(info.info.nvmlGpuIndex), info.info.nvmlInstanceId },
                                       info.entity);

            /* We add GPUs with both UUID and index to the map as the 0/0/0 and UUID/0/0 are identical */
            entityMap.insert_or_assign(ParsedGpu { std::string { uuid } }, info.parent);
            entityMap.insert_or_assign(ParsedGpu { std::to_string(info.info.nvmlGpuIndex) }, info.parent);

            break;

        case DCGM_FE_GPU_CI:
            entityMap.insert_or_assign(
                ParsedGpuCi { std::string { uuid }, info.info.nvmlInstanceId, info.info.nvmlComputeInstanceId },
                info.entity);
            entityMap.insert_or_assign(ParsedGpuCi { std::to_string(info.info.nvmlGpuIndex),
                                                     info.info.nvmlInstanceId,
                                                     info.info.nvmlComputeInstanceId },
                                       info.entity);

            break;

        default:
            log_error("Unexpected entity group in the MIG hierarchy results. GroupId: {}", info.entity.entityGroupId);
            break;
    }

    return entityMap;
}

/**
 * Fills in a lookup table for entity ids for GPUs and MIG devices known to the hostengine.
 * @param dcgmHandle A handle associated with a live connection to the hostengine.
 * @param dcgmOps DCGM API adapter to use for all hostengine queries.
 * @return A map from ParseResult to entity pairs.
 * @note This function writes to stdout in case of errors.
 */
[[nodiscard]] static EntityMap PopulateEntitiesMap(dcgmHandle_t dcgmHandle, DcgmOpsAnyRef dcgmOps)
{
    using namespace DcgmNs;

    EntityMap entityMap;

    // Mig Hierarchy

    dcgmMigHierarchy_v2 migHierarchy {};
    migHierarchy.version = dcgmMigHierarchy_version2;

    auto ret = dcgmOps.dcgmGetGpuInstanceHierarchy(dcgmHandle, &migHierarchy);
    if (ret != DCGM_ST_OK)
    {
        DCGM_LOG_DEBUG << "Failed to collect MIG hierarchy information. "
                          "EntityIds associated with MIG devices will not be possible to specify. "
                       << "Result: " << ret << " " << errorString(ret);
    }
    else
    {
        for (size_t idx = 0; idx < migHierarchy.count; ++idx)
        {
            auto const &instance = migHierarchy.entityList[idx];
            entityMap << instance;
        }
    }

    // GPU entities

    std::array<dcgm_field_eid_t, DCGM_MAX_NUM_DEVICES> entities {};
    int numItems = DCGM_MAX_NUM_DEVICES;
    // Get only supported (active) devices from the CM
    constexpr unsigned int flags = DCGM_GEGE_FLAG_ONLY_SUPPORTED;

    ret = dcgmOps.dcgmGetEntityGroupEntities(dcgmHandle, DCGM_FE_GPU, entities.data(), &numItems, flags);
    if (ret != DCGM_ST_OK)
    {
        log_error("Unable to collect GPU entities. "
                  "EntityIds associated with GPUs may not be possible to specify. "
                  "Result: {}, {}",
                  ret,
                  errorString(ret));
    }
    else
    {
        for (size_t idx = 0; idx < (size_t)numItems; ++idx)
        {
            entityMap.insert_or_assign(ParsedGpu { std::to_string(entities[idx]) },
                                       dcgmGroupEntityPair_t { DCGM_FE_GPU, entities[idx] });

            dcgmDeviceAttributes_t deviceAttributes {};
            deviceAttributes.version = dcgmDeviceAttributes_version4;

            ret = dcgmOps.dcgmGetDeviceAttributes(dcgmHandle, entities[idx], &deviceAttributes);
            if (ret != DCGM_ST_OK)
            {
                log_error("Unable to collect GPU attributes for GpuId {}"
                          ". It may be impossible to specify GPU UUID as entity id. "
                          "Result: {}, {}",
                          entities[idx],
                          ret,
                          errorString(ret));
                continue;
            }

            auto const uuid = CutUuidPrefix(deviceAttributes.identifiers.uuid);
            entityMap.insert_or_assign(ParseInstanceId(uuid), dcgmGroupEntityPair_t { DCGM_FE_GPU, entities[idx] });
        }
    }

    return entityMap;
}

/**
 * Fills in a lookup table from input
 * @param migHierarchy GPU instance hierachy.
 * @param gpuIdUuids GPU ID and UUID pairs in this system.
 * @return A map from ParseResult to entity pairs.
 * @note This function writes to stdout in case of errors
 */
[[nodiscard]] EntityMap PopulateEntitiesMap(dcgmMigHierarchy_v2 const &migHierarchy,
                                            std::vector<std::pair<unsigned, std::string>> const &gpuIdUuids)
{
    using namespace DcgmNs;

    EntityMap entityMap;

    for (size_t idx = 0; idx < migHierarchy.count; ++idx)
    {
        auto const &instance = migHierarchy.entityList[idx];
        entityMap << instance;
    }

    for (size_t idx = 0; idx < gpuIdUuids.size(); ++idx)
    {
        entityMap.insert_or_assign(ParsedGpu { std::to_string(gpuIdUuids[idx].first) },
                                   dcgmGroupEntityPair_t { DCGM_FE_GPU, gpuIdUuids[idx].first });

        auto const uuid = CutUuidPrefix(gpuIdUuids[idx].second);
        entityMap.insert_or_assign(ParseInstanceId(uuid), dcgmGroupEntityPair_t { DCGM_FE_GPU, gpuIdUuids[idx].first });
    }

    return entityMap;
}

namespace detail
{
    HandleWildcardResult HandleWildcard(ParseResult const &value,
                                        EntityMap const &entities,
                                        EntityGroupContainer &result)
    {
        return std::visit(overloaded(
                              [&entities, &result](ParsedGpu const &val) {
                                  if (!val.gpuUuid.IsWildcarded())
                                  {
                                      return HandleWildcardResult::Unhandled;
                                  }
                                  for (auto it = typed_begin<ParsedGpu>(entities); it != typed_end(entities); ++it)
                                  {
                                      result.insert(it->second);
                                  }
                                  return HandleWildcardResult::Handled;
                              },
                              [&entities, &result](ParsedGpuI const &val) {
                                  if (!val.gpuUuid.IsWildcarded() && !val.instanceId.IsWildcarded())
                                  {
                                      return HandleWildcardResult::Unhandled;
                                  }
                                  for (auto it = typed_begin<ParsedGpuI>(entities); it != typed_end(entities); ++it)
                                  {
                                      auto const &entity = std::get<ParsedGpuI>(it->first);

                                      bool const isGpuMatched      = compare(entity.gpuUuid, val.gpuUuid);
                                      bool const isInstanceMatched = compare(entity.instanceId, val.instanceId);

                                      if (isGpuMatched && isInstanceMatched)
                                      {
                                          result.insert(it->second);
                                      }
                                  }
                                  return HandleWildcardResult::Handled;
                              },
                              [&entities, &result](ParsedGpuCi const &val) {
                                  if (!val.gpuUuid.IsWildcarded() && !val.instanceId.IsWildcarded()
                                      && !val.computeInstanceId.IsWildcarded())
                                  {
                                      return HandleWildcardResult::Unhandled;
                                  }
                                  for (auto it = typed_begin<ParsedGpuCi>(entities); it != typed_end(entities); ++it)
                                  {
                                      auto const &entity           = std::get<ParsedGpuCi>(it->first);
                                      bool const isGpuMatched      = compare(entity.gpuUuid, val.gpuUuid);
                                      bool const isInstanceMatched = compare(entity.instanceId, val.instanceId);
                                      bool const isCInstanceMatched
                                          = compare(entity.computeInstanceId, val.computeInstanceId);

                                      if (isGpuMatched && isInstanceMatched && isCInstanceMatched)
                                      {
                                          result.insert(it->second);
                                      }
                                  }
                                  return HandleWildcardResult::Handled;
                              },
                              [&](auto const &) { return HandleWildcardResult::Error; }),
                          value);
    }
} // namespace detail


[[nodiscard]] std::tuple<std::vector<dcgmGroupEntityPair_t>, std::string> TryParseEntityList(dcgmHandle_t dcgmHandle,
                                                                                             std::string const &ids,
                                                                                             DcgmOpsAnyRef dcgmOps)
{
    auto entities = DcgmNs::PopulateEntitiesMap(dcgmHandle, dcgmOps);
    return TryParseEntityList(std::move(entities), ids);
}

[[nodiscard]] std::tuple<std::vector<dcgmGroupEntityPair_t>, std::string> TryParseEntityList(EntityMap entities,
                                                                                             std::string const &ids)
{
    detail::EntityGroupContainer entityList;
    std::string rejectedIds;

    /*
     * Note (nkonyuchenko): entities will contain duplicates of GPUs as PopulateEntitiesMap adds GPUs with indices and
     * UUIDs as gpuUuid values. This is automatically handled by using EntityGroupContainer which is an unordered_set.
     */

    {
        auto tokens = Split(ids, ',');
        std::vector<std::string_view> rejectedTokens;
        rejectedTokens.reserve(tokens.size());

        for (auto const &token : tokens)
        {
            /// For wildcard cases, we need to understand which part is wildcarded.
            ///     *       - all GPUs
            ///     */*     - all MIG GPU instances
            ///     */*/*   - all Compute Instances
            ///     To add all possible entities, we will have to specify "*,*/*,*/*/*"
            ///     0/*     - all GPU instance on GPU 0
            ///     0/*/0   - all Compute Instances 0 on all GPU Instance on GPU 0

            auto parsedResult = ParseInstanceId(token);
            if (std::holds_alternative<ParsedUnknown>(parsedResult))
            {
                rejectedTokens.push_back(token);
                continue;
            }

            auto result = detail::HandleWildcard(parsedResult, entities, entityList);

            switch (result)
            {
                case detail::HandleWildcardResult::Error:
                {
                    DCGM_LOG_DEBUG << fmt::format("Unable to parse token {}", token);
                    rejectedTokens.push_back(token);
                }
                break;

                case detail::HandleWildcardResult::Unhandled:
                {
                    auto it = entities.find(parsedResult);
                    if (it == entities.end())
                    {
                        DCGM_LOG_DEBUG << "Specified entity ID is valid but unknown: " << token
                                       << ". ParsedResult: " << parsedResult;
                        rejectedTokens.push_back(token);
                        continue;
                    }

                    entityList.insert(it->second);
                }
                break;

                case detail::HandleWildcardResult::Handled:
                    continue;

                default:
                    DCGM_LOG_ERROR << "Unexpected value of HandleWildcardResult: " << static_cast<std::int32_t>(result);
            }
        }

        rejectedIds = Join(rejectedTokens, ",");
    }

    std::vector<dcgmGroupEntityPair_t> result;
    result.reserve(entityList.size());
    for (auto it = entityList.begin(); it != entityList.end();)
    {
        result.push_back(entityList.extract(it++).value());
    }

    /*
     * This is not a topological sort. Just for better output of the dcgmi group -l command
     */
    std::sort(begin(result), end(result), [](auto const &left, auto const &right) {
        return std::tie(left.entityGroupId, left.entityId) < std::tie(right.entityGroupId, right.entityId);
    });

    return std::make_tuple(std::move(result), std::move(rejectedIds));
}

DcgmResult<std::vector<dcgm_field_eid_t>> GetCpuEntityIds(dcgmHandle_t dcgmHandle, DcgmOpsAnyRef dcgmOps)
{
    std::array<dcgm_field_eid_t, DCGM_MAX_NUM_CPUS> entities {};
    int numItems = DCGM_MAX_NUM_CPUS;

    dcgmReturn_t ret = dcgmOps.dcgmGetEntityGroupEntities(dcgmHandle, DCGM_FE_CPU, entities.data(), &numItems, 0);
    if (ret != DCGM_ST_OK)
    {
        log_debug("Unable to collect CPU entities. Result: {}, {}", ret, errorString(ret));
        return std::unexpected(ret);
    }

    return std::vector<dcgm_field_eid_t>(entities.begin(), entities.begin() + numItems);
}

std::string EntityListParser(std::string const &entityList,
                             std::vector<dcgmGroupEntityPair_t> &entityGroups,
                             EntityListParseLimits const &limits,
                             CpuIdsProvider const &cpuIdsProvider)
{
    std::stringstream ss(entityList);
    dcgmGroupEntityPair_t insertElem;
    std::string entityIdStr;
    std::vector<std::string> tokens;
    std::string const delimStr = ",";

    auto remainingCapacity = [&]() -> std::size_t {
        if (entityGroups.size() >= limits.maxTotalEntities)
        {
            return 0;
        }
        return limits.maxTotalEntities - entityGroups.size();
    };

    auto rejectTooMany = [&](std::string const &context) -> std::string {
        return fmt::format(kTooManyEntitiesInContextFmt, TooManyEntitiesMessageFragment, context);
    };

    /* This is expecting input to be strings like:
       "0,1,2" or
       "gpu:0,nvswitch:3,2" (gpu 0, nvswitch 3, gpu 2) */
    dcgmTokenizeString(entityList, delimStr, tokens);

    for (size_t i = 0; i < tokens.size(); ++i)
    {
        entityIdStr = tokens[i];
        if (entityIdStr.empty())
        {
            std::string err
                = fmt::format("Error: Comma without a value detected at token {} of input {}", i + 1, entityList);
            log_error(err);
            return err;
        }

        insertElem.entityGroupId = DCGM_FE_GPU;

        size_t colonPos = entityIdStr.find_first_of(":");
        if (colonPos != std::string::npos)
        {
            std::string lowered = entityIdStr.substr(0, colonPos);
            std::transform(
                lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
            switch (lowered.at(0))
            {
                case 'g':
                {
                    if (lowered == "gpu_link")
                    {
                        auto err = ParseDeviceLink(entityIdStr.substr(colonPos + 1),
                                                   entityIdStr,
                                                   "gpu_link",
                                                   "gpuId",
                                                   DCGM_FE_GPU,
                                                   entityGroups,
                                                   limits);
                        if (!err.empty())
                        {
                            return err;
                        }
                        continue;
                    }
                    insertElem.entityGroupId = DCGM_FE_GPU;
                    break;
                }
                case 'n':
                    insertElem.entityGroupId = DCGM_FE_SWITCH;
                    break;
                case 's':
                {
                    if (lowered == "switch_link")
                    {
                        auto err = ParseDeviceLink(entityIdStr.substr(colonPos + 1),
                                                   entityIdStr,
                                                   "switch_link",
                                                   "switchId",
                                                   DCGM_FE_SWITCH,
                                                   entityGroups,
                                                   limits);
                        if (!err.empty())
                        {
                            return err;
                        }
                        continue;
                    }
                    std::string err = fmt::format("Error: invalid entity type: {}", entityIdStr);
                    log_error(err);
                    return err;
                }
                case 'v':
                    insertElem.entityGroupId = DCGM_FE_VGPU;
                    break;
                case 'i':
                    insertElem.entityGroupId = DCGM_FE_GPU_I;
                    break;
                case 'c':
                {
                    static std::string const CPU("cpu");
                    static std::string const CORE("core");
                    static std::string const CX("cx");

                    if (lowered == CPU)
                    {
                        insertElem.entityGroupId = DCGM_FE_CPU;
                    }
                    else if (lowered == CORE)
                    {
                        insertElem.entityGroupId = DCGM_FE_CPU_CORE;
                    }
                    else if (lowered == CX)
                    {
                        insertElem.entityGroupId = DCGM_FE_CONNECTX;
                    }
                    else
                    {
                        insertElem.entityGroupId = DCGM_FE_GPU_CI;
                    }
                    break;
                }
                case 'l':
                    insertElem.entityGroupId = DCGM_FE_LINK;
                    break;

                default:
                    std::string err = fmt::format("Error: invalid entity type: {}", entityIdStr);
                    log_error(err);
                    return err;
            }

            entityIdStr = entityIdStr.substr(colonPos + 1);
        }

        if (entityIdStr.empty())
        {
            std::string err = fmt::format("Error: empty entityId detected in {}", entityIdStr);
            log_error(err);
            return err;
        }

        if (entityIdStr.at(0) == '{')
        {
            if (insertElem.entityGroupId == DCGM_FE_LINK)
            {
                std::string err
                    = fmt::format("Error: range syntax {{N-M}} is not supported for link entity IDs. "
                                  "Use link:<decimal raw id>, or gpu_link:<gpuId>:<linkIndex> for per-device links.");
                log_error(err);
                return err;
            }

            size_t closeBracket = entityIdStr.find('}');

            if (closeBracket == std::string::npos)
            {
                std::string err = fmt::format("A malformed range with no close bracket was specified: {}", entityIdStr);
                log_error(err);
                return err;
            }

            std::size_t const rangeBudget = std::min(limits.maxRangeExpansion, remainingCapacity());
            std::vector<unsigned int> entityIds;
            dcgmReturn_t ret
                = DcgmNs::ParseRangeString(entityIdStr.substr(1, closeBracket - 1), entityIds, rangeBudget);
            if (ret == DCGM_ST_MAX_LIMIT)
            {
                std::string err = rejectTooMany(entityIdStr);
                log_error(err);
                return err;
            }
            if (ret != DCGM_ST_OK)
            {
                std::string err = fmt::format("A malformed range was specified: {}", entityIdStr);
                log_error(err);
                return err;
            }

            for (auto const &entityId : entityIds)
            {
                insertElem.entityId = entityId;
                entityGroups.push_back(insertElem);
            }
        }
        else if (entityIdStr == "*")
        {
            if (insertElem.entityGroupId != DCGM_FE_CPU)
            {
                std::string err = fmt::format("Entity type: [{}] does not support wildcard.", insertElem.entityGroupId);
                log_error(err);
                return err;
            }

            std::vector<dcgm_field_eid_t> cpuIds;
            if (cpuIdsProvider)
            {
                cpuIds = cpuIdsProvider();
            }
            else
            {
                CpuHelpers cpuHelpers;

                if (cpuHelpers.GetVendor() != CpuHelpers::GetNvidiaVendorName() && !CpuHelpers::SupportNonNvidiaCpu())
                {
                    continue;
                }

                cpuIds = cpuHelpers.GetCpuIds();
            }

            if (cpuIds.size() > remainingCapacity())
            {
                std::string err = rejectTooMany(entityIdStr);
                log_error(err);
                return err;
            }

            for (unsigned int cpuId : cpuIds)
            {
                insertElem.entityId = cpuId;
                entityGroups.push_back(insertElem);
            }
        }
        else
        {
            // Unified numeric-id path for all entity groups (GPU, SWITCH, LINK, CPU core, ...).
            // Accepts decimal and hex (0x/0X prefix). Stricter than AllDigits + std::stol:
            // enforces dcgm_field_eid_t (uint32_t) range, which matters for packed DCGM_FE_LINK ids.
            if (auto const eid = ParseIntegerEntityId(entityIdStr); eid.has_value())
            {
                if (remainingCapacity() == 0)
                {
                    std::string err = rejectTooMany(entityIdStr);
                    log_error(err);
                    return err;
                }
                insertElem.entityId = *eid;
                entityGroups.push_back(insertElem);
            }
            else
            {
                std::string err = fmt::format("Error: Expected numerical entityId instead of {}", entityIdStr);
                log_error(err);
                return err;
            }
        }
    }
    return "";
}

std::string ParseExpectedNumEntitiesForGpus(std::string const &expectedNumEntities, unsigned int &gpuCount)
{
    gpuCount = 0;
    if (expectedNumEntities.empty())
    {
        return "";
    }

    std::string gpuCountStr;
    size_t colonPos = expectedNumEntities.find_first_of(":");
    if (colonPos != std::string::npos)
    {
        std::string loweredStr = expectedNumEntities.substr(0, colonPos);
        std::transform(
            loweredStr.begin(), loweredStr.end(), loweredStr.begin(), [](unsigned char c) { return std::tolower(c); });

        if (!loweredStr.starts_with("gpu"))
        {
            std::string err = fmt::format("Parameter expectedNumEntities {} format incorrect, cannot be parsed.",
                                          expectedNumEntities);
            return err;
        }
        gpuCountStr = expectedNumEntities.substr(colonPos + 1);
    }
    if (!AllDigits(gpuCountStr))
    {
        std::string err
            = fmt::format("Parameter expectedNumEntities {} format incorrect, cannot be parsed.", expectedNumEntities);
        return err;
    }
    try
    {
        gpuCount = stol(gpuCountStr);
    }
    catch (const std::exception &e)
    {
        std::string err = fmt::format("Parameter expectedNumEntities {} format incorrect, cannot be parsed. Error: {}",
                                      expectedNumEntities,
                                      e.what());
        return err;
    }
    return "";
}

namespace
{
    std::string ParseEntityListWithEntities(std::string const &entityList,
                                            std::vector<dcgmGroupEntityPair_t> &entityGroups,
                                            EntityMap entities,
                                            EntityListParseLimits const &limits  = {},
                                            CpuIdsProvider const &cpuIdsProvider = {})
    {
        if (entityList.empty())
        {
            entityGroups.clear();
            return "";
        }

        auto [gpuEntities, rejectedIds] = DcgmNs::TryParseEntityList(std::move(entities), entityList);

        if (gpuEntities.size() > limits.maxTotalEntities)
        {
            std::string err = fmt::format(kTooManyEntitiesInContextFmt, TooManyEntitiesMessageFragment, entityList);
            log_error(err);
            return err;
        }

        EntityListParseLimits remainingLimits = limits;
        remainingLimits.maxTotalEntities      = limits.maxTotalEntities - gpuEntities.size();

        // Fallback to old method
        std::vector<dcgmGroupEntityPair_t> oldEntityList;

        /* Convert the string to a list of entities */
        auto err = DcgmNs::EntityListParser(rejectedIds, oldEntityList, remainingLimits, cpuIdsProvider);
        if (!err.empty())
        {
            return err;
        }

        std::move(begin(gpuEntities), end(gpuEntities), std::back_inserter(entityGroups));
        std::move(begin(oldEntityList), end(oldEntityList), std::back_inserter(entityGroups));
        return "";
    }
} // namespace

std::string EntityListWithMigAndUuidParser(dcgmHandle_t dcgmHandle,
                                           std::string const &entityList,
                                           std::vector<dcgmGroupEntityPair_t> &entityGroups,
                                           DcgmOpsAnyRef dcgmOps)
{
    if (entityList.empty())
    {
        entityGroups.clear();
        return "";
    }

    auto const cpuIdsProvider = [dcgmHandle, &dcgmOps]() {
        return GetCpuEntityIds(dcgmHandle, dcgmOps).value_or(std::vector<dcgm_field_eid_t> {});
    };
    return ParseEntityListWithEntities(
        entityList, entityGroups, PopulateEntitiesMap(dcgmHandle, dcgmOps), {}, cpuIdsProvider);
}

DcgmResult<std::vector<std::uint32_t>> ParseEntityIdsAndFilterGpu(
    dcgmMigHierarchy_v2 const &migHierarchy,
    std::vector<std::pair<unsigned, std::string>> const &gpuIdUuids,
    std::string_view entityIds)
{
    std::vector<dcgmGroupEntityPair_t> entityGroups;
    std::string entityIdsString(entityIds);
    auto err
        = ParseEntityListWithEntities(entityIdsString, entityGroups, PopulateEntitiesMap(migHierarchy, gpuIdUuids));
    if (!err.empty())
    {
        log_error("failed to parse entity ids: {}", entityIds);
        if (err.find(TooManyEntitiesMessageFragment) != std::string::npos)
        {
            return std::unexpected(DCGM_ST_MAX_LIMIT);
        }
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    std::vector<std::uint32_t> gpuList;
    std::unordered_set<std::uint32_t> seen;
    gpuList.reserve(DCGM_MAX_NUM_DEVICES);
    for (auto const &entity : entityGroups)
    {
        if (entity.entityGroupId != DCGM_FE_GPU)
        {
            continue;
        }
        if (!seen.insert(entity.entityId).second)
        {
            continue;
        }
        gpuList.push_back(entity.entityId);
    }
    return gpuList;
}

void TopologicalSort(dcgmMigHierarchy_v2 &hierarchy)
{
    /*
     * In the dcgmMigHierarchy_v2 we store only GPU_I and GPU_CI. There are no GPUs.
     * To sort them properly, we need the following order:
     *      GPU 0
     *          GPU_I 0
     *              GPU_CI 0
     *              GPU_CI 1
     *          GPU_I 1
     *              GPU_CI 0
     *              GPU_CI 1
     *      GPU 1
     *          ...
     * Where indices after GPU_CI and GPU_I are NVML indices, not entityIds.
     */

    std::sort(&hierarchy.entityList[0],
              &hierarchy.entityList[hierarchy.count],
              [&](dcgmMigHierarchyInfo_v2 const &left, dcgmMigHierarchyInfo_v2 const &right) {
                  return std::tie(left.info.nvmlGpuIndex,
                                  left.info.nvmlInstanceId,
                                  left.entity.entityGroupId,
                                  left.info.nvmlComputeInstanceId)
                         < std::tie(right.info.nvmlGpuIndex,
                                    right.info.nvmlInstanceId,
                                    right.entity.entityGroupId,
                                    right.info.nvmlComputeInstanceId);
              });
}

} //namespace DcgmNs

fmt::string_view format_as(dcgm_field_entity_group_t entityGroupId)
{
    fmt::string_view val = "UNKNOWN";
    switch (entityGroupId)
    {
        case DCGM_FE_GPU:
            val = "GPU";
            break;
        case DCGM_FE_VGPU:
            val = "vGPU";
            break;
        case DCGM_FE_SWITCH:
            val = "Switch";
            break;
        case DCGM_FE_GPU_I:
            val = "GPU-I";
            break;
        case DCGM_FE_GPU_CI:
            val = "GPU-CI";
            break;
        case DCGM_FE_LINK:
            val = "LINK";
            break;
        case DCGM_FE_CPU:
            val = "CPU";
            break;
        case DCGM_FE_CPU_CORE:
            val = "CPU Core";
            break;
        case DCGM_FE_CONNECTX:
            val = "CX";
            break;
        case DCGM_FE_NONE:
            /**
             * We used to display this as "GPU" if there is no non-GLOBAL
             * entity to combine global data with to display. We did this
             * since GLOBAL data was still reported per GPU. But, current
             * code should not be sending DCGM_FE_NONE, so we tag it as
             * "UNKNOWN".
             */
            break;
        case DCGM_FE_COUNT:
            break;
    }

    return val;
}

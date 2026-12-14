/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "DcgmPolicyUtils.h"

#include <DcgmCoreProxy.h>
#include <DcgmLogging.h>
#include <dcgm_fields.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <string_view>
#include <vector>

// Hostengine-dependent policy utilities that require DcgmCoreProxy. These implementations are kept separate from
// DcgmPolicyUtils.cpp because that file is also linked into client/common targets that cannot depend on core transport.

namespace
{
std::string_view UuidView(dcgmcm_gpu_info_cached_t const &gpu)
{
    return { gpu.uuid, strnlen(gpu.uuid, sizeof(gpu.uuid)) };
}
} // namespace

namespace DcgmPolicyUtils
{

/*****************************************************************************/
std::expected<std::array<char, NVML_DEVICE_UUID_V2_BUFFER_SIZE>, dcgmReturn_t> GetComponentUuid(
    DcgmCoreProxy &coreProxy,
    dcgmGroupEntityPair_t const &entity)
{
    if (entity.entityGroupId != DCGM_FE_GPU)
    {
        log_error("Cannot resolve a component UUID for unsupported entity group {}", entity.entityGroupId);
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    std::vector<dcgmcm_gpu_info_cached_t> gpuInfo;
    if (auto ret = coreProxy.GetAllGpuInfo(gpuInfo); ret != DCGM_ST_OK)
    {
        log_error("Unable to read GPU information while resolving entity {}:{}: {}",
                  entity.entityGroupId,
                  entity.entityId,
                  ret);
        return std::unexpected(ret);
    }

    auto const targetIt = std::ranges::find(gpuInfo, entity.entityId, &dcgmcm_gpu_info_cached_t::gpuId);
    if (targetIt == gpuInfo.end())
    {
        log_error("Cannot resolve a component UUID for unknown entity {}:{}", entity.entityGroupId, entity.entityId);
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    auto const componentUuid = UuidView(*targetIt);
    assert(componentUuid.size() < NVML_DEVICE_UUID_V2_BUFFER_SIZE);
    auto const matchingGpus = std::ranges::count(gpuInfo, componentUuid, UuidView);
    if (matchingGpus != 1)
    {
        log_error("Cannot use non-unique component UUID '{}' for entity {}:{}",
                  componentUuid,
                  entity.entityGroupId,
                  entity.entityId);
        return std::unexpected(DCGM_ST_DUPLICATE_KEY);
    }

    std::array<char, NVML_DEVICE_UUID_V2_BUFFER_SIZE> result {};
    std::ranges::copy(componentUuid, result.begin());
    return result;
}

/*****************************************************************************/
std::expected<std::optional<dcgm_field_eid_t>, dcgmReturn_t> GetEntityId(DcgmCoreProxy &coreProxy,
                                                                         dcgm_field_entity_group_t entityGroupId,
                                                                         std::string_view componentUuid)
{
    if (entityGroupId != DCGM_FE_GPU)
    {
        log_error("Cannot resolve an entity ID for unsupported entity group {}", entityGroupId);
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    std::vector<dcgmcm_gpu_info_cached_t> gpuInfo;
    if (auto ret = coreProxy.GetAllGpuInfo(gpuInfo); ret != DCGM_ST_OK)
    {
        log_error("Unable to read GPU information while resolving component '{}': {}", componentUuid, ret);
        return std::unexpected(ret);
    }

    auto const targetIt = std::ranges::find(gpuInfo, componentUuid, UuidView);
    if (targetIt == gpuInfo.end()
        || (targetIt->status != DcgmEntityStatusOk && targetIt->status != DcgmEntityStatusFake))
    {
        return std::nullopt;
    }

    return static_cast<dcgm_field_eid_t>(targetIt->gpuId);
}

} // namespace DcgmPolicyUtils

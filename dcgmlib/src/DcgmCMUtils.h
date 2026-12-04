/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

#include "dcgm_fields.h"
#include "dcgm_nvml.h"
#include "dcgm_structs.h"

#include "DcgmLogging.h"

#include <span>

/*************************************************************************/
bool DcgmFieldIsMappedToNvmlField(dcgm_field_meta_p fieldMeta, bool driver520OrNewer);

/*************************************************************************/
/* Convert a NVML return code to an appropriate null value */
const char *NvmlErrorToStringValue(nvmlReturn_t nvmlReturn);
long long NvmlErrorToInt64Value(nvmlReturn_t nvmlReturn);
int NvmlErrorToInt32Value(nvmlReturn_t nvmlReturn);
double NvmlErrorToDoubleValue(nvmlReturn_t nvmlReturn);

/*************************************************************************/
/**
 * Check if an NVML field ID requires scopeId = UINT_MAX for NVLink aggregation.
 *
 * NVLink5 COUNT fields return per-link data by default.
 * Setting scopeId to UINT_MAX returns aggregate data across all NVLinks.
 *
 * @param[in] nvmlFieldId The NVML field ID to check
 * @return true if the field requires aggregate scopeId, false otherwise
 */
[[nodiscard]] bool NvmlFieldRequiresNvLinkAggregate(unsigned short nvmlFieldId) noexcept;

/**
 * Check if a DCGM field ID is an NVLink COUNT field that supports per-link queries.
 * These fields can be queried with DCGM_FE_LINK entity type for per-link values (NVLink5+ only).
 */
[[nodiscard]] bool DcgmFieldIsNvLinkCountField(unsigned short fieldId) noexcept;

/**
 * Aggregated GPU-level NVLink lane counts derived from per-link states.
 */
struct NvLinkLinkCounts
{
    long long active   = 0;
    long long inactive = 0;
    long long total    = 0;
    bool supported     = false;
};

/**
 * Compute GPU-level NVLink active, inactive (Down or Disabled), and total
 * supported lane counts from the GPU's per-link state array.
 */
[[nodiscard]] NvLinkLinkCounts ComputeNvLinkLinkCounts(
    std::span<dcgmNvLinkLinkState_t const, DCGM_NVLINK_MAX_LINKS_PER_GPU> linkStates) noexcept;

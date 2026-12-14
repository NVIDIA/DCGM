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

#include "dcgm_fields.h"
#include "dcgm_nvml.h"
#include "dcgm_structs.h"
#include "timelib.h"

#include "DcgmLogging.h"

#include <vector>

/*************************************************************************/
bool DcgmFieldIsMappedToNvmlField(dcgm_field_meta_p fieldMeta, bool driver520OrNewer);

/*************************************************************************/
/**
 * Validate that profiling/GPM fields are not watched faster than the supported minimum interval.
 *
 * @param[in] fieldIds Field IDs requested by the watch operation.
 * @param[in] monitorIntervalUsec Requested watch interval in microseconds.
 *
 * @return DCGM_ST_OK when the interval is valid for all fields.
 * @return DCGM_ST_WATCH_FREQUENCY when a profiling/GPM field is requested too frequently.
 */
[[nodiscard]] dcgmReturn_t DcgmValidateProfFieldWatchFrequency(std::vector<unsigned short> const &fieldIds,
                                                               timelib64_t monitorIntervalUsec);

/*************************************************************************/
/**
 * Validate that a profiling/GPM field is not watched faster than the supported minimum interval.
 *
 * @param[in] entityGroupId Entity group ID for the watched entity.
 * @param[in] entityId Entity ID for the watched entity.
 * @param[in] dcgmFieldId Field ID requested by the watch operation.
 * @param[in] monitorIntervalUsec Requested watch interval in microseconds.
 *
 * @return DCGM_ST_OK when the interval is valid for the field.
 * @return DCGM_ST_WATCH_FREQUENCY when a profiling/GPM field is requested too frequently.
 */
[[nodiscard]] dcgmReturn_t DcgmValidateProfFieldWatchFrequency(dcgm_field_entity_group_t entityGroupId,
                                                               dcgm_field_eid_t entityId,
                                                               unsigned short dcgmFieldId,
                                                               timelib64_t monitorIntervalUsec);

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
 * Map NVML GRID licensable features to DCGM_FI_DEV_VGPU_LICENSE_STATUS.
 *
 * @param[in] licFeat GRID licensable features returned by NVML.
 * @return 1 when the Virtual GPU feature is currently licensed, otherwise 0.
 */
[[nodiscard]] long long VgpuLicenseStatusFromGridFeatures(nvmlGridLicensableFeatures_t const &licFeat) noexcept;

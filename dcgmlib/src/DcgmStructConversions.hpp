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
#pragma once

#include <dcgm_structs.h>

namespace DcgmNs
{
/** Convert byte-valued device attributes to the legacy layout and MiB units.
 *
 * @param[in] attributes Current device attributes.
 * @param[out] legacy Legacy attributes; the caller-provided outer version is preserved.
 */
void PopulateLegacyAttributes(dcgmDeviceAttributes_v4 const &attributes, dcgmDeviceAttributes_v3 &legacy);

/** Convert base-unit PID statistics to the supported legacy layout and units.
 *
 * @param[in] info Base-unit process statistics.
 * @param[out] legacy Legacy process statistics, unchanged on an invalid GPU count.
 * @return DCGM_ST_OK, or DCGM_ST_BADPARAM if the GPU count exceeds the layout.
 */
dcgmReturn_t PopulateLegacyPidInfo(dcgmPidInfo_v3 const &info, dcgmPidInfo_v2 &legacy);
} // namespace DcgmNs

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

#include <dcgm_structs.h>

typedef struct
{
    unsigned int gpuId;                 //!< GPU id
    char pciBusId[DCGM_MAX_STR_LENGTH]; //!< PCI Bus ID
} dcgmDiagGpuInfo_t;

typedef struct
{
    unsigned int gpuCount;
    dcgmDiagGpuInfo_t gpus[DCGM_MAX_NUM_DEVICES];
} dcgmDiagGpuList_t;

namespace DcgmNs::Nvvs
{
/** Internal NVVS channel frame carrying run policy independently of public response error capacity. */
struct RunStatus_v1
{
    unsigned int version;            //!< Version and size of this frame.
    unsigned int gpuTemperatureStop; //!< Nonzero if a GPU exceeded its maximum operating temperature.
};

inline constexpr unsigned int c_runStatusVersion1 = MAKE_DCGM_VERSION(RunStatus_v1, 1);
} // namespace DcgmNs::Nvvs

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

#include <dcgm_fields.h>

#include <vector>

/********************************************************************************/
/* Definitions of internal DCGM fuctions */
/********************************************************************************/

/********************************************************************************/
/*
 * Get the NVML_GPM_METRIC_? ID for a given DCGM_FI_PROF_ fieldId.
 *
 * @param[in] fieldId           : Dcgm field ID to convert to NVML ID
 * @param[in] entityGroupId     : Entity group used to interpret overloaded field IDs
 * @param[in] isPercentageField : Is the returned NVML field ID a percentage? Yes=true. No=false.
 *                                DCGM tracks these as 0.0-1.0 so we need to divide percentages
 *                                by 100.0.
 * @param[in] linkIndex         : Link index for fields queried on a DCGM_FE_LINK entity
 *
 * @return Nonzero Nvml metric ID on success.
 *         0 on failure
 */
unsigned int DcgmFieldIdToNvmlGpmMetricId(unsigned int fieldId,
                                          dcgm_field_entity_group_t entityGroupId,
                                          bool &isPercentageField,
                                          unsigned int linkIndex = 0);

/********************************************************************************/
/*
 * Get all valid field IDs
 *
 * @param[out] fieldIds         : Vector in which to place all valid field IDs
 *
 * @return 0 on success.
 *         Nonzero on error
 */
int DcgmFieldGetAllFieldIds(std::vector<unsigned short> &fieldIds);

/********************************************************************************/
/* Definitions of all the internal DCGM fields                                  */
/********************************************************************************/

/**
 * Memory utilization samples in percent.
 * @deprecated Use DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO instead.
 */
#define DCGM_FI_DEV_MEM_COPY_UTIL_SAMPLES 210

/*
 * SM utilization samples in percent.
 * @deprecated Use DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO instead.
 */
#define DCGM_FI_DEV_GPU_UTIL_SAMPLES 211

/**
 * Per-process memory utilization samples as a ratio (0.0-1.0), with the PID stored alongside each value.
 */
#define DCGM_FI_DEV_MEMORY_PROCESS_UTIL_RATIO 212

/**
 * Per-process SM utilization samples as a ratio (0.0-1.0), with the PID stored alongside each value.
 */
#define DCGM_FI_DEV_SM_PROCESS_UTIL_RATIO 213

/**
 * Graphics processes running on the GPU.
 */
#define DCGM_FI_DEV_GRAPHICS_PIDS 220

/**
 * Compute processes running on the GPU.
 */
#define DCGM_FI_DEV_GPU_COMPUTE_PIDS 221


/********************************************************************************/
/* Field ID ranges                                                              */
/********************************************************************************/

/* Profiling field ID ranges */
#define DCGM_FI_PROF_FIELD_FIRST_ID DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO
#define DCGM_FI_PROF_FIELD_LAST_ID  DCGM_FI_PROF_FP16_CYCLES_ACTIVE_TOTAL

/*
 * Private compatibility IDs for NVLink profiling fields deprecated in DCGM 4.7.
 * Keep internal runtime support independent of the public DCGM_DEPRECATED symbols.
 */
#define DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_FIRST_ID 1040
#define DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_LAST_ID  1075
#define DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID       1532
#define DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID       1533
#define DCGM_FI_PROF_FIELD_CACHE_RATIO_FIRST_ID        DCGM_FI_PROF_HOSTMEM_CACHE_HIT_RATIO
#define DCGM_FI_PROF_FIELD_CACHE_RATIO_LAST_ID         DCGM_FI_PROF_PEERMEM_CACHE_MISS_RATIO

/* Profiling/GPM fields cannot be watched faster than 10Hz. */
#define DCGM_PROF_FIELD_MIN_WATCH_INTERVAL_USECS 100000

/* Sysmon field IDs */
#define DCGM_FI_SYSTEM_CPU_FIRST_ID DCGM_FI_DEV_CPU_UTIL_RATIO
#define DCGM_FI_SYSTEM_CPU_LAST_ID  DCGM_FI_DEV_CPU_MODEL

#define DCGM_FIELD_ID_IS_SYSMON_FIELD(fieldId)                                             \
    (((fieldId) >= DCGM_FI_SYSTEM_CPU_FIRST_ID && (fieldId) <= DCGM_FI_SYSTEM_CPU_LAST_ID) \
     || (fieldId) == DCGM_FI_DEV_CPU_CLOCK_HERTZ)

/* Macro to get whether a given fieldId is a profiling field or not */
#define DCGM_FIELD_ID_IS_PROF_FIELD(fieldId)                                               \
    (((fieldId) >= DCGM_FI_PROF_FIELD_FIRST_ID && (fieldId) <= DCGM_FI_PROF_FIELD_LAST_ID) \
     || ((fieldId) >= DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID                             \
         && (fieldId) <= DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID)                         \
     || ((fieldId) >= DCGM_FI_PROF_FIELD_CACHE_RATIO_FIRST_ID && (fieldId) <= DCGM_FI_PROF_FIELD_CACHE_RATIO_LAST_ID))

/* NvSwitch module ownership: historical 700-899 block plus fields allocated outside it.
 * List every new NvSwitch field ID outside that block here; otherwise Core will
 * poll it and the NvSwitch module will ignore it. */
#define DCGM_FIELD_IS_NVSWITCH_MODULE_OWNED(fieldId)                                                               \
    (((fieldId) >= DCGM_FI_SYSTEM_NVSWITCH_FIRST_ID && (fieldId) <= DCGM_FI_SYSTEM_NVSWITCH_LAST_ID)               \
     || (fieldId) == DCGM_FI_DEV_NVSWITCH_FIRMWARE_VERSION                                                         \
     || ((fieldId) >= DCGM_FI_DEV_NVSWITCH_VOLTAGE_VOLTS && (fieldId) <= DCGM_FI_DEV_NVSWITCH_LINK_RX_BYTES_TOTAL) \
     || ((fieldId) >= DCGM_FI_DEV_NVSWITCH_TX_BYTES_TOTAL && (fieldId) <= DCGM_FI_DEV_NVSWITCH_RX_BYTES_TOTAL))

/* PCIe throughput field range (returns MiB/s from NVML GPM). */
#define DCGM_FI_PROF_PCIE_THROUGHPUT_FIRST_ID DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND
#define DCGM_FI_PROF_PCIE_THROUGHPUT_LAST_ID  DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND

/* NVLink aggregate throughput field range (returns MiB/s from NVML GPM). */
#define DCGM_FI_PROF_NVLINK_AGG_THROUGHPUT_FIRST_ID DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND
#define DCGM_FI_PROF_NVLINK_AGG_THROUGHPUT_LAST_ID  DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND

/* Per-link NVLink throughput fields keyed by dcgm_link_t (returns MiB/s from NVML GPM). */
#define DCGM_FI_PROF_NVLINK_THROUGHPUT_PER_LINK_FIRST_ID DCGM_FI_PROF_NVLINK_TX_BYTES_PER_LINK_ID
#define DCGM_FI_PROF_NVLINK_THROUGHPUT_PER_LINK_LAST_ID  DCGM_FI_PROF_NVLINK_RX_BYTES_PER_LINK_ID

/* C2C throughput field range (returns MiB/s from NVML GPM). */
#define DCGM_FI_PROF_C2C_THROUGHPUT_FIRST_ID DCGM_FI_PROF_C2C_TX_BYTES_PER_SECOND
#define DCGM_FI_PROF_C2C_THROUGHPUT_LAST_ID  DCGM_FI_PROF_C2C_RX_DATA_BYTES_PER_SECOND

/* GPM INT64 fields that NVML returns in MiB/s and must be scaled to bytes before caching. */
#define DCGM_FIELD_ID_IS_GPM_MIB_BANDWIDTH(fieldId)                                                            \
    (((fieldId) >= DCGM_FI_PROF_PCIE_THROUGHPUT_FIRST_ID && (fieldId) <= DCGM_FI_PROF_PCIE_THROUGHPUT_LAST_ID) \
     || ((fieldId) >= DCGM_FI_PROF_NVLINK_AGG_THROUGHPUT_FIRST_ID                                              \
         && (fieldId) <= DCGM_FI_PROF_NVLINK_AGG_THROUGHPUT_LAST_ID)                                           \
     || ((fieldId) >= DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_FIRST_ID                                           \
         && (fieldId) <= DCGM_FI_PROF_NVLINK_THROUGHPUT_LEGACY_LAST_ID)                                        \
     || ((fieldId) >= DCGM_FI_PROF_NVLINK_THROUGHPUT_PER_LINK_FIRST_ID                                         \
         && (fieldId) <= DCGM_FI_PROF_NVLINK_THROUGHPUT_PER_LINK_LAST_ID)                                      \
     || ((fieldId) >= DCGM_FI_PROF_C2C_THROUGHPUT_FIRST_ID && (fieldId) <= DCGM_FI_PROF_C2C_THROUGHPUT_LAST_ID))

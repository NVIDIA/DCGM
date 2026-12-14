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

#ifndef CPU_SDC_WRAPPER_H
#define CPU_SDC_WRAPPER_H

#include <DcgmLogging.h>
#include <PluginInterface.h>
#include <dcgm_errors.h>
#include <dcgm_fields.h>
#include <dcgm_structs.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Return nonzero for CPU SDC cancellation, excluding GPU temperature stops. */
int32_t nvvs_cpu_sdc_should_stop_load(void);

#ifdef __cplusplus
}
#endif

#endif

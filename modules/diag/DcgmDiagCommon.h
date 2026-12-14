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

/*
Common helper functions and classes relating to DCGM GPU Diagnostics
*/

#include <dcgm_structs.h>
#include <dcgm_structs_internal.h>
#include <optional>
#include <string>
#include <string_view>

/**
 * Check whether a diagnostic log filename is a single safe basename.
 *
 * @param[in] filename Requested filename.
 * @return True when the filename can be used beneath the diagnostic log directory.
 */
bool dcgm_diag_common_is_valid_log_filename(std::string_view filename);

/**
 * Resolve a diagnostic log basename beside the configured hostengine log.
 *
 * @param[in] configuredHostengineLogFile Absolute pathname configured for the hostengine log.
 * @param[in] filename Requested diagnostic log basename; empty selects nvvs.log.
 * @return Path under the sibling nvvs directory, or no value for invalid input.
 */
std::optional<std::string> dcgm_diag_common_resolve_log_filename(std::string_view configuredHostengineLogFile,
                                                                 std::string_view filename);

/*****************************************************************************/
dcgmReturn_t dcgm_diag_common_populate_run_diag(dcgmRunDiag_v12 &drd,
                                                const std::string &testNames,
                                                const std::string &parms,
                                                const std::string &configFileContents,
                                                const std::string &fakeGpuList,
                                                const std::string &gpuList,
                                                bool verbose,
                                                bool statsOnFail,
                                                const std::string &debugLogFile,
                                                const std::string &statsPrefix,
                                                unsigned int debugLevel,
                                                const std::string &clocksEventMask,
                                                unsigned int groupId,
                                                bool failEarly,
                                                unsigned int failCheckInterval,
                                                unsigned int timeout,
                                                std::string const &entityIds,
                                                std::string const &expectedNumEntities,
                                                unsigned int watchFrequency,
                                                std::string const &ignoreErrorCodes,
                                                bool enableHeartbeat,
                                                std::string &error);

/*****************************************************************************/
void dcgm_diag_common_set_config_file_contents(const std::string &configFileContents, dcgmRunDiag_v12 &drd);

/*****************************************************************************/
/**
 * Convert a dcgmRunDiag_v7 request to the latest dcgmRunDiag_v12 shape.
 *
 * @param[in] legacyDrd Legacy diagnostic run request. Its gpuList takes
 * precedence over groupId when entity selection is converted.
 * @return Converted dcgmRunDiag_v12 request. This conversion does not report
 * runtime errors. The caller must reject a nonempty legacy statsPath before conversion; statsPrefix is left empty.
 */
dcgmRunDiag_v12 dcgm_diag_common_convert_to_latest_run_diag(dcgmRunDiag_v7 const &legacyDrd);

/*****************************************************************************/
/**
 * Convert a dcgmRunDiag_v8 request to the latest dcgmRunDiag_v12 shape.
 *
 * @param[in] legacyDrd Legacy diagnostic run request. Its gpuList takes
 * precedence over groupId and expectedNumEntities is preserved.
 * @return Converted dcgmRunDiag_v12 request. This conversion does not report
 * runtime errors. The caller must reject a nonempty legacy statsPath before conversion; statsPrefix is left empty.
 */
dcgmRunDiag_v12 dcgm_diag_common_convert_to_latest_run_diag(dcgmRunDiag_v8 const &legacyDrd);

/*****************************************************************************/
/**
 * Convert a dcgmRunDiag_v9 request to the latest dcgmRunDiag_v12 shape.
 *
 * @param[in] legacyDrd Legacy diagnostic run request. Its entityIds,
 * expectedNumEntities, and watchFrequency fields are preserved.
 * @return Converted dcgmRunDiag_v12 request. This conversion does not report
 * runtime errors. The caller must reject a nonempty legacy statsPath before conversion; statsPrefix is left empty.
 */
dcgmRunDiag_v12 dcgm_diag_common_convert_to_latest_run_diag(dcgmRunDiag_v9 const &legacyDrd);

/*****************************************************************************/
/**
 * Convert a dcgmRunDiag_v10 or version 11 request to the latest dcgmRunDiag_v12 shape.
 *
 * @param[in] legacyDrd Legacy request whose statsPath has already been checked to be empty.
 * @return Converted request with version 12, its supported fields preserved, and an empty statsPrefix.
 */
dcgmRunDiag_v12 dcgm_diag_common_convert_to_latest_run_diag(dcgmRunDiag_v10 const &legacyDrd);

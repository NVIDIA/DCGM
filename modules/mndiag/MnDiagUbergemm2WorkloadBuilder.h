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

#include <expected>
#include <string>
#include <unordered_map>

namespace DcgmNs::MnDiag
{

/** Flat workload parameters for ubergemm2 JSON generation.
 *
 *  Each field corresponds to an mnubergemm-style flat parameter. The builder
 *  translates these into the structured JSON that ubergemm2 requires via
 *  `--json_input`.
 */
struct Ubergemm2WorkloadConfig
{
    std::string workload = "GC"; //!< Workload letters: G (GEMM), C (Copy), N (NCCL).

    double freq = 10000.0; //!< Target pulse frequency in Hz.
    double duty = 0.5;     //!< Duty cycle fraction [0, 1].

    // GEMM parameters
    std::string mmType = "ST_ST_SSS"; //!< GEMM datatype identifier.
    std::string mmLib  = "CUBLASLT";  //!< GEMM library: CUBLASLT, CUSPARSELT, or CUDNNFE.
    int mmM            = 0;           //!< Matrix M dimension; 0 enables SM scaling.
    int mmMPerSm       = 32;          //!< M-per-SM multiplier when mmM is 0.
    int mmN            = 0;           //!< Matrix N dimension; 0 lets auto-tuning decide.
    std::string mmAlgo = "0";         //!< cuBLASLt heuristic index or serialized algorithm.

    // Copy parameters
    std::string ceType = "H";    //!< Copy type: H (host) or D (device).
    int ceSize         = 200000; //!< Copy buffer size in bytes.

    // NCCL parameters
    std::string netLinkOrder = "snake";   //!< NCCL copy mode: snake or pair(s).
    int netSmCount           = 32;        //!< SM count for the NCCL stream.
    int netSize              = 536870912; //!< NCCL copy buffer size in bytes.

    // Recalculation
    bool dynamicAdj = false; //!< Enable pulse-resize recalculation.

    /** Extra launcher fields from unknown flat parameters.
     *
     *  Keys that do not match any known flat parameter are collected here
     *  and merged into every workload launcher as pass-through JSON fields.
     */
    std::unordered_map<std::string, std::string> extraFields;
};

/** Build a ubergemm2 JSON workload string from flat parameters.
 *
 * The generated JSON is suitable for the ubergemm2 `--json_input` flag.
 * It encodes streams, launchers, sync definitions, and the phase program
 * derived from the flat mnubergemm-style configuration.
 *
 * @param[in] config Flat workload configuration.
 * @return JSON string on success, or a human-readable error message.
 */
[[nodiscard]] std::expected<std::string, std::string> BuildUbergemm2WorkloadJson(Ubergemm2WorkloadConfig const &config);

/** Parse a flat parameter map into an Ubergemm2WorkloadConfig.
 *
 * Known keys are consumed and validated. Unknown keys are collected into
 * `Ubergemm2WorkloadConfig::extraFields` (maintaining the current
 * no-allowlist behavior of mnubergemm). The mnubergemm `MM_sm_count` key is
 * rejected with any value because the ubergemm2 GEMM stream uses all SMs not
 * assigned to other streams.
 *
 * @param[in] params Flat key-value parameter map.
 * @return Parsed config on success, or a human-readable error message.
 */
[[nodiscard]] std::expected<Ubergemm2WorkloadConfig, std::string> ParseFlatParamsToConfig(
    std::unordered_map<std::string, std::string> const &params);

} // namespace DcgmNs::MnDiag

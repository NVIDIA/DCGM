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

#include "MnDiagMpiRunner.h"

#include <optional>

class MnDiagMpiUbergemm2Runner : public MnDiagMpiRunner
{
public:
    MnDiagMpiUbergemm2Runner(DcgmCoreProxyBase &coreProxy, uid_t effectiveUid);

    /** Translate the flat params to the ubergemm2 JSON workload.
     *
     * Merges user params over the defaults, builds the JSON workload from every
     * non-CLI param, and names it with a fresh GenerateUbergemm2WorkloadFileName().
     *
     * @param[in] params Run parameters.
     * @return The workload to write on every node.
     * @return `DCGM_ST_BADPARAM` when the params cannot form a valid workload.
     */
    std::expected<std::optional<MnDiagWorkload>, dcgmReturn_t> PrepareWorkload(dcgmRunMnDiag_t const &params) override;

    /** Construct the MPI command for the workload from the last PrepareWorkload call.
     *
     * Calls the base class to build the MPI command, then appends CLI-only args
     * and --json_input with the absolute workload path in /tmp.
     *
     * @param[in] params Parameters used to construct the MPI command; must match
     *                   the last PrepareWorkload call.
     * @return Empty on success.
     * @return `DCGM_ST_BADPARAM` when no workload was prepared or the input cannot
     *         form a valid MPI command.
     */
    std::expected<void, dcgmReturn_t> ConstructMpiCommand(void const *params) override;

    /**
     * Get the path to the test binary.
     *
     * @param[out] path The path to the test binary.
     * @return `DCGM_ST_OK` on success.
     * @return The error from ResolveTestBinaryPath() when binary resolution fails.
     */
    dcgmReturn_t GetTestBinaryPath(std::string &path) const override;

    /**
     * Get the log file prefix
     *
     * @return std::string_view The log file prefix
     */
    std::string_view GetLogFilePrefix() const override
    {
        return "mndiag_ubergemm2";
    }

    /**
     * Get the time allowed between process start and the start of time_to_run.
     *
     * @return c_startupAllowanceSec.
     */
    [[nodiscard]] std::chrono::seconds GetStartupAllowance() const noexcept override
    {
        return c_startupAllowanceSec;
    }

    /** Covers a cold CUDA JIT of ~127-131 s measured on VR, with margin. */
    static constexpr std::chrono::seconds c_startupAllowanceSec { 180 };

protected:
    /**
     * Parse the test output
     *
     * Parses ubergemm2's output format:
     * `MNUB <ordinal> <hostname> <cuda_ordinal> [E|I] <message>`
     *
     * @param[in] fd The file descriptor to parse
     * @param[in] responseStruct The response structure to populate
     * @param[in] nodeInfo The node info map used to populate the response structure
     */
    void ParseTestOutput(int fd, void *responseStruct, nodeInfoMap_t const &nodeInfo) override;

    /**
     * Get the test prefix
     *
     * Uses the same prefix as mnubergemm for backward compatibility -- users
     * do not need to change their testParms when the factory transparently
     * selects ubergemm2 based on compute capability.
     *
     * @return std::string_view The test prefix
     */
    std::string_view GetTestPrefix() const override
    {
        return "mnubergemm.";
    }

    /** Inject NET_link_order=snake for odd process counts when N is in workload.
     *
     * Also saves the merged parameter map for PrepareWorkload and
     * ConstructMpiCommand, then clears the map so the base class does not
     * append flat --key value args after the binary path.
     *
     * @param[in,out] paramsMap     The merged parameter map to modify in place.
     * @param[in]     processCount  Total MPI process count for the run.
     */
    void AdjustParamsMap(std::unordered_map<std::string, std::string> &paramsMap,
                         unsigned int processCount) const override;

    /**
     * Get the default parameters map for ubergemm2
     *
     * Returns the same flat parameters as mnubergemm for user compatibility,
     * except `MM_sm_count`, which ubergemm2 does not support.
     *
     * @return std::unordered_map<std::string, std::string> Map of parameter name to value
     */
    std::unordered_map<std::string, std::string> GetDefaultParametersMap() const override;

private:
    /** Parameter names that go on the CLI rather than into the JSON workload. */
    static bool IsCliOnlyParam(std::string_view key);

    /**
     * Resolve the path to the test binary from an environment variable
     *
     * @return The path to the test binary on success, or an error code on failure
     */
    std::expected<std::string, dcgmReturn_t> ResolveTestBinaryPath() const;

    int m_cudaVersion = 0;
    std::optional<MnDiagWorkload> m_workload; //!< Workload from the last successful PrepareWorkload.

    /** Saved merged parameter map from AdjustParamsMap for JSON construction. */
    mutable std::unordered_map<std::string, std::string> m_savedParamsMap;

    friend class MnDiagMpiUbergemm2RunnerTestFixture;
};

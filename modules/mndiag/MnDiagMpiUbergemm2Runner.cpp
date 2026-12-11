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

#include "MnDiagMpiUbergemm2Runner.h"
#include "MnDiagOutputHelpers.h"
#include "MnDiagUbergemm2WorkloadBuilder.h"
#include "MnDiagWorkloadFile.h"

#include <DcgmBuildInfo.hpp>
#include <DcgmLogging.h>
#include <DcgmStringHelpers.h>
#include <dcgm_errors.h>

#include <charconv>
#include <fmt/format.h>
#include <fstream>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

MnDiagMpiUbergemm2Runner::MnDiagMpiUbergemm2Runner(DcgmCoreProxyBase &coreProxy, uid_t effectiveUid)
    : MnDiagMpiRunner(coreProxy, effectiveUid)
{
    auto result = coreProxy.GetCudaVersion(m_cudaVersion);
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to get CUDA version: {}", result);
    }
}

bool MnDiagMpiUbergemm2Runner::IsCliOnlyParam(std::string_view key)
{
    return key == "time_to_run" || key == "log" || key == "seed";
}

std::expected<std::optional<MnDiagWorkload>, dcgmReturn_t> MnDiagMpiUbergemm2Runner::PrepareWorkload(
    dcgmRunMnDiag_t const &params)
{
    m_workload.reset();
    if (params.version != dcgmRunMnDiag_version2)
    {
        log_error("Unsupported parameter version passed to PrepareWorkload");
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    // Our AdjustParamsMap override saves the merged params into m_savedParamsMap.
    if (auto merged = MergeParamsMap(params, GetTotalProcessCount(params)); !merged.has_value())
    {
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    std::unordered_map<std::string, std::string> jsonParams;
    for (auto const &[key, value] : m_savedParamsMap)
    {
        if (!IsCliOnlyParam(key))
        {
            jsonParams[key] = value;
        }
    }

    // Parse flat params into the structured config, then build the JSON workload.
    auto configResult = DcgmNs::MnDiag::ParseFlatParamsToConfig(jsonParams);
    if (!configResult.has_value())
    {
        log_error("Failed to parse ubergemm2 workload config: {}", configResult.error());
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    auto jsonResult = DcgmNs::MnDiag::BuildUbergemm2WorkloadJson(*configResult);
    if (!jsonResult.has_value())
    {
        log_error("Failed to build ubergemm2 JSON workload: {}", jsonResult.error());
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    m_workload = MnDiagWorkload { MnDiagDetail::GenerateUbergemm2WorkloadFileName(), std::move(*jsonResult) };
    log_debug("Prepared ubergemm2 workload {} ({} bytes)", m_workload->fileName, m_workload->content.size());
    return m_workload;
}

std::expected<void, dcgmReturn_t> MnDiagMpiUbergemm2Runner::ConstructMpiCommand(void const *params)
{
    if (!m_workload.has_value())
    {
        log_error("PrepareWorkload must succeed before constructing the ubergemm2 MPI command");
        m_lastCommand.clear();
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    // Call the base class which builds the full MPI command. Our AdjustParamsMap
    // override saves the merged params and clears the map, so no flat --key
    // value args are appended after the binary path.
    auto result = MnDiagMpiRunner::ConstructMpiCommand(params);
    if (!result.has_value())
    {
        return result;
    }

    // Arm the TCP transport for NCCL ID exchange.
    //
    // relingo_ignore: MASTER_ADDR is a PyTorch/NCCL ecosystem env-var name.
    // It is intended for ubergemm2 builds that support TCP rendezvous for the
    // NCCL unique-ID exchange.  The ubergemm2 bundled in data/ubergemm2
    // (1.4_ubergemm2) does not read it; when launched by mpirun it uses MPI
    // (MPI_Init/MPI_Bcast) instead.  It only matters for workloads that
    // include NCCL (letter N).
    //
    // This is an mpirun arg, so it goes before the binary path (last element
    // after the base-class call).
    {
        auto const *drmnd = static_cast<dcgmRunMnDiag_v2 const *>(params);
        std::string firstHost(drmnd->hostList[0]);
        if (auto colonPos = firstHost.find(':'); colonPos != std::string::npos)
        {
            firstHost.resize(colonPos);
        }

        auto binaryPos = std::prev(m_lastCommand.end());
        m_lastCommand.insert(binaryPos, { "-x", fmt::format("MASTER_ADDR={}", firstHost) }); // relingo_ignore
    }

    // Append CLI-only params and --json_input to the command.
    for (auto const &[key, value] : m_savedParamsMap)
    {
        if (!IsCliOnlyParam(key))
        {
            continue;
        }
        m_lastCommand.push_back("--" + key);
        if (!value.empty())
        {
            m_lastCommand.push_back(value);
        }
    }

    // Every ubergemm2 rank opens --json_input itself before any IPC setup. The
    // run-parameter broadcast writes the workload to this same absolute path on
    // every node, including the head node.
    m_lastCommand.push_back("--json_input");
    m_lastCommand.push_back(MnDiagDetail::MnDiagWorkloadFilePath(m_workload->fileName).string());

    log_debug("MnDiagMpiUbergemm2Runner generated command with {} arguments: [{}]",
              m_lastCommand.size(),
              fmt::join(m_lastCommand, " "));

    return {};
}

dcgmReturn_t MnDiagMpiUbergemm2Runner::GetTestBinaryPath(std::string &path) const
{
    if (!m_testBinaryPath.has_value())
    {
        m_testBinaryPath = ResolveTestBinaryPath();
    }
    if (!m_testBinaryPath->has_value())
    {
        return m_testBinaryPath->error();
    }
    path = m_testBinaryPath->value();
    return DCGM_ST_OK;
}

void MnDiagMpiUbergemm2Runner::AdjustParamsMap(std::unordered_map<std::string, std::string> &paramsMap,
                                               unsigned int processCount) const
{
    // Inject snake link ordering for odd process counts (same logic as mnubergemm).
    if (processCount % 2 != 0)
    {
        paramsMap["NET_link_order"] = "snake";
    }

    // Save the full merged params for JSON construction in ConstructMpiCommand.
    m_savedParamsMap = paramsMap;

    // Clear the map so the base class does not convert these to flat --key value
    // CLI args. The ubergemm2 runner builds its own args in ConstructMpiCommand.
    paramsMap.clear();
}

std::unordered_map<std::string, std::string> MnDiagMpiUbergemm2Runner::GetDefaultParametersMap() const
{
    // Same defaults as mnubergemm for user compatibility, except MM_sm_count,
    // which ubergemm2 does not support.
    return { { "workload", "GC" },    { "time_to_run", "3600" },  { "CE_type", "H" },      { "MM_N", "0" },
             { "CE_size", "200000" }, { "MM_type", "ST_ST_SSS" }, { "MM_M_per_sm", "32" }, { "freq", "10000" },
             { "duty", "0.5" },       { "dynamic_adj", "" } };
}

void MnDiagMpiUbergemm2Runner::ParseTestOutput(int fd, void *responseStruct, nodeInfoMap_t const &nodeInfo)
{
    log_debug("Parsing UBERGEMM2 output");

    auto *response    = static_cast<dcgmMnDiagResponse_v2 *>(responseStruct);
    response->version = dcgmMnDiagResponse_version2;

    response->numTests = 1;
    if (response->tests[0].name[0] == '\0')
    {
        SafeCopyTo(response->tests[0].name, "MNUBERGEMM");
    }

    response->numErrors = 0;

    ParsedTestData parsed;

    int dupFd = dup(fd);
    if (dupFd < 0)
    {
        log_error("Failed to dup fd {}: {}", fd, strerror(errno));
        response->tests[0].result = DCGM_DIAG_RESULT_FAIL;
        RecordResponseError(*response,
                            { DCGM_FE_NONE, 0 },
                            0,
                            0,
                            DCGM_FR_INTERNAL,
                            DCGM_FR_EC_INTERNAL_OTHER,
                            DCGM_ERROR_TRIAGE,
                            fmt::format("Failed to dup fd {}: {}", fd, strerror(errno)));
        return;
    }

    auto fileCloser = [](FILE *f) {
        fclose(f);
    };
    std::unique_ptr<FILE, decltype(fileCloser)> fp(fdopen(dupFd, "r"), fileCloser);
    if (!fp)
    {
        close(dupFd);
        log_error("Failed to create FILE* from fd {}: {}", fd, strerror(errno));
        response->tests[0].result = DCGM_DIAG_RESULT_FAIL;
        RecordResponseError(*response,
                            { DCGM_FE_NONE, 0 },
                            0,
                            0,
                            DCGM_FR_INTERNAL,
                            DCGM_FR_EC_INTERNAL_OTHER,
                            DCGM_ERROR_TRIAGE,
                            fmt::format("Failed to create FILE* from fd {}: {}", fd, strerror(errno)));
        return;
    }

    char *linePtr  = nullptr;
    size_t lineCap = 0;
    struct FreeOnExit
    {
        char *&ptr;
        ~FreeOnExit()
        {
            free(ptr);
        }
    } linePtrGuard { linePtr };

    ssize_t nread = 0;
    while ((nread = ::getline(&linePtr, &lineCap, fp.get())) != -1)
    {
        std::string lineRaw(linePtr, nread);
        if (!lineRaw.empty() && lineRaw.back() == '\n')
        {
            lineRaw.pop_back();
        }

        std::string line = StripAnsiCodes(lineRaw);
        line             = StripMpiTimestamps(line);

        if (line.empty())
        {
            continue;
        }

        // ubergemm2 format: MNUB <ordinal> <hostname> <cuda_ordinal> [E|I] <message>
        // Example: "MNUB 0 node1 0 [I] some info message"
        //          "MNUB 2 node2 1 [E] CUDA Error: ..."
        size_t searchStart = 0;
        while (true)
        {
            size_t mnubPos = line.find("MNUB ", searchStart);
            if (mnubPos == std::string::npos)
            {
                break;
            }

            // Find the next MNUB marker for multi-message lines.
            size_t nextMnubPos  = line.find("MNUB ", mnubPos + 5);
            std::string segment = (nextMnubPos != std::string::npos) ? line.substr(mnubPos, nextMnubPos - mnubPos)
                                                                     : line.substr(mnubPos);
            searchStart         = mnubPos + 5;

            // Parse: "MNUB <ordinal> <hostname> <cuda_ordinal> [E|I] <message>"
            // Skip past "MNUB "
            size_t pos = 5;

            // Parse <ordinal> (skip it, we use hostname + cuda_ordinal for identity)
            size_t ordinalEnd = segment.find(' ', pos);
            if (ordinalEnd == std::string::npos)
            {
                continue;
            }
            pos = ordinalEnd + 1;

            // Parse <hostname>
            size_t hostnameEnd = segment.find(' ', pos);
            if (hostnameEnd == std::string::npos)
            {
                continue;
            }
            std::string hostname = segment.substr(pos, hostnameEnd - pos);
            pos                  = hostnameEnd + 1;

            // Parse <cuda_ordinal>
            size_t cudaOrdinalEnd = segment.find(' ', pos);
            if (cudaOrdinalEnd == std::string::npos)
            {
                continue;
            }
            std::string cudaOrdinalStr = segment.substr(pos, cudaOrdinalEnd - pos);
            pos                        = cudaOrdinalEnd + 1;

            unsigned int entityId = 0;
            {
                auto const *begin = cudaOrdinalStr.data();
                auto const *end   = begin + cudaOrdinalStr.size();
                auto [ptr, ec]    = std::from_chars(begin, end, entityId);
                if (ec != std::errc {} || ptr != end)
                {
                    log_debug("Failed to parse cuda ordinal from segment: {}", segment);
                    continue;
                }
            }

            // Parse [E|I]
            if (pos + 2 >= segment.size() || segment[pos] != '[')
            {
                continue;
            }
            char levelChar = segment[pos + 1];
            bool isError   = (levelChar == 'E');
            bool isInfo    = (levelChar == 'I');

            if (!isError && !isInfo)
            {
                continue;
            }

            // Skip past "[X] "
            pos += 3;
            if (pos < segment.size() && segment[pos] == ' ')
            {
                pos++;
            }

            std::string entityKey = MakeEntityKey(hostname, entityId);

            parsed.uniqueHostnames.insert(hostname);
            parsed.hostnameToEntities[hostname].insert(entityId);

            if (isError)
            {
                parsed.errorFound = true;
                parsed.entityErrors.insert(entityKey);

                std::string errorMsg = (pos < segment.size()) ? segment.substr(pos) : "";
                // Trim trailing whitespace
                while (!errorMsg.empty() && (errorMsg.back() == ' ' || errorMsg.back() == '\t'))
                {
                    errorMsg.pop_back();
                }

                if (!errorMsg.empty())
                {
                    parsed.entityErrorMessages[entityKey].push_back(errorMsg);
                    log_debug("Error message for entity {}: {}", entityKey, errorMsg);
                }
            }
        }
    }

    PopulateResponseFromParsedData(*response, parsed, nodeInfo);

    std::unordered_set<std::string> hostsWithErrorsSet;
    for (auto const &entityKey : parsed.entityErrors)
    {
        size_t colonPos = entityKey.find(':');
        if (colonPos != std::string::npos)
        {
            hostsWithErrorsSet.insert(entityKey.substr(0, colonPos));
        }
    }
    unsigned int hostsWithErrors = static_cast<unsigned int>(hostsWithErrorsSet.size());

    log_info(
        "Ubergemm2 parse complete. Found {} unique hostnames with {} entities, {} hostnames with errors, {} error messages, overall result: {}",
        parsed.uniqueHostnames.size(),
        response->numResults,
        hostsWithErrors,
        response->numErrors,
        (response->tests[0].result == DCGM_DIAG_RESULT_PASS) ? "PASS" : "FAIL");
}

std::expected<std::string, dcgmReturn_t> MnDiagMpiUbergemm2Runner::ResolveTestBinaryPath() const
{
    // ubergemm2 is installed at cuda{N}/bin/ubergemm2 (not under plugins/).
    // Pass an empty cudaPathPrefix to skip the plugins/ subdirectory, and
    // "bin/ubergemm2" as the binary path relative to the cuda{N}/ directory.
    return ::ResolveTestBinaryPath(
        "ubergemm2", MnDiagConstants::ENV_UBERGEMM2_PATH, "bin/ubergemm2", m_cudaVersion, "");
}

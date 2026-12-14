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

#include "MnDiagUbergemm2WorkloadBuilder.h"

#include <DcgmLogging.h>

#include <json/json.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <set>
#include <string>
#include <system_error>
#include <unordered_set>

namespace DcgmNs::MnDiag
{

namespace
{

    /** Parse a string as a double, requiring full consumption and a finite result. */
    std::expected<double, std::string> StrictParseDouble(std::string const &key, std::string const &value)
    {
        if (value.empty())
        {
            return std::unexpected(fmt::format("Invalid {} '': empty string", key));
        }
        double result     = 0.0;
        auto const *first = value.data();
        auto const *last  = first + value.size();
        auto [ptr, ec]    = std::from_chars(first, last, result);
        if (ec != std::errc {} || ptr != last)
        {
            return std::unexpected(fmt::format("Invalid {} '{}': not a valid number", key, value));
        }
        if (!std::isfinite(result))
        {
            return std::unexpected(fmt::format("Invalid {} '{}': non-finite value", key, value));
        }
        return result;
    }

    /** Parse a string as an int, requiring full consumption. */
    std::expected<int, std::string> StrictParseInt(std::string const &key, std::string const &value)
    {
        if (value.empty())
        {
            return std::unexpected(fmt::format("Invalid {} '': empty string", key));
        }
        int result        = 0;
        auto const *first = value.data();
        auto const *last  = first + value.size();
        auto [ptr, ec]    = std::from_chars(first, last, result);
        if (ec != std::errc {} || ptr != last)
        {
            return std::unexpected(fmt::format("Invalid {} '{}': not a valid integer", key, value));
        }
        return result;
    }

    /** Rename legacy mnubergemm library tokens to ubergemm2 tokens. */
    std::string NormalizeLibToken(std::string const &lib)
    {
        if (lib == "CUBLAS_LT")
        {
            return "CUBLASLT";
        }
        if (lib == "CUSPARSE_LT")
        {
            return "CUSPARSELT";
        }
        return lib;
    }

    /** Rename legacy link-order tokens to ubergemm2 tokens. */
    std::string NormalizeLinkOrder(std::string const &order)
    {
        if (order == "pair")
        {
            return "pairs";
        }
        return order;
    }

    /** Parse the workload string into a sorted set of unique letters. */
    std::expected<std::set<char>, std::string> ParseWorkloadLetters(std::string const &workload)
    {
        static std::unordered_set<char> const validLetters = { 'G', 'C', 'N' };
        std::set<char> result;

        for (char c : workload)
        {
            if (!validLetters.contains(c))
            {
                return std::unexpected(fmt::format("Invalid workload letter '{}' in '{}'", c, workload));
            }
            result.insert(c);
        }

        if (result.empty())
        {
            return std::unexpected("Workload string is empty");
        }

        return result;
    }

    /** Build the streams array from the active workload letters and config.
     *
     *  Streams are emitted in the order COPY ("2*"), NCCL ("<netSmCount>+"),
     *  GEMM ("*"). The order matters: "*" assigns all SMs not yet claimed by
     *  earlier streams, so GEMM must be declared last.
     */
    Json::Value BuildStreams(std::set<char> const &letters, Ubergemm2WorkloadConfig const &config)
    {
        Json::Value streams(Json::arrayValue);

        if (letters.contains('C'))
        {
            Json::Value stream;
            stream["name"] = "COPY";
            stream["spec"] = "2*";
            streams.append(std::move(stream));
        }

        if (letters.contains('N'))
        {
            Json::Value stream;
            stream["name"] = "NCCL";
            stream["spec"] = fmt::format("{}+", config.netSmCount);
            streams.append(std::move(stream));
        }

        if (letters.contains('G'))
        {
            Json::Value stream;
            stream["name"] = "GEMM";
            stream["spec"] = "*";
            streams.append(std::move(stream));
        }

        return streams;
    }

    /** Build the edge sync launcher definition. */
    Json::Value BuildEdgeSyncLauncher(bool hasNccl)
    {
        Json::Value sync;
        sync["name"]         = "edge";
        sync["all_streams"]  = true;
        sync["network_sync"] = hasNccl;
        sync["cpu_sync"]     = false;
        return sync;
    }

    /** Build the NCCL init section when N is in the workload. */
    Json::Value BuildNcclInit()
    {
        Json::Value nccl;
        nccl["enabled"]        = true;
        nccl["cgaClusterSize"] = 2;
        nccl["netName"]        = "";
        return nccl;
    }

    /** Resolve copy_mode and copy_dst from the CE_type flat parameter. */
    std::expected<std::pair<std::string, std::string>, std::string> ResolveCopyMode(std::string const &ceType)
    {
        if (ceType == "H")
        {
            return std::pair { "CE", "HOST" };
        }
        if (ceType == "D")
        {
            return std::pair { "SM", "DEV" };
        }
        return std::unexpected(fmt::format("Invalid CE_type '{}'; expected 'H' or 'D'", ceType));
    }

    /** Build all workload launchers from the active workload letters and config. */
    std::expected<Json::Value, std::string> BuildWorkloadLaunchers(std::set<char> const &letters,
                                                                   double highPulseWidth,
                                                                   double lowPulseWidth,
                                                                   Ubergemm2WorkloadConfig const &config)
    {
        Json::Value launchers(Json::arrayValue);

        auto applyExtraFields = [&](Json::Value &launcher) {
            for (auto const &[key, value] : config.extraFields)
            {
                if (!launcher.isMember(key))
                {
                    launcher[key] = value;
                }
            }
        };

        if (letters.contains('G'))
        {
            Json::Value gemm;
            gemm["name"]        = "gemm_high";
            gemm["stream"]      = "GEMM";
            gemm["algotype"]    = "GEMM";
            gemm["pulse_width"] = highPulseWidth;
            gemm["libtype"]     = NormalizeLibToken(config.mmLib);
            gemm["datatype"]    = config.mmType;
            gemm["M"]           = config.mmM;
            gemm["M_per_sm"]    = config.mmMPerSm;
            gemm["N"]           = config.mmN;
            gemm["algo"]        = config.mmAlgo;
            applyExtraFields(gemm);
            launchers.append(std::move(gemm));

            Json::Value gemmIdle;
            gemmIdle["name"]        = "gemm_idle";
            gemmIdle["stream"]      = "GEMM";
            gemmIdle["algotype"]    = "IDLE";
            gemmIdle["pulse_width"] = lowPulseWidth;
            applyExtraFields(gemmIdle);
            launchers.append(std::move(gemmIdle));
        }

        if (letters.contains('C'))
        {
            auto copyModeResult = ResolveCopyMode(config.ceType);
            if (!copyModeResult)
            {
                return std::unexpected(copyModeResult.error());
            }
            auto const &[copyMode, copyDst] = *copyModeResult;

            Json::Value copy;
            copy["name"]        = "copy_high";
            copy["stream"]      = "COPY";
            copy["algotype"]    = "COPY";
            copy["pulse_width"] = highPulseWidth;
            copy["copy_mode"]   = copyMode;
            copy["copy_dst"]    = copyDst;
            copy["copy_buff"]   = config.ceSize;
            applyExtraFields(copy);
            launchers.append(std::move(copy));

            Json::Value copyIdle;
            copyIdle["name"]        = "copy_idle";
            copyIdle["stream"]      = "COPY";
            copyIdle["algotype"]    = "IDLE";
            copyIdle["pulse_width"] = lowPulseWidth;
            applyExtraFields(copyIdle);
            launchers.append(std::move(copyIdle));
        }

        if (letters.contains('N'))
        {
            Json::Value nccl;
            nccl["name"]           = "nccl_high";
            nccl["stream"]         = "NCCL";
            nccl["algotype"]       = "NCCL_COPY";
            nccl["pulse_width"]    = highPulseWidth;
            nccl["nccl_copy_mode"] = NormalizeLinkOrder(config.netLinkOrder);
            nccl["copy_buff"]      = config.netSize;
            applyExtraFields(nccl);
            launchers.append(std::move(nccl));

            Json::Value ncclIdle;
            ncclIdle["name"]        = "nccl_idle";
            ncclIdle["stream"]      = "NCCL";
            ncclIdle["algotype"]    = "IDLE";
            ncclIdle["pulse_width"] = lowPulseWidth;
            applyExtraFields(ncclIdle);
            launchers.append(std::move(ncclIdle));
        }

        return launchers;
    }

    /** Build the phase program from the active workload letters. */
    Json::Value BuildPhases(std::set<char> const &letters)
    {
        Json::Value phases(Json::arrayValue);

        // Phase 1: sync(edge) -- rising edge
        {
            Json::Value syncPhase;
            syncPhase["name"]         = "sync_rising";
            syncPhase["type"]         = "sync";
            syncPhase["desc"]["name"] = "edge";
            phases.append(std::move(syncPhase));
        }

        // Phase 2: work(high launchers)
        {
            Json::Value workPhase;
            workPhase["name"] = "high_work";
            workPhase["type"] = "work";
            Json::Value desc(Json::arrayValue);

            if (letters.contains('G'))
            {
                Json::Value item;
                item["stream"] = "GEMM";
                Json::Value workloads(Json::arrayValue);
                workloads.append("gemm_high");
                item["workload"] = std::move(workloads);
                desc.append(std::move(item));
            }
            if (letters.contains('C'))
            {
                Json::Value item;
                item["stream"] = "COPY";
                Json::Value workloads(Json::arrayValue);
                workloads.append("copy_high");
                item["workload"] = std::move(workloads);
                desc.append(std::move(item));
            }
            if (letters.contains('N'))
            {
                Json::Value item;
                item["stream"] = "NCCL";
                Json::Value workloads(Json::arrayValue);
                workloads.append("nccl_high");
                item["workload"] = std::move(workloads);
                desc.append(std::move(item));
            }

            workPhase["desc"] = std::move(desc);
            phases.append(std::move(workPhase));
        }

        // Phase 3: sync(edge) -- falling edge
        {
            Json::Value syncPhase;
            syncPhase["name"]         = "sync_falling";
            syncPhase["type"]         = "sync";
            syncPhase["desc"]["name"] = "edge";
            phases.append(std::move(syncPhase));
        }

        // Phase 4: work(idle launchers)
        {
            Json::Value workPhase;
            workPhase["name"] = "idle_work";
            workPhase["type"] = "work";
            Json::Value desc(Json::arrayValue);

            if (letters.contains('G'))
            {
                Json::Value item;
                item["stream"] = "GEMM";
                Json::Value workloads(Json::arrayValue);
                workloads.append("gemm_idle");
                item["workload"] = std::move(workloads);
                desc.append(std::move(item));
            }
            if (letters.contains('C'))
            {
                Json::Value item;
                item["stream"] = "COPY";
                Json::Value workloads(Json::arrayValue);
                workloads.append("copy_idle");
                item["workload"] = std::move(workloads);
                desc.append(std::move(item));
            }
            if (letters.contains('N'))
            {
                Json::Value item;
                item["stream"] = "NCCL";
                Json::Value workloads(Json::arrayValue);
                workloads.append("nccl_idle");
                item["workload"] = std::move(workloads);
                desc.append(std::move(item));
            }

            workPhase["desc"] = std::move(desc);
            phases.append(std::move(workPhase));
        }

        return phases;
    }

    /** Compute inner_loops: clamp(floor(freq), 10, UINT_MAX). */
    unsigned int ComputeInnerLoops(double freq)
    {
        double const clamped = std::clamp(std::floor(freq), 10.0, static_cast<double>(UINT_MAX));
        return static_cast<unsigned int>(clamped);
    }

} // anonymous namespace


std::expected<std::string, std::string> BuildUbergemm2WorkloadJson(Ubergemm2WorkloadConfig const &config)
{
    if (!std::isfinite(config.freq) || config.freq <= 0.0)
    {
        return std::unexpected(fmt::format("freq must be finite and positive, got {}", config.freq));
    }
    if (!std::isfinite(config.duty) || config.duty <= 0.0 || config.duty >= 1.0)
    {
        return std::unexpected(fmt::format("duty must be finite and in (0, 1), got {}", config.duty));
    }

    auto lettersResult = ParseWorkloadLetters(config.workload);
    if (!lettersResult)
    {
        return std::unexpected(lettersResult.error());
    }
    auto const &letters = *lettersResult;

    double const highPulseWidth = config.duty / config.freq;
    double const lowPulseWidth  = (1.0 - config.duty) / config.freq;
    bool const hasNccl          = letters.contains('N');

    // Build the root JSON object
    Json::Value root;

    // init section
    Json::Value init;

    if (hasNccl)
    {
        init["nccl"] = BuildNcclInit();
    }

    init["streams"] = BuildStreams(letters, config);

    // Sync launchers
    Json::Value syncLaunchers(Json::arrayValue);
    syncLaunchers.append(BuildEdgeSyncLauncher(hasNccl));
    init["sync_launchers"] = std::move(syncLaunchers);

    // Workload launchers
    auto launchersResult = BuildWorkloadLaunchers(letters, highPulseWidth, lowPulseWidth, config);
    if (!launchersResult)
    {
        return std::unexpected(launchersResult.error());
    }
    init["workload_launchers"] = std::move(*launchersResult);

    root["init"] = std::move(init);

    // workload section
    Json::Value workload;
    Json::Value repeat;
    repeat["loops"]    = ComputeInnerLoops(config.freq);
    repeat["check"]    = true;
    workload["repeat"] = std::move(repeat);
    workload["phases"] = BuildPhases(letters);
    root["workload"]   = std::move(workload);

    // recalc section
    if (config.dynamicAdj)
    {
        Json::Value recalc;
        Json::Value pulseResize;
        pulseResize["enabled"] = true;
        pulseResize["modulo"]  = 1;
        recalc["pulse_resize"] = std::move(pulseResize);
        root["recalc"]         = std::move(recalc);
    }

    // Serialize to string
    Json::StreamWriterBuilder writerBuilder;
    writerBuilder["indentation"] = "  ";
    return Json::writeString(writerBuilder, root);
}

std::expected<Ubergemm2WorkloadConfig, std::string> ParseFlatParamsToConfig(
    std::unordered_map<std::string, std::string> const &params)
{
    Ubergemm2WorkloadConfig config;

    // Known keys that are consumed
    static std::unordered_set<std::string> const knownKeys = {
        "workload",
        "freq",
        "duty",
        "MM_type",
        "MM_lib",
        "MM_sm_count",
        "MM_M",
        "MM_M_per_sm",
        "MM_N",
        "MM_algo",
        "CE_type",
        "CE_size",
        "NET_link_order",
        "NET_sm_count",
        "NET_size",
        "dynamic_adj",
        // CLI-only keys consumed by the runner but not by the JSON builder
        "time_to_run",
        "log",
        "seed",
        // Legacy keys that are silently consumed
        "max_workload",
        "MM_max_workload",
    };

    for (auto const &[key, value] : params)
    {
        if (key == "workload")
        {
            config.workload = value;
        }
        else if (key == "freq")
        {
            auto parsed = StrictParseDouble("freq", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            config.freq = *parsed;
        }
        else if (key == "duty")
        {
            auto parsed = StrictParseDouble("duty", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            config.duty = *parsed;
        }
        else if (key == "MM_type")
        {
            config.mmType = value;
        }
        else if (key == "MM_lib")
        {
            config.mmLib = value;
        }
        else if (key == "MM_sm_count")
        {
            return std::unexpected(fmt::format("MM_sm_count is not supported by ubergemm2 (got '{}'); the GEMM "
                                               "stream uses all SMs not assigned to other streams",
                                               value));
        }
        else if (key == "MM_M")
        {
            auto parsed = StrictParseInt("MM_M", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            if (*parsed < 0)
            {
                return std::unexpected(fmt::format("MM_M must be non-negative, got {}", *parsed));
            }
            config.mmM = *parsed;
        }
        else if (key == "MM_M_per_sm")
        {
            auto parsed = StrictParseInt("MM_M_per_sm", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            if (*parsed < 0)
            {
                return std::unexpected(fmt::format("MM_M_per_sm must be non-negative, got {}", *parsed));
            }
            config.mmMPerSm = *parsed;
        }
        else if (key == "MM_N")
        {
            auto parsed = StrictParseInt("MM_N", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            if (*parsed < 0)
            {
                return std::unexpected(fmt::format("MM_N must be non-negative, got {}", *parsed));
            }
            config.mmN = *parsed;
        }
        else if (key == "MM_algo")
        {
            config.mmAlgo = value;
        }
        else if (key == "CE_type")
        {
            config.ceType = value;
        }
        else if (key == "CE_size")
        {
            auto parsed = StrictParseInt("CE_size", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            if (*parsed < 0)
            {
                return std::unexpected(fmt::format("CE_size must be non-negative, got {}", *parsed));
            }
            config.ceSize = *parsed;
        }
        else if (key == "NET_link_order")
        {
            config.netLinkOrder = value;
        }
        else if (key == "NET_sm_count")
        {
            auto parsed = StrictParseInt("NET_sm_count", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            if (*parsed < 0)
            {
                return std::unexpected(fmt::format("NET_sm_count must be non-negative, got {}", *parsed));
            }
            config.netSmCount = *parsed;
        }
        else if (key == "NET_size")
        {
            auto parsed = StrictParseInt("NET_size", value);
            if (!parsed)
            {
                return std::unexpected(parsed.error());
            }
            if (*parsed < 0)
            {
                return std::unexpected(fmt::format("NET_size must be non-negative, got {}", *parsed));
            }
            config.netSize = *parsed;
        }
        else if (key == "dynamic_adj")
        {
            // Flag parameter: presence means true, empty value means true
            config.dynamicAdj = true;
        }
        else if (!knownKeys.contains(key))
        {
            log_debug("Unknown flat parameter '{}={}' passed through to extra fields", key, value);
            config.extraFields[key] = value;
        }
        // else: known but silently consumed keys (time_to_run, log, seed, max_workload, etc.)
    }

    return config;
}

} // namespace DcgmNs::MnDiag

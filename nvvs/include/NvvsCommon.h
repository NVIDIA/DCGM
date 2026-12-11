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

#include "DcgmError.h"
#include "DcgmLogging.h"
#include "Gpu.h"
#include "NvvsPluginResult.h"
#include <DcgmErrorThresholds.hpp>
#include <PluginStrings.h>
#include <fmt/format.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <sysexits.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define DEPRECATION_WARNING "NVVS has been deprecated. Please use dcgmi diag to invoke these tests."

#define NVVS_ENV_LOG_PREFIX "__NVVS_DBG"

/* Latched stop reasons shared by the scheduler and plugin workers. */
extern std::atomic_int32_t main_should_stop;

namespace DcgmNs::Nvvs
{
/** Reasons for stopping diagnostic work. Multiple reasons may be requested concurrently. */
enum class StopReason : int32_t
{
    ExternalCancellation = 1,
    GpuTemperature       = 2,
};

static_assert(std::atomic_int32_t::is_always_lock_free);

/** Atomically latch a stop reason. Safe to call from the NVVS signal handler.
 * @param[in] reason Reason to add without clearing existing requests.
 */
inline void RequestStop(StopReason reason) noexcept
{
    main_should_stop.fetch_or(static_cast<int32_t>(reason), std::memory_order_relaxed);
}

/** Check whether a stop reason has been requested.
 * @param[in] reason Reason to check.
 * @return True when the requested reason is latched.
 */
[[nodiscard]] inline bool HasStopReason(StopReason reason) noexcept
{
    return (main_should_stop.load(std::memory_order_relaxed) & static_cast<int32_t>(reason)) != 0;
}

/** Identify tests that may run after a GPU exceeds its maximum operating temperature.
 * @param[in] testName Exact diagnostic test name.
 * @return True for CPU EUD, NIC EUD, and CPU SDC.
 */
[[nodiscard]] inline constexpr bool CanRunAfterGpuTemperatureStop(std::string_view testName) noexcept
{
    return testName == CPU_EUD_TEST_NAME || testName == NIC_EUD_PLUGIN_NAME || testName == CPU_SDC_PLUGIN_NAME;
}

/** Check whether a test should stop, respecting the GPU temperature exemptions.
 * @param[in] testName Exact diagnostic test name.
 * @return True for a stop request that applies to the named test.
 */
[[nodiscard]] inline bool ShouldStopTest(std::string_view testName) noexcept
{
    auto const reasons = main_should_stop.load(std::memory_order_relaxed);
    return CanRunAfterGpuTemperatureStop(testName) ? (reasons & ~static_cast<int32_t>(StopReason::GpuTemperature)) != 0
                                                   : reasons != 0;
}
} // namespace DcgmNs::Nvvs

/* MAIN_RET_? #define of the error to return or MAIN_RET_OK if no errors have occured */
extern int mainReturnCode;

/* Each suite adds additional tests to the previous level with XLONG being the superset */
enum suiteNames_enum
{
    NVVS_SUITE_CUSTOM,
    NVVS_SUITE_QUICK,
    NVVS_SUITE_MEDIUM,
    NVVS_SUITE_LONG,
    NVVS_SUITE_PRODUCTION_TESTING,
    NVVS_SUITE_XLONG,
};


/* Logfile output types */
enum logFileType_enum
{
    NVVS_LOGFILE_TYPE_JSON,  /* JSON data without line breaks */
    NVVS_LOGFILE_TYPE_TEXT,  /* Indented plain text */
    NVVS_LOGFILE_TYPE_BINARY /* Binary log format */
    /* Note if you add values here, you must change the ranges where this
     * is used in tp->AddDouble(). Currently NvidiaValidationSuite.cpp */
};

// nvvsPluginGpuResults: map GPU IDs to the NVVS Plugin result for the GPU (i.e. Pass | Fail | Warn | Skip)
typedef std::map<unsigned int, nvvsPluginResult_t> nvvsPluginGpuResults_t;

// nvvsPluginGpuMessages: map GPU IDs to vector of (string) messages for that GPU
typedef std::map<unsigned int, std::vector<std::string>> nvvsPluginGpuMessages_t;
typedef std::map<unsigned int, std::vector<DcgmError>> nvvsPluginGpuErrors_t;
using nvvsPluginEntityMsgs_t    = std::map<dcgmGroupEntityPair_t, std::vector<std::string>>;
using nvvsPluginEntityErrors_t  = std::map<dcgmGroupEntityPair_t, std::vector<dcgmDiagError_v1>>;
using nvvsPluginEntityResults_t = std::map<dcgmGroupEntityPair_t, nvvsPluginResult_t>;

class NvvsCommon
{
public:
    NvvsCommon();
    NvvsCommon(const NvvsCommon &)            = delete;
    NvvsCommon &operator=(const NvvsCommon &) = delete;
    NvvsCommon(NvvsCommon &&)                 = delete;
    NvvsCommon &operator=(NvvsCommon &&)      = delete;
    void SetStatsPath(const std::string &statsPath);

    std::string logFile;                            /* file prefix for statistics */
    std::optional<std::string> statsPrefix;         //!< Command-line statistics prefix, overriding configuration.
    std::string m_statsPath;                        /* Path where statistics files should be saved */
    logFileType_enum logFileType;                   /* format for statistics to log */
    bool parse;                                     /* output parseable format */
    bool quietMode;                                 /* quiet mode prints no output to the console, all results
                                                     * are available via logs or return code only */
    bool serialize;                                 /* serialize tests that would normally be parallel */
    bool overrideMinMax;                            /* override parm min/max values */
    bool verbose;                                   /* enable verbose metric reporting */
    bool requirePersistenceMode;                    /* require persistence mode to be enabled (default true) */
    bool configless;                                /* enable configless operation */
    bool statsOnlyOnFail;                           /* enable output of statistics files only on an failure */
    unsigned long long errorMask;                   /* error mask for inforom */
    std::string pluginPath;                         /* Path given in command line for plugins */
    std::set<std::string, std::less<>> desiredTest; /* Specific test(s) asked for on the command line */
    bool isEudOnly;                                 /* True if user requested ONLY EUD via -r eud */
    std::string indexString;                        /* A potentially comma-separated list of GPUs to run NVVS on */
    std::string fakegpusString;                     /* run diagnostics on fake gpus only */
    std::string parmsString;                        /* unparsed subtest parameters */
    unsigned int matrixSeed = 10; //!< Hostengine's default seed; explicit diagnostic parameters take precedence.
    std::map<std::string, std::map<std::string, std::string>> parms; /* test parameters to set from the command line */
    std::string dcgmHostname;                                        /* Host name where DCGM is running */
    uint64_t clocksEventIgnoreMask;                                  // Mask of clocks event reasons to ignore.
    bool failEarly;             // enable failure checks throughout test rather than at the end so we stop test sooner
    uint64_t failCheckInterval; /* how often failure checks should occur when running tests (in seconds). Only
                                       applies if failEarly is enabled. */
    unsigned int currentIteration;      /* the current iteration of the diagnostic being executed.
                                           See dcgmi/CommandLineParser.h */
    unsigned int totalIterations;       /* the total number of iterations of the diagnostic that will run. */
    std::string entityIds;              // Comma-separated list of entity ids.
    int channelFd;                      // A file description used to send back response to caller.
    unsigned int diagResponseVersion;   // The version of diag response to be returned via channel-fd.
    bool rerunAsRoot;                   // Flag indicating if this round is the second attemping or not.
    unsigned int watchFrequency;        // The watch frequency for fields being watched
    std::string ignoreErrorCodesString; // String of error codes to be ignored on different entities
    std::map<dcgmGroupEntityPair_t, std::unordered_set<unsigned int>>
        parsedIgnoreErrorCodes;                      // String of error codes to be ignored on different entities
    bool hangDetectDisable;                          // Flag indicating if hang detect is disabled
    unsigned int hangDetectExpirySec;                // The hang detect expiry in seconds
    bool genericMode;                                // true if the user has requested generic mode
    DcgmNs::ErrorThresholds::Loader errorThresholds; // Thresholds loaded from the DCGM error-threshold YAML file.

private:
    static unsigned int constexpr DEFAULT_WATCH_FREQUENCY_IN_MICROSECONDS { 5000000 };
    static unsigned int constexpr DEFAULT_HANG_DETECT_EXPIRY_SEC { 600 };
};

std::string GetTestDisplayName(dcgmPerGpuTestIndices_t testIndex);
dcgmPerGpuTestIndices_t GetTestIndex(const std::string &testName);
dcgmDiagResult_t NvvsPluginResultToDiagResult(nvvsPluginResult_enum nvvsResult);
nvvsPluginResult_t DcgmResultToNvvsResult(dcgmDiagResult_t const result);

/**
 * Return a human-readable name for an NVVS plugin result.
 *
 * @param[in] result Plugin result to convert.
 *
 * @return `"PASS"`, `"WARN"`, `"FAIL"`, or `"SKIP"` for the corresponding
 *         result, or `"UNKNOWN"` for an unrecognized value. The returned view
 *         refers to a static string literal and is valid for the program's
 *         lifetime.
 */
std::string_view NvvsPluginResultToString(nvvsPluginResult_t result);

/**
 * Common formatter for test-end logging.
 *
 * @param[in] testName   Display name of the test (e.g. `"CUDA Main Library"`); callers must use the same name in
 *                       the matching `Test {} start` log line.
 * @param[in] result     Final result of the test; shown as a human-readable string.
 * @param[in] duration   Elapsed time of the test, measured by the caller; shown as ms.
 * @param[in] configless `true` when NVVS is running in configless mode.
 *
 * @return The formatted log message, intended for `log_info("{}", …)` so source-location capture stays at the
 *         caller.
 *
 * @note Does not throw under normal operation; may throw `std::bad_alloc` if string formatting cannot allocate.
 */
[[nodiscard]] inline std::string FormatTestEndMessage(std::string_view testName,
                                                      nvvsPluginResult_t result,
                                                      std::chrono::milliseconds duration,
                                                      bool configless)
{
    std::chrono::duration<double> const seconds = duration;
    return fmt::format("Test {} had result {}. Duration {:.3f}s. Configless is {}",
                       testName,
                       NvvsPluginResultToString(result),
                       seconds.count(),
                       configless);
}

/**
 * Value the DCGM error-threshold YAML file declares for a threshold.
 *
 * @param[in] name Name of the threshold entry.
 *
 * @return The declared value, or 0.0 when the file declares no such threshold.
 */
[[nodiscard]] inline double ErrorThresholdValue(NvvsCommon const &nvvsCommon, std::string_view name)
{
    return nvvsCommon.errorThresholds.GetThresholdValueByName(name);
}

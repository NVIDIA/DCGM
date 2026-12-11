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

#include "DcgmDiagManager.h"
#include "DcgmCoreProxy.h"

#include <ChildProcess/ChildProcess.hpp>
#include <ChildProcess/ChildProcessBuilder.hpp>
#include <ChildProcess/IoContext.hpp>
#include <DcgmDiagCommon.h>
#include <DcgmError.h>
#include <DcgmResourceHandle.h>
#include <DcgmStringHelpers.h>
#include <DcgmUtilities.h>
#include <Defer.hpp>
#include <EntityListHelpers.h>
#include <FileHandle.hpp>
#include <NvvsCommon.h>
#include <NvvsExitCode.h>
#include <NvvsStructs.h>
#include <UniquePtrUtil.h>
#include <UserCredentials.hpp>
#include <dcgm_config_structs.h>
#include <dcgm_core_structs.h>
#include <dcgm_structs.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <iterator>
#include <ranges>
#include <sstream>
#include <sys/epoll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#define NVVS_CHANNEL_FD 3

namespace
{
constexpr unsigned int c_diagnosticMatrixSeeds[] { 10, 20, 30, 40 };

std::optional<std::string> GetServiceAccount(DcgmCoreProxy const &proxy)
{
    std::string serviceAccount;
    if (auto ret = proxy.GetServiceAccount(serviceAccount); ret == DCGM_ST_OK)
    {
        if (serviceAccount.empty())
        {
            return std::nullopt;
        }
        DCGM_LOG_DEBUG << fmt::format("GetServiceAccount result: {}", serviceAccount);
        return serviceAccount;
    }
    else
    {
        DCGM_LOG_DEBUG << fmt::format("GetServiceAccount error: ({}) {}.", ret, errorString(ret));
    }

    return std::nullopt;
}

std::string SanitizedString(std::string const &str)
{
    std::string sanitized;
    sanitized.reserve(str.size());
    std::transform(str.begin(), str.end(), std::back_inserter(sanitized), [](char c) {
        if (c == '\n')
        {
            return '\t';
        }
        return c;
    });
    return sanitized;
}

bool NeedsMigHierarchy(std::string_view entityIds)
{
    for (auto const tokenView : DcgmNs::Split(entityIds, ','))
    {
        std::string const token = DcgmNs::Trim(tokenView);
        if (token.empty())
        {
            continue;
        }
        if (token.contains('/'))
        {
            return true;
        }
        for (auto const prefix : DcgmNs::EntityPrefixes::MigPrefixes)
        {
            if (token.starts_with(prefix))
            {
                return true;
            }
        }
    }
    return false;
}

std::chrono::seconds GetHeartbeatTimeout()
{
    auto constexpr defaultTimeout = std::chrono::seconds(600);
    if (auto value = std::getenv("DCGM_DIAG_HEARTBEAT_TIMEOUT_SEC"); value)
    {
        try
        {
            auto timeoutSec = std::stoi(value);
            if (timeoutSec <= 0)
            {
                log_error("DCGM_DIAG_HEARTBEAT_TIMEOUT_SEC value must be greater than 0: {}", timeoutSec);
                return defaultTimeout;
            }
            return std::chrono::seconds(timeoutSec);
        }
        catch (std::exception &e)
        {
            log_error("Invalid DCGM_DIAG_HEARTBEAT_TIMEOUT_SEC value: {}", e.what());
        }
    }
    return defaultTimeout;
}

bool IsDirectNicEudRequest(dcgmRunDiag_v12 const &drd)
{
    if (drd.validate != DCGM_POLICY_VALID_NONE)
    {
        return false;
    }

    bool sawNicEud = false;
    for (auto const &testName : drd.testNames)
    {
        if (testName[0] == '\0')
        {
            break;
        }
        if (!DcgmNs::EqualsAsciiCaseInsensitive(std::string_view(testName), NIC_EUD_PLUGIN_NAME))
        {
            return false;
        }
        sawNicEud = true;
    }

    return sawNicEud;
}

} // namespace

/*****************************************************************************/
DcgmDiagManager::DcgmDiagManager(dcgmCoreCallbacks_t &dcc, UserCredentialsOpsAnyValue userCredentialsOps)
    : m_nvvsPath(GetNvvsBinPath())
    , m_mutex(0)
    , m_nvvsPID(-1)
    , m_ticket(0)
    , m_childProcessHandle(0)
    , m_coreProxy(dcc)
    , m_amShuttingDown(false)
    , m_userCredentialsOps(std::move(userCredentialsOps))
{}

DcgmDiagManager::~DcgmDiagManager()
{
    DcgmLockGuard lock(&m_mutex);
    m_amShuttingDown = true;

    // Clean up any running child process
    if (m_childProcessHandle != 0)
    {
        log_debug("Cleaning up leftover nvvs process with pid {}", m_nvvsPID);

        if (m_nvvsPID >= 0)
        {
            KillActiveNvvs((unsigned int)-1); // don't stop until it's dead
        }

        dcgm_mutex_unlock(&m_mutex);
        m_coreProxy.ChildProcessDestroy(m_childProcessHandle, 0);
        dcgm_mutex_lock(&m_mutex);

        m_childProcessHandle = 0;
        m_nvvsPID            = -1;
    }

    // The lock guard above will obey RAII. m_mutex will be destructed with this instance.
    // coverity[missing_unlock: FALSE]
}

dcgmReturn_t DcgmDiagManager::KillActiveNvvs(unsigned int maxRetries)
{
    // maxRetries * 4 seconds for each retry = 40 seconds.
    // EUD will take at most 20 seconds to stop.
    // Add some buffer to account for any other overhead.
    static std::chrono::seconds constexpr SIGTERM_RETRY_DELAY = std::chrono::seconds(4);
    static unsigned int constexpr MAX_SIGTERM_ATTEMPTS        = 10;

    pid_t childPid                   = m_nvvsPID;
    unsigned int kill_count          = 0;
    bool sigkilled                   = false;
    ChildProcessHandle_t childHandle = m_childProcessHandle;
    bool processExists               = true;
    dcgmReturn_t ret                 = DCGM_ST_OK;

    assert(m_mutex.Poll() == DCGM_MUTEX_ST_LOCKEDBYME);

    // First check if we have a valid child process handle
    if (childHandle == 0 || childPid < 0)
    {
        log_debug("No active NVVS process to kill (handle={}; pid={})", childHandle, childPid);
        return DCGM_ST_OK;
    }

    while (kill_count <= maxRetries && processExists)
    {
        // Try to get process status
        dcgmChildProcessStatus_v1 status = {};
        status.version                   = dcgmChildProcessStatus_version1;

        // First check if the process is still running
        dcgm_mutex_unlock(&m_mutex);
        ret = m_coreProxy.ChildProcessGetStatus(childHandle, status);
        dcgm_mutex_lock(&m_mutex);

        if (ret != DCGM_ST_OK || !status.running)
        {
            log_debug("NVVS process {} is no longer running", childPid);
            processExists = false;
            break;
        }

        // As long as the process exists, keep killing it
        if (kill_count < MAX_SIGTERM_ATTEMPTS)
        {
            dcgm_mutex_unlock(&m_mutex);
            ret = m_coreProxy.ChildProcessStop(childHandle, false); // false = use SIGTERM
            dcgm_mutex_lock(&m_mutex);

            log_debug("Sending SIGTERM to process {}: {}", childPid, errorString(ret));
            if (ret != DCGM_ST_OK)
            {
                log_error("Failed to send SIGTERM to process {}: {}", childPid, errorString(ret));
            }
        }
        else
        {
            // Escalate to SIGKILL if SIGTERM is not working
            if (sigkilled == false)
            {
                log_error("Unable to kill NVVS pid {} with {} SIGTERM attempts, escalating to SIGKILL",
                          childPid,
                          MAX_SIGTERM_ATTEMPTS);
            }

            dcgm_mutex_unlock(&m_mutex);
            ret = m_coreProxy.ChildProcessStop(childHandle, true); // true = use SIGKILL
            dcgm_mutex_lock(&m_mutex);

            if (ret != DCGM_ST_OK)
            {
                log_error("Failed to send SIGKILL to process {}: {}", childPid, errorString(ret));
            }

            sigkilled = true;
        }

        dcgm_mutex_unlock(&m_mutex);
        if (kill_count == 0)
        {
            // Only yield on first attempt, perhaps the process exits quickly
            std::this_thread::yield();
        }
        else
        {
            // Sleep on subsequent retry attempts
            // The lock was just released.
            // coverity[sleep: FALSE]
            std::this_thread::sleep_for(SIGTERM_RETRY_DELAY);
        }
        dcgm_mutex_lock(&m_mutex);
        kill_count++;
    }

    if (kill_count >= maxRetries && processExists)
    {
        // Child process died and may not resume hostengine (EUD only?)
        // Resume request may block, temporary release of lock.
        dcgm_mutex_unlock(&m_mutex);
        dcgmReturn_t dcgmReturn = PauseResumeHostEngine(false); // Resume hostengine
        dcgm_mutex_lock(&m_mutex);

        if (dcgmReturn != DCGM_ST_OK)
        {
            log_error("Unable to resume engine, error: {}", dcgmReturn, errorString(dcgmReturn));
            // m_mutex is locked
            // coverity[missing_unlock: FALSE]
            return dcgmReturn;
        }

        log_error("Giving up attempting to kill NVVS process {} after {} retries", childPid, maxRetries);
        // m_mutex is (still) locked
        // coverity[missing_unlock: FALSE]
        return DCGM_ST_CHILD_NOT_KILLED;
    }

    // The launching thread still needs the handle to wait for the child and retrieve its exit status.
    // m_mutex is (still) locked
    // coverity[missing_unlock: FALSE]
    return DCGM_ST_OK;
}

/*****************************************************************************/
std::string DcgmDiagManager::GetNvvsBinPath()
{
    std::string nvvsBinPath, cmd;
    const char *value;
    int result;

    // Default NVVS binary path
    cmd = "/usr/libexec/datacenter-gpu-manager-4/nvvs";

    // Check for NVVS binary path enviroment variable
    value = std::getenv("NVVS_BIN_PATH");
    if (value != NULL)
    {
        nvvsBinPath = std::string(value) + "/nvvs";
        // Check if file exists
        result = access(nvvsBinPath.c_str(), F_OK);
        if (result == 0)
        {
            cmd = std::move(nvvsBinPath);
            DCGM_LOG_DEBUG << "The new NVVS binary path is: " << cmd;
            return cmd;
        }
        else
        {
            DCGM_LOG_WARNING << "Ignoring specified NVVS binary path " << value
                             << " because the file cannot be accessed.";
        }
    }
    return cmd;
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::EnforceGPUConfiguration(unsigned int gpuId, dcgm_connection_id_t connectionId)
{
    dcgm_config_msg_enforce_gpu_v1 msg;
    dcgmReturn_t dcgmReturn;

    memset(&msg, 0, sizeof(msg));
    msg.header.length       = sizeof(msg);
    msg.header.moduleId     = DcgmModuleIdConfig;
    msg.header.subCommand   = DCGM_CONFIG_SR_ENFORCE_GPU;
    msg.header.connectionId = connectionId;
    msg.header.version      = dcgm_config_msg_enforce_gpu_version;
    msg.gpuId               = gpuId;

    dcgmReturn = m_coreProxy.SendModuleCommand(&msg);

    if (dcgmReturn != DCGM_ST_OK)
    {
        log_error("ProcessModuleCommand returned {}.", (int)dcgmReturn);
        for (unsigned int i = 0; i < msg.numStatuses; i++)
        {
            log_error("Error in Enforcing Configuration. API Err Code: {} "
                      "GPU ID: {} Field ID: {} Additional Error Code: {}",
                      dcgmReturn,
                      msg.statuses[i].gpuId,
                      msg.statuses[i].fieldId,
                      msg.statuses[i].errorCode);
        }
    }
    else
    {
        /* Log that enforcing of configuration is successful */
        log_info("After safe reset, configuration enforced successfully for GPU ID {}", gpuId);
        return dcgmReturn;
    }

    log_info("Configuration enforced successfully for GPU ID {}", gpuId);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::AddRunOptions(std::vector<std::string> &cmdArgs, dcgmRunDiag_v12 *drd) const
{
    std::string testParms;
    std::string testNames;
    bool runsDiagnostic = false;

    // Tests to run
    for (unsigned int i = 0; i < DCGM_MAX_TEST_NAMES && drd->testNames[i][0] != '\0'; i++)
    {
        if (testNames.size() > 0)
            testNames += ",";
        testNames += drd->testNames[i];

        auto const compareTestName = GetCompareTestName(drd->testNames[i]);
        runsDiagnostic = runsDiagnostic || compareTestName == DIAGNOSTIC_PLUGIN_NAME || compareTestName == "long"
                         || compareTestName == "xlong" || compareTestName == "production_testing"
                         || compareTestName == GetCompareTestName(DIAGNOSTIC_PLUGIN_CATEGORY);
    }

    cmdArgs.push_back("--specifiedtest");
    if (testNames.size() > 0)
    {
        cmdArgs.push_back(std::move(testNames));
    }
    else
    {
        switch (drd->validate)
        {
            case DCGM_POLICY_VALID_SV_SHORT:
                cmdArgs.push_back("short");
                break;
            case DCGM_POLICY_VALID_SV_MED:
                cmdArgs.push_back("medium");
                break;
            case DCGM_POLICY_VALID_SV_LONG:
                cmdArgs.push_back("long");
                runsDiagnostic = true;
                break;
            case DCGM_POLICY_VALID_SV_XLONG:
                cmdArgs.push_back("xlong");
                runsDiagnostic = true;
                break;
            default:
                log_error("Bad drd->validate {}", drd->validate);
                return DCGM_ST_BADPARAM;
        }
    }

    // Test parameters
    for (unsigned int i = 0; i < DCGM_MAX_TEST_PARMS && drd->testParms[i][0] != '\0'; i++)
    {
        if (testParms.size() > 0)
            testParms += ";";
        testParms += drd->testParms[i];
    }

    std::vector<std::string> parameters;
    dcgmTokenizeString(testParms, ";", parameters);
    bool const hasMatrixSeedParameter = std::ranges::any_of(parameters, [](std::string const &parameter) {
        auto const dot = parameter.find('.');
        return dot != std::string::npos && GetCompareTestName(parameter.substr(0, dot)) == DIAGNOSTIC_PLUGIN_NAME
               && parameter.substr(dot + 1).starts_with(DIAGNOSTIC_STR_MATRIX_SEED "=");
    });
    if (runsDiagnostic && !hasMatrixSeedParameter)
    {
        // Rotate per command attempt, so a failed launch can consume a seed.
        auto const seedIndex = m_nextMatrixSeedIndex.fetch_add(1, std::memory_order_relaxed);
        auto const seed      = c_diagnosticMatrixSeeds[seedIndex % std::size(c_diagnosticMatrixSeeds)];
        cmdArgs.push_back("--matrix-seed");
        cmdArgs.push_back(std::to_string(seed));
    }

    if (testParms.size() > 0)
    {
        cmdArgs.push_back("--parameters");
        cmdArgs.push_back(std::move(testParms));
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmDiagManager::AddConfigFile(dcgmRunDiag_v12 *drd,
                                            std::vector<std::string> &cmdArgs,
                                            ConfigFileGuard &configFileGuard) const
{
    static const unsigned int MAX_RETRIES = 3;
    configFileGuard.reset();

    size_t configFileContentsSize = strnlen(drd->configFileContents, sizeof(drd->configFileContents));

    if (configFileContentsSize > 0)
    {
        char fileName[] = "/tmp/tmp-dcgm-XXXXXX";
        int fd          = -1;

        for (unsigned int retries = 0; retries < MAX_RETRIES && fd == -1; retries++)
        {
            // mkstemp creates the file with permissions 0600 (read+write for owner only),
            // so no explicit chmod is needed.
            // coverity[secure_temp]
            fd = mkstemp(fileName);
        }

        if (fd == -1)
        {
            DCGM_LOG_ERROR << "Couldn't create a temporary configuration file for NVVS: " << std::strerror(errno);
            return DCGM_ST_GENERIC_ERROR;
        }

        // Guard: unlink the file on any error path after this point except for the success path where the
        // ConfigFileCleanupType is moved to the caller object and disarmed locally
        ConfigFileCleanupType configFileCleanup(
            [configFilePath = std::string(fileName)]() { unlink(configFilePath.c_str()); });

        int writeRet = DcgmNs::Utils::WriteAll(fd, drd->configFileContents, configFileContentsSize);
        close(fd);
        if (writeRet != 0)
        {
            DCGM_LOG_ERROR << "Failed to write the temporary configuration file for NVVS: " << std::strerror(writeRet);
            return DCGM_ST_GENERIC_ERROR;
        }
        // Adjust file permissions
        if (auto serviceAccount = GetServiceAccount(m_coreProxy); serviceAccount.has_value())
        {
            if (auto cred = m_userCredentialsOps.GetUserCredentials((*serviceAccount).c_str()); cred.has_value())
            {
                if (chown(fileName, (*cred).uid, (*cred).gid) != 0)
                {
                    auto const err = errno;

                    DCGM_LOG_ERROR << fmt::format(
                        "The service account {} is specified, but it's impossible to set permissions for the file '{}'"
                        ". chown returned ({}) {}",
                        *serviceAccount,
                        fileName,
                        err,
                        strerror(err));

                    throw std::system_error(
                        std::error_code(err, std::generic_category()),
                        fmt::format("Unable to change permissions for the configuration file {}", fileName));
                }
            }
            else
            {
                DCGM_LOG_ERROR << fmt::format(
                    "The service account {} is specified, but there is not such user in the system."
                    " Unable to set permissions for the file {}",
                    (*serviceAccount),
                    fileName);

                return DCGM_ST_GENERIC_ERROR;
            }
        }
        else
        {
            DCGM_LOG_DEBUG << fmt::format(
                "Service account is not specified. Skipping permissions adjustments for the config file {}", fileName);
        }

        cmdArgs.push_back("--config");
        cmdArgs.push_back(fileName);
        configFileGuard = std::move(configFileCleanup);
        configFileCleanup.Disarm();
    }
    else
    {
        cmdArgs.push_back("--configless");
    }

    return DCGM_ST_OK;
}

namespace
{
static constexpr char const *NVVS_HANGDETECT_DISABLE    = "NVVS_HANGDETECT_DISABLE";
static constexpr char const *NVVS_HANGDETECT_EXPIRY_SEC = "NVVS_HANGDETECT_EXPIRY_SEC";
} // namespace

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::AddMiscellaneousNvvsOptions(std::vector<std::string> &cmdArgs,
                                                          dcgmRunDiag_v12 *drd,
                                                          std::string const &fakeGpuIds,
                                                          std::string const &entityIds,
                                                          std::string_view statsPath) const
{
    if (drd->flags & DCGM_RUN_FLAGS_STATSONFAIL)
    {
        cmdArgs.push_back("--statsonfail");
    }

    if (drd->flags & DCGM_RUN_FLAGS_VERBOSE)
    {
        cmdArgs.push_back("-v");
    }

    if (!statsPath.empty())
    {
        cmdArgs.push_back("--statspath");
        cmdArgs.emplace_back(statsPath);
    }

    // DcgmModuleDiag validates nonempty drd->statsPrefix with IsValidDiagFilename before dispatch.
    // Other callers must uphold the same filename-validation precondition.
    if (drd->statsPrefix[0] != '\0')
    {
        cmdArgs.push_back("--stats-prefix");
        cmdArgs.emplace_back(drd->statsPrefix);
    }

    // Gpu ids
    if (!fakeGpuIds.empty())
    {
        cmdArgs.push_back("-f");
        cmdArgs.push_back(fakeGpuIds);
    }
    else if (entityIds.size())
    {
        cmdArgs.push_back("--entity-id");
        cmdArgs.push_back(entityIds);
    }

    // Logging severity
    if (drd->debugLevel != DCGM_INT32_BLANK)
    {
        cmdArgs.push_back("-d");
        cmdArgs.push_back(std::string(LoggingSeverityToString(drd->debugLevel, DCGM_LOGGING_DEFAULT_NVVS_SEVERITY)));
    }

    // Plugin path
    const char *pluginDir = getenv(NVVS_PLUGIN_DIR);
    if (pluginDir)
    {
        cmdArgs.push_back("-p");
        cmdArgs.push_back(std::string(pluginDir));
    }

    if (drd->clocksEventMask[0] != '\0')
    {
        cmdArgs.push_back("--clocksevent-mask");
        cmdArgs.push_back(std::string(drd->clocksEventMask));
    }

    if (drd->flags & DCGM_RUN_FLAGS_FAIL_EARLY)
    {
        cmdArgs.push_back("--fail-early");
        if (drd->failCheckInterval)
        {
            cmdArgs.push_back("--check-interval");
            char buf[30];
            snprintf(buf, sizeof(buf), "%u", drd->failCheckInterval);
            cmdArgs.push_back(std::string(buf));
        }
    }

    if (drd->totalIterations > 1)
    {
        cmdArgs.push_back("--current-iteration");
        cmdArgs.push_back(fmt::format("{}", drd->currentIteration));
        cmdArgs.push_back("--total-iterations");
        cmdArgs.push_back(fmt::format("{}", drd->totalIterations));
    }

    unsigned int constexpr DEFAULT_WATCH_FREQUENCY_IN_MICROSECONDS { 5000000 };
    if (drd->watchFrequency > 0 && drd->watchFrequency != DEFAULT_WATCH_FREQUENCY_IN_MICROSECONDS)
    {
        cmdArgs.push_back("--watch-frequency");
        cmdArgs.push_back(fmt::format("{}", drd->watchFrequency));
    }

    if (strlen(drd->ignoreErrorCodes) > 0)
    {
        cmdArgs.push_back("--ignoreErrorCodes");
        cmdArgs.push_back(fmt::format("{}", drd->ignoreErrorCodes));
    }

    if (getenv(NVVS_HANGDETECT_DISABLE) != nullptr)
    {
        cmdArgs.push_back("--noHangDetect");
    }
    else if (auto const hangDetectExpirySec = std::getenv(NVVS_HANGDETECT_EXPIRY_SEC); hangDetectExpirySec != nullptr)
    {
        unsigned int expirySec {};
        auto const [_, ec]
            = std::from_chars(hangDetectExpirySec, hangDetectExpirySec + std::strlen(hangDetectExpirySec), expirySec);
        if (ec != std::errc())
        {
            log_warning("Invalid {} value '{}'. Must be a non-negative number.",
                        NVVS_HANGDETECT_EXPIRY_SEC,
                        hangDetectExpirySec);
        }
        else
        {
            cmdArgs.push_back("--hangDetectExpirySec");
            cmdArgs.push_back(fmt::format("{}", expirySec));
        }
    }

    std::string checksum;
    if (auto const ret = m_coreProxy.GetErrorThresholdsChecksum(checksum); ret != DCGM_ST_OK || checksum.empty())
    {
        log_error("Could not get a usable error-threshold checksum ({}). Refusing to run the diagnostic, because "
                  "nvvs cannot verify that it loads the same error-threshold file as the host engine.",
                  ret != DCGM_ST_OK ? errorString(ret) : "the checksum is empty");
        return ret != DCGM_ST_OK ? ret : DCGM_ST_GENERIC_ERROR;
    }

    cmdArgs.push_back("--error-thresholds-checksum");
    cmdArgs.push_back(std::move(checksum));

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::CreateNvvsCommand(std::vector<std::string> &cmdArgs,
                                                dcgmRunDiag_v12 *drd,
                                                unsigned int diagResponseVersion,
                                                ConfigFileGuard &configFileGuard,
                                                std::string const &fakeGpuIds,
                                                std::string const &entityIds,
                                                ExecuteWithServiceAccount useServiceAccount,
                                                std::string_view statsPath)
{
    dcgmReturn_t ret;

    // Ensure given vector is empty
    if (!cmdArgs.empty())
    {
        return DCGM_ST_BADPARAM;
    }
    // Reserve enough space for args
    cmdArgs.reserve(25);

    cmdArgs.push_back(m_nvvsPath);
    cmdArgs.push_back("--channel-fd");
    cmdArgs.push_back(std::to_string(NVVS_CHANNEL_FD));
    cmdArgs.push_back("--response-version");
    cmdArgs.push_back(std::to_string(diagResponseVersion));

    if (useServiceAccount == ExecuteWithServiceAccount::No)
    {
        cmdArgs.push_back("--rerun-as-root");
    }

    if ((ret = AddDebugLogFile(cmdArgs, *drd, useServiceAccount)) != DCGM_ST_OK)
    {
        return ret;
    }

    ret = AddRunOptions(cmdArgs, drd);
    if (ret != DCGM_ST_OK)
    {
        return ret;
    }

    if ((ret = AddConfigFile(drd, cmdArgs, configFileGuard)) != DCGM_ST_OK)
    {
        // Failure logged in AddConfigFile()
        return ret;
    }

    if ((ret = AddMiscellaneousNvvsOptions(cmdArgs, drd, fakeGpuIds, entityIds, statsPath)) != DCGM_ST_OK)
    {
        // Failure logged in AddMiscellaneousNvvsOptions()
        return ret;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::PerformNVVSExecute(std::string *stdoutStr,
                                                 std::string *stderrStr,
                                                 dcgmRunDiag_v12 *drd,
                                                 DcgmDiagResponseWrapper &response,
                                                 dcgm_connection_id_t connectionId,
                                                 std::string const &fakeGpuIds,
                                                 std::string const &entityIds,
                                                 ExecuteWithServiceAccount useServiceAccount,
                                                 std::string_view statsPath)
{
    std::vector<std::string> args;
    ConfigFileGuard configFileGuard;

    if (auto const ret = CreateNvvsCommand(
            args, drd, response.GetVersion(), configFileGuard, fakeGpuIds, entityIds, useServiceAccount, statsPath);
        ret != DCGM_ST_OK)
    {
        return ret;
    }

    return PerformExternalCommand(args, response, connectionId, stdoutStr, stderrStr, useServiceAccount);
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::PerformDummyTestExecute(std::string *stdoutStr, std::string *stderrStr)
{
    std::vector<std::string> args;
    std::unique_ptr<dcgmDiagResponse_v12> responseUptr = std::make_unique<dcgmDiagResponse_v12>();
    DcgmDiagResponseWrapper response;

    response.SetVersion(responseUptr.get());
    args.emplace_back("dummy");
    return PerformExternalCommand(args, response, 0, stdoutStr, stderrStr);
}

/****************************************************************************/
uint64_t DcgmDiagManager::GetTicket()
{
    // It is assumed that the calling thread has locked m_mutex so we can safely modify shared variables
    m_ticket += 1;
    return m_ticket;
}

/****************************************************************************/
void DcgmDiagManager::UpdateRunningNvvsState(pid_t value,
                                             uint64_t myTicket,
                                             std::optional<dcgm_connection_id_t> connectionId)
{
    DcgmLockGuard lock(&m_mutex);
    // Check to see if another thread has updated the pid
    if (myTicket != m_ticket)
    {
        // If another thread has updated the PID, do not update the pid
        return;
    }
    m_connectionId = connectionId;
    m_nvvsPID      = value;
}

static unsigned int GetStructVersion(std::span<std::byte> data)
{
    // Get the version from the first four bytes of data. If data
    // is smaller than expected, return a blank value.
    if (data.size() < sizeof(unsigned int))
    {
        return DCGM_INT32_BLANK;
    }

    unsigned int version;
    std::memcpy(&version, data.data(), sizeof(version));
    return version;
}

static void PrintDiagStatus(dcgmDiagStatus_v1 const &diagStatus)
{
    std::stringstream diagStatusStr;
    diagStatusStr << "version " << diagStatus.version << "\ttotalTests " << diagStatus.totalTests << "\tcompletedTests "
                  << diagStatus.completedTests << "\tplugin name " << diagStatus.testName << "\terror code "
                  << diagStatus.errorCode;
    log_debug("Diag status : {}", diagStatusStr.str());
}

void DcgmDiagManager::UpdateDiagStatus(std::span<std::byte> data) const
{
    dcgmDiagStatus_v1 diagStatus {};
    DcgmFvBuffer buf;
    if (sizeof(diagStatus) != data.size())
    {
        log_debug("Data size {} does not match dcgmDiagStatus_v1 size {}", data.size(), sizeof(diagStatus));
        return;
    }

    memcpy(&diagStatus, data.data(), data.size());
    PrintDiagStatus(diagStatus);

    auto mapIt = m_testNameResultFieldId.find(diagStatus.testName);
    if (mapIt == m_testNameResultFieldId.end())
    {
        log_debug("Test name '{}' cannot be mapped to a result field id. Skipping updating test result field id.",
                  diagStatus.testName);
    }
    else
    {
        auto fieldId = mapIt->second;
        auto now     = timelib_usecSince1970();
        buf.AddInt64Value(DCGM_FE_NONE, 0, fieldId, diagStatus.errorCode, now, DCGM_ST_OK);
    }

    auto now = timelib_usecSince1970();
    buf.AddBlobValue(DCGM_FE_NONE, 0, DCGM_FI_DEV_DIAG_STATUS, &diagStatus, sizeof(diagStatus), now, DCGM_ST_OK);
    auto ret = m_coreProxy.AppendSamples(&buf);
    if (ret != DCGM_ST_OK)
    {
        log_error("Unable to append DCGM_FI_DEV_DIAG_STATUS to the cache manager");
    }
}

/****************************************************************************/
dcgmReturn_t DcgmDiagManager::PerformExternalCommand(std::vector<std::string> &args,
                                                     DcgmDiagResponseWrapper &response,
                                                     dcgm_connection_id_t connectionId,
                                                     std::string *const stdoutStr,
                                                     std::string *const stderrStr,
                                                     ExecuteWithServiceAccount useServiceAccount)
{
    if (args.empty() || stdoutStr == nullptr || stderrStr == nullptr)
    {
        log_error("PerformExternalCommand: args is empty or NULL stdoutStr or stderrStr");
        return DCGM_ST_BADPARAM;
    }

    std::string filename;
    fmt::memory_buffer stdoutStream;
    fmt::memory_buffer stderrStream;
    struct stat fileStat = {};
    int statSt;
    pid_t pid = -1;
    uint64_t myTicket;

    AppendDummyArgs(args);
    std::string nvvsPath = args[0];

    // Validate executable exists and is accessible
    filename = nvvsPath;
    if (statSt = stat(filename.c_str(), &fileStat); statSt != 0)
    {
        log_error("stat of {} failed. errno {}: {}", filename, errno, strerror(errno));
        return DCGM_ST_NVVS_BINARY_NOT_FOUND;
    }

    // Check for previous run of nvvs and launch new one if previous one is no longer running
    {
        DcgmLockGuard lock(&m_mutex);
        if (auto const ret = CanRunNewNvvsInstance(); ret != DCGM_ST_OK)
        {
            return ret;
        }
        if (m_diagCallers.IsAlreadyStopped(connectionId))
        {
            log_debug("Caller already stopped.");
            return DCGM_ST_CALLER_ALREADY_STOPPED;
        }

        if (auto ret = CheckAndHandleRunningFlag(response); ret != DCGM_ST_OK)
        {
            return ret;
        }

        auto serviceAccount
            = useServiceAccount == ExecuteWithServiceAccount::Yes ? GetServiceAccount(m_coreProxy) : std::nullopt;

        if (serviceAccount.has_value())
        {
            // traverse all parts of the filename path and check if the serviceAccount has read and execute permissions
            auto serviceAccountCredentials = GetUserCredentials((*serviceAccount).c_str());
            if (!serviceAccountCredentials.has_value())
            {
                DCGM_LOG_ERROR << "Failed to get user credentials for service account " << (*serviceAccount);
                return DCGM_ST_GENERIC_ERROR;
            }
            std::set<gid_t> accountGroups { (*serviceAccountCredentials).groups.begin(),
                                            (*serviceAccountCredentials).groups.end() };
            std::filesystem::path path(filename);
            std::filesystem::path traverseSoFar;
            for (auto const &pathPart : path)
            {
                traverseSoFar /= pathPart;
                if (statSt = stat(traverseSoFar.c_str(), &fileStat); statSt != 0)
                {
                    auto const msg = fmt::format(
                        "Unable to validate if the service account {} has read and execute permissions to access the file {}."
                        " Stat failed for {} with errno {}: {}",
                        (*serviceAccount),
                        filename,
                        traverseSoFar.string(),
                        errno,
                        strerror(errno));
                    DCGM_LOG_ERROR << msg;
                    *stderrStr = std::move(msg);
                    return DCGM_ST_GENERIC_ERROR;
                }

                bool const canBeAccessedByUser = fileStat.st_uid == (*serviceAccountCredentials).uid
                                                 && (fileStat.st_mode & S_IRUSR) == S_IRUSR
                                                 && (fileStat.st_mode & S_IXUSR) == S_IXUSR;

                bool const canBeAccessedByGroup = (fileStat.st_gid == (*serviceAccountCredentials).gid
                                                   || accountGroups.find(fileStat.st_gid) != accountGroups.end())
                                                  && (fileStat.st_mode & S_IRGRP) == S_IRGRP
                                                  && (fileStat.st_mode & S_IXGRP) == S_IXGRP;

                bool const canBeAccessedByAll
                    = (fileStat.st_mode & S_IROTH) == S_IROTH && (fileStat.st_mode & S_IXOTH) == S_IXOTH;

                if (canBeAccessedByUser || canBeAccessedByGroup || canBeAccessedByAll)
                {
                    continue;
                }

                auto const msg = fmt::format(
                    "The service account {} does not have read and execute permissions on the file/directory {}",
                    (*serviceAccount),
                    traverseSoFar.string());
                DCGM_LOG_ERROR << msg;
                *stderrStr = std::move(msg);
                return DCGM_ST_GENERIC_ERROR;
            }
        }

        // Setup child process parameters
        dcgmChildProcessParams_v1 childParams = {};
        childParams.version                   = dcgmChildProcessParams_version1;
        childParams.executable                = filename.c_str();
        childParams.dataChannelFd             = NVVS_CHANNEL_FD;
        if (serviceAccount.has_value())
        {
            childParams.userName = serviceAccount->c_str();
        }

        // skip args[0] as it is executable path
        std::vector<const char *> argPtrs;
        argPtrs.reserve(args.size());
        for (size_t i = 1; i < args.size(); i++)
        {
            argPtrs.push_back(args[i].c_str());
        }
        argPtrs.push_back(nullptr);

        childParams.args    = argPtrs.data();
        childParams.numArgs = argPtrs.size() - 1;

        // Get ticket for PID tracking
        myTicket = GetTicket();

        // Spawn process using proxy
        ChildProcessHandle_t handle;
        dcgmReturn_t ret = m_coreProxy.ChildProcessSpawn(childParams, handle, pid);
        if (ret != DCGM_ST_OK || pid < 0)
        {
            log_error("Unable to run external command '{}'. Error: {}", nvvsPath, errorString(ret));
            if (handle != 0)
            {
                m_coreProxy.ChildProcessDestroy(handle);
            }
            return DCGM_ST_DIAG_BAD_LAUNCH;
        }

        m_childProcessHandle = handle;
        UpdateRunningNvvsState(pid, myTicket, connectionId);
    }

    /* Do not return DCGM_ST_DIAG_BAD_LAUNCH for errors after this point since the child has been launched - use
       DCGM_ST_NVVS_ERROR or DCGM_ST_GENERIC_ERROR instead */
    log_debug("Launched external command '{}' (PID: {})", fmt::to_string(fmt::join(args, " ")), pid);

    DcgmNs::Defer destroyChildProcess([this]() {
        if (m_childProcessHandle != 0)
        {
            m_coreProxy.ChildProcessDestroy(m_childProcessHandle);
            m_childProcessHandle = 0;
        }
    });

    // Get file descriptors for stdout/stderr/data
    int dataFd   = -1;
    int stdoutFd = -1;
    int stderrFd = -1;

    if (auto ret = m_coreProxy.ChildProcessGetStdOutHandle(m_childProcessHandle, stdoutFd); ret != DCGM_ST_OK)
    {
        log_error("Failed to get stdout handle: {}", errorString(ret));
    }

    if (auto ret = m_coreProxy.ChildProcessGetStdErrHandle(m_childProcessHandle, stderrFd); ret != DCGM_ST_OK)
    {
        log_error("Failed to get stderr handle: {}", errorString(ret));
    }

    if (auto ret = m_coreProxy.ChildProcessGetDataChannelHandle(m_childProcessHandle, dataFd); ret != DCGM_ST_OK)
    {
        log_error("Failed to get data channel handle: {}", errorString(ret));
    }

    // Read from stdout pipe
    if (stdoutFd >= 0)
    {
        fmt::memory_buffer buffer;
        ReadProcessOutput(buffer, DcgmNs::Utils::FileHandle(stdoutFd));
        *stdoutStr = fmt::to_string(buffer);
    }

    // Read from stderr pipe
    if (stderrFd >= 0)
    {
        fmt::memory_buffer buffer;
        ReadProcessOutput(buffer, DcgmNs::Utils::FileHandle(stderrFd));
        *stderrStr = fmt::to_string(buffer);
    }

    // Read the FD channel. A failure is reported only after the child has been reaped and the running state has been
    // reset, and after checking whether the diagnostic was stopped, because a stopped nvvs does not send its results.
    dcgmReturn_t readDataRet = DCGM_ST_OK;
    if (dataFd >= 0)
    {
        DcgmNs::Utils::FileHandle dataHandle(dataFd);
        readDataRet = ReadDataFromFd(dataHandle, response);
        if (readDataRet != DCGM_ST_OK)
        {
            log_error("Failed to read data from FD: {}", errorString(readDataRet));
        }
    }

    log_debug("External command stdout: {}", SanitizedString(*stdoutStr));
    log_debug("External command stderr: {}", SanitizedString(*stderrStr));

    if (auto ret = m_coreProxy.ChildProcessWait(m_childProcessHandle); ret != DCGM_ST_OK)
    {
        log_error("Error waiting for child process: {}", errorString(ret));
        return DCGM_ST_NVVS_ERROR;
    }

    // Reset pid so that future runs know that nvvs is no longer running
    UpdateRunningNvvsState(-1, myTicket, std::nullopt);

    // Get process status
    dcgmChildProcessStatus_v1 status = {};
    status.version                   = dcgmChildProcessStatus_version1;

    if (auto ret = m_coreProxy.ChildProcessGetStatus(m_childProcessHandle, status); ret != DCGM_ST_OK)
    {
        log_error("Error getting child process status: {}", errorString(ret));
        return DCGM_ST_NVVS_ERROR;
    }

    // Handle process exit status
    if (status.running)
    {
        log_error("The external command '{}' may still be running.", args[0]);
        return DCGM_ST_NVVS_ERROR;
    }

    if (auto ret = CheckAndHandleRunningFlag(response); ret != DCGM_ST_OK)
    {
        return ret;
    }

    if (readDataRet != DCGM_ST_OK)
    {
        return readDataRet;
    }

    if (status.exitCode != 0)
    {
        if (status.receivedSignal)
        {
            log_error("The external command '{}' returned a non-zero exit code: {}, received signal: {}.",
                      args[0],
                      status.exitCode,
                      status.receivedSignalNumber);
            stderrStr->insert(0,
                              fmt::format("The DCGM diagnostic subprocess was terminated due to signal {}"
                                          "\n**************\n",
                                          status.receivedSignalNumber));
            return DCGM_ST_NVVS_KILLED;
        }

        if (status.exitCode == NVVS_ST_TEST_NOT_FOUND)
        {
            return DCGM_ST_NVVS_NO_AVAILABLE_TEST;
        }

        log_error("The external command '{}' returned a non-zero exit code: {}", args[0], status.exitCode);
    }

    // Cleanup
    if (auto ret = m_coreProxy.ChildProcessDestroy(m_childProcessHandle); ret != DCGM_ST_OK)
    {
        log_error("Error destroying child process: {}", errorString(ret));
    }
    m_childProcessHandle = 0;

    destroyChildProcess.Disarm();
    return DCGM_ST_OK;
}

void DcgmDiagManager::AppendDummyArgs(std::vector<std::string> &args)
{
    if (args[0] == "dummy") // for unittests
    {
        args[0] = "./dummy_script";
        args.emplace_back("arg1");
        args.emplace_back("arg2");
        args.emplace_back("arg3");
    }
}

/****************************************************************************/
dcgmReturn_t DcgmDiagManager::StopRunningDiag(std::string const &reason)
{
    DcgmLockGuard lock(&m_mutex);
    if (!m_diagRunningFlag.has_value())
    {
        log_debug("No diagnostic is running");
        return DCGM_ST_OK;
    }
    m_diagRunningFlag->Stop(reason);

    if (m_nvvsPID < 0)
    {
        DCGM_LOG_DEBUG << "No diagnostic is running";
        return DCGM_ST_OK;
    }
    // Stop the running diagnostic
    DCGM_LOG_DEBUG << "Stopping diagnostic with PID " << m_nvvsPID;
    auto constexpr maxRetries = 10;
    // maxRetries * 4 seconds for each retry = 40 seconds.
    // EUD will take at most 20 seconds to stop.
    // Add some buffer to account for any other overhead.
    return KillActiveNvvs(maxRetries);
    /* Do not wait for child - let the thread that originally launched the diagnostic manage the child and reset
       pid. We do not reset the PID here because it can result in multiple nvvs processes running (e.g. previous
       nvvs process has not stopped yet, and a new one is launched because we've reset the pid).
    */
}

dcgmReturn_t DcgmDiagManager::ResetGpuAndEnforceConfig(unsigned int gpuId,
                                                       dcgmPolicyAction_t action,
                                                       dcgm_connection_id_t connectionId)
{
    if (action == DCGM_POLICY_ACTION_GPURESET)
    {
        EnforceGPUConfiguration(gpuId, connectionId);
        return DCGM_ST_OK;
    }

    if (action == DCGM_POLICY_ACTION_NONE)
    {
        return DCGM_ST_OK;
    }

    DCGM_LOG_ERROR << "Invalid action given to execute: " << action;
    return DCGM_ST_GENERIC_ERROR;
}

namespace
{
/**
 * @brief Result type of the \c ExecuteAndParseNvvsOutput function
 */
struct ExecuteAndParseNvvsResult
{
    dcgmReturn_t ret = DCGM_ST_GENERIC_ERROR; /*!< Return code of the nvvs execution. If value is DCGM_ST_OK, the
                                               * \c results field is guaranteed to be populated. */
};

/**
 * @brief Executes nvvs and parses the JSON output to the DiagnosticResults structure
 * @param self DiagManager instance
 * @param response Response
 * @param drd Diagnostic request data
 * @param gpuIds GPU IDs
 * @param useServiceAccount Whether to use the service account
 * @return \c ExecuteAndParseNvvsResult structure.
 *         If the ret field is \c DCGM_ST_OK, the results field is guaranteed to be populated.
 * @note This function fills in the response system error information in case of an error.
 */
auto ExecuteAndParseNvvs(DcgmDiagManager &self,
                         DcgmDiagResponseWrapper &response,
                         dcgmRunDiag_v12 *drd,
                         dcgm_connection_id_t connectionId,
                         std::string const &fakeGpuIds,
                         std::string const &entityIds,
                         std::string_view statsPath,
                         DcgmDiagManager::ExecuteWithServiceAccount useServiceAccount
                         = DcgmDiagManager::ExecuteWithServiceAccount::Yes) -> ExecuteAndParseNvvsResult
{
    ExecuteAndParseNvvsResult result {};
    std::string stdoutStr;
    std::string stderrStr;

    result.ret = self.PerformNVVSExecute(
        &stdoutStr, &stderrStr, drd, response, connectionId, fakeGpuIds, entityIds, useServiceAccount, statsPath);
    if (result.ret != DCGM_ST_OK)
    {
        auto const msg = fmt::format("Error when executing the diagnostic: {}\n"
                                     "Nvvs stderr: \n{}\n",
                                     errorString(result.ret),
                                     stderrStr);
        if (result.ret != DCGM_ST_NVVS_NO_AVAILABLE_TEST && result.ret != DCGM_ST_DIAG_STOPPED)
        {
            log_error(msg);
            response.RecordSystemError({ msg.data(), msg.size() });
        }
        else
        {
            log_debug(msg);
        }

        return result;
    }

    if (!response.GetSystemErr().empty())
    {
        // If original return was OK, change return code to indicate NVVS error
        result.ret = (result.ret == DCGM_ST_OK) ? DCGM_ST_NVVS_ERROR : result.ret;
    }

    return result;
}

/**
 * @brief Parses a comma-separated list of GPU IDs and filters out invalid IDs.
 * @param[in] input A string containing comma-separated GPU IDs.
 * @return A vector of valid GPU IDs parsed from the input string.
 */
std::vector<std::uint32_t> ParseAndFilterGpuList(std::string_view input)
{
    std::vector<std::uint32_t> gpuList;
    gpuList.reserve(DCGM_MAX_NUM_DEVICES);
    for (auto const &str : DcgmNs::Split(input, ','))
    {
        std::uint32_t parsedInt {};
        auto [p, ecc] = std::from_chars(str.data(), str.data() + str.size(), parsedInt);
        if (ecc == std::errc())
        {
            gpuList.push_back(parsedInt);
        }
        else
        {
            log_error("Failed to parse GPU ID from string '{}'. Will be skipped", str);
        }
    }
    return gpuList;
}

/**
 * @brief Executes EUD with root permissions if the service account does not have root permissions
 * @param[in] diagManager DiagManager instance
 * @param[in] drd Diagnostic request data
 * @param[in] response Response wrapper
 * @param[in] serviceAccount Service account name
 * @param[in] fakeGpuIds Comma-separated list of fake GPU IDs
 * @param[in,out] entityIds Entity-id list
 * @param[in] testNames List of EUD tests to run
 * @param[in] userCredentialsOps Service-account credentials lookup.
 * @return true if the EUD was executed, false otherwise
 */
bool ExecuteEudPluginsAsRoot(DcgmDiagManager &diagManager,
                             dcgmRunDiag_v12 const *drd,
                             DcgmDiagResponseWrapper &eudResponse,
                             char const *serviceAccount,
                             std::string const &fakeGpuIds,
                             std::string const &entityIds,
                             std::vector<std::string> const &testNames,
                             dcgm_connection_id_t connectionId,
                             std::string_view statsPath,
                             UserCredentialsOpsAnyValue const &userCredentialsOps)
{
    if (auto serviceAccountCredentials = userCredentialsOps.GetUserCredentials(serviceAccount);
        !serviceAccountCredentials.has_value() || (*serviceAccountCredentials).gid == 0
        || (*serviceAccountCredentials).uid == 0 || std::ranges::count((*serviceAccountCredentials).groups, 0) > 0)
    {
        log_debug("Skip second EUD plugin's run if the service account has root permissions");
        return false;
    }

    log_debug("Run EUD plugin with root permissions");
    auto eudDrd     = *drd;
    eudDrd.validate = DCGM_POLICY_VALID_NONE;
    memset(eudDrd.testNames, 0, sizeof(eudDrd.testNames));
    for (unsigned int index = 0; auto const &test : testNames)
    {
        SafeCopyTo(eudDrd.testNames[index++], test.c_str());
    }

    if (auto ret = ExecuteAndParseNvvs(diagManager,
                                       eudResponse,
                                       &eudDrd,
                                       connectionId,
                                       fakeGpuIds,
                                       entityIds,
                                       statsPath,
                                       DcgmDiagManager::ExecuteWithServiceAccount::No);
        ret.ret != DCGM_ST_OK)
    {
        log_debug("failed to rerun NVVS with root, ret: [{}].", ret.ret);
        return false;
    }

    for (auto const &test : testNames)
    {
        if (eudResponse.HasTest(test) == false)
        {
            log_warning("{} test is missing from results", test);
        }
    }

    return true;
}

/*
 * @brief Adds the EUD tests original level to the dcgmRunDiag_v12. This is used when re-running EUD as root. In this
 * case, the drd->validate will be set to DCGM_POLICY_VALID_NONE. So that the EudPlugin cannot correctly set the test
 * profile.
 * @param[in,out] drd The DRD to add the EUD tests original level to.
 * @param[in] runLevel The run level.
 * @param[in] testName The test name.
 * @return DCGM_ST_OK if successful, DCGM_ST_INSUFFICIENT_SIZE if no empty slot is found.
 */
dcgmReturn_t AddEudTestOriginalLevel(dcgmRunDiag_v12 *drd, dcgmPolicyValidation_t runLevel, std::string const &testName)
{
    int emptySlot = -1;
    for (unsigned int i = 0; i < DCGM_MAX_TEST_PARMS; i++)
    {
        if (drd->testParms[i][0] == '\0')
        {
            emptySlot = i;
            break;
        }
    }
    if (emptySlot == -1)
    {
        log_error("No empty slot found for adding test parameter: {}.original_level", testName);
        return DCGM_ST_INSUFFICIENT_SIZE;
    }
    if (runLevel == DCGM_POLICY_VALID_SV_LONG)
    {
        SafeCopyTo(drd->testParms[emptySlot], fmt::format("{}.original_level={}", testName, NVVS_SUITE_LONG).c_str());
    }
    else if (runLevel == DCGM_POLICY_VALID_SV_XLONG)
    {
        SafeCopyTo(drd->testParms[emptySlot], fmt::format("{}.original_level={}", testName, NVVS_SUITE_XLONG).c_str());
    }
    return DCGM_ST_OK;
}

bool CheckEnvOrPathExist(std::string const &envName, std::string_view path)
{
    auto envVar = std::getenv(envName.c_str());
    return (envVar != nullptr) || std::filesystem::exists(path);
}

bool SupportGpuEud()
{
    static std::string const customEudBinPathEnv = "DCGM_EUD_BIN_PATH";
    std::string_view constexpr eudBinPath        = "/usr/share/nvidia/diagnostic/specializediag";
    return CheckEnvOrPathExist(customEudBinPathEnv, eudBinPath);
}

bool SupportCpuEud()
{
    static std::string const customCpuEudBinPathEnv = "DCGM_CPU_EUD_BIN_PATH";
    std::string_view constexpr cpuEudBinPath        = "/usr/share/nvidia/cpu/diagnostic/cpueud";
    return CheckEnvOrPathExist(customCpuEudBinPathEnv, cpuEudBinPath);
}

bool SupportNicEud()
{
    static std::string const customNicEudBinPathEnv = "DCGM_NIC_EUD_BIN_PATH";
    std::string_view constexpr nicEudBinPath        = "/usr/share/nvidia/diagnostic/nic_eud";
    return CheckEnvOrPathExist(customNicEudBinPathEnv, nicEudBinPath);
}

dcgmReturn_t AddEudTestsOriginalLevel(dcgmRunDiag_v12 *drd, dcgmPolicyValidation_t runLevel)
{
    if (runLevel != DCGM_POLICY_VALID_SV_LONG && runLevel != DCGM_POLICY_VALID_SV_XLONG)
    {
        return DCGM_ST_OK; // Does not need to add original level for these cases.
    }
    if (SupportGpuEud())
    {
        if (auto ret = AddEudTestOriginalLevel(drd, runLevel, EUD_PLUGIN_NAME); ret != DCGM_ST_OK)
        {
            return ret;
        }
    }
    if (SupportCpuEud())
    {
        if (auto ret = AddEudTestOriginalLevel(drd, runLevel, CPU_EUD_TEST_NAME); ret != DCGM_ST_OK)
        {
            return ret;
        }
    }
    if (SupportNicEud())
    {
        if (auto ret = AddEudTestOriginalLevel(drd, runLevel, NIC_EUD_PLUGIN_NAME); ret != DCGM_ST_OK)
        {
            return ret;
        }
    }
    return DCGM_ST_OK;
}

} // namespace

void DcgmDiagManager::EnrichMigConfigurationError(DcgmDiagResponseWrapper &response)
{
    auto enrichOne = [&](std::string const &original) {
        std::string_view constexpr prefix = "GPU ";
        std::string_view constexpr suffix
            = "'s MIG configuration is incompatible with the diagnostic because it prevents access to the entire GPU.";
        std::string_view const errorText = original;
        if (!errorText.starts_with(prefix) || !errorText.ends_with(suffix))
        {
            return;
        }

        std::string_view const gpuIdText
            = errorText.substr(prefix.size(), errorText.size() - prefix.size() - suffix.size());
        unsigned int gpuId {};
        auto const [end, error] = std::from_chars(gpuIdText.data(), gpuIdText.data() + gpuIdText.size(), gpuId);
        if (gpuIdText.empty() || error != std::errc {} || end != gpuIdText.data() + gpuIdText.size()
            || gpuId >= DCGM_MAX_NUM_DEVICES || fmt::format("GPU {}{}", gpuId, suffix) != original)
        {
            return;
        }

        dcgmMigHierarchy_v2 hierarchy {};
        hierarchy.version = dcgmMigHierarchy_version2;
        if (m_coreProxy.GetGpuInstanceHierarchy(hierarchy) != DCGM_ST_OK)
        {
            return;
        }
        if (hierarchy.count > std::size(hierarchy.entityList))
        {
            log_debug("Cannot enrich GPU {} MIG error: hierarchy count {} exceeds capacity {}",
                      gpuId,
                      hierarchy.count,
                      std::size(hierarchy.entityList));
            return;
        }

        dcgm_core_msg_get_full_gpu_mig_profile_names_v1 request {};
        request.header.length     = sizeof(request);
        request.header.moduleId   = DcgmModuleIdCore;
        request.header.subCommand = DCGM_CORE_SR_GET_FULL_GPU_MIG_PROFILE_NAMES;
        request.header.version    = dcgm_core_msg_get_full_gpu_mig_profile_names_version1;
        request.gpuId             = gpuId;
        request.profiles.version  = dcgmMigProfileNameList_version1;
        if (m_coreProxy.SendModuleCommand(&request) != DCGM_ST_OK || request.cmdRet != DCGM_ST_OK
            || request.profiles.version != dcgmMigProfileNameList_version1 || request.profiles.count == 0
            || request.profiles.count > DCGM_MAX_MIG_PROFILE_NAMES || request.profiles.fullGpuSliceCount == 0)
        {
            return;
        }

        std::unordered_set<unsigned int> gpuInstanceIds;
        bool hasPartialInstance = false;
        for (auto const &item : std::span(hierarchy.entityList, hierarchy.count))
        {
            if (item.parent.entityGroupId != DCGM_FE_GPU || item.parent.entityId != gpuId
                || item.entity.entityGroupId != DCGM_FE_GPU_I)
            {
                continue;
            }
            gpuInstanceIds.insert(item.entity.entityId);
            if (item.info.nvmlProfileSlices == 0 || item.info.nvmlProfileSlices > request.profiles.fullGpuSliceCount)
            {
                return;
            }
            hasPartialInstance |= item.info.nvmlProfileSlices < request.profiles.fullGpuSliceCount;
        }
        for (auto const &item : std::span(hierarchy.entityList, hierarchy.count))
        {
            if (item.parent.entityGroupId != DCGM_FE_GPU_I || !gpuInstanceIds.contains(item.parent.entityId)
                || item.entity.entityGroupId != DCGM_FE_GPU_CI)
            {
                continue;
            }
            if (item.info.nvmlProfileSlices == 0 || item.info.nvmlProfileSlices > request.profiles.fullGpuSliceCount)
            {
                return;
            }
            hasPartialInstance |= item.info.nvmlProfileSlices < request.profiles.fullGpuSliceCount;
        }
        if (!hasPartialInstance)
        {
            return;
        }

        std::vector<std::string> names;
        for (unsigned int index = 0; index < request.profiles.count; ++index)
        {
            char const *name = request.profiles.names[index];
            char const *end  = static_cast<char const *>(std::memchr(name, '\0', DCGM_MIG_PROFILE_NAME_LENGTH));
            if (end == nullptr || end == name
                || !std::all_of(name, end, [](unsigned char c) { return c >= ' ' && c <= '~'; }))
            {
                return;
            }
            std::string exactName(name, end);
            if (std::find(names.begin(), names.end(), exactName) == names.end())
            {
                names.push_back(std::move(exactName));
            }
        }

        std::string recommendation
            = original
              + " To run the diagnostic, configure a full-GPU GPU instance and a compute instance that covers the entire "
                "GPU. Available GPU instance profiles: ";
        for (std::size_t index = 0; index < names.size(); ++index)
        {
            if (index != 0)
            {
                recommendation += ", ";
            }
            recommendation += names[index];
        }
        recommendation += '.';
        if (!response.ReplaceSystemError(original, recommendation))
        {
            log_debug("Cannot enrich GPU {} MIG error: replacement failed (message length {}, capacity {})",
                      gpuId,
                      recommendation.size(),
                      DCGM_ERR_MSG_LENGTH);
        }
    };
    for (auto const &original : response.GetSystemErrors())
    {
        enrichOne(original);
    }
}

/**
 * Parses an entity ids string and filters out GPU with valid IDs.
 *
 * @param[in] entityIds A string containing entity ids (e.g. gpu:0,1).
 * @return GPU ids on success, or a dcgmReturn_t on parse failure.
 */
DcgmResult<std::vector<std::uint32_t>> DcgmDiagManager::ParseEntityIdsAndFilterGpu(std::string_view entityIds)
{
    if (entityIds.empty())
    {
        return std::vector<std::uint32_t> {};
    }

    std::vector<dcgmcm_gpu_info_cached_t> gpuInfos;
    dcgmReturn_t const gpuInfoRet = m_coreProxy.GetAllGpuInfo(gpuInfos);
    std::vector<std::pair<unsigned, std::string>> gpuIdUuids;
    if (gpuInfoRet != DCGM_ST_OK)
    {
        log_debug("GetAllGpuInfo failed with {}, using empty GPU list for parsing", errorString(gpuInfoRet));
    }
    else
    {
        for (auto const &gpuInfo : gpuInfos)
        {
            // Skip GPUs that are lost to the CM
            if (gpuInfo.status == DcgmEntityStatusLost)
            {
                continue;
            }
            gpuIdUuids.emplace_back(gpuInfo.gpuId, gpuInfo.uuid);
        }
    }

    dcgmMigHierarchy_v2 migHierarchy {};
    migHierarchy.version      = dcgmMigHierarchy_version2;
    migHierarchy.count        = 0;
    dcgmReturn_t const migRet = m_coreProxy.GetGpuInstanceHierarchy(migHierarchy);
    if (migRet != DCGM_ST_OK)
    {
        if (NeedsMigHierarchy(entityIds))
        {
            log_debug("GetGpuInstanceHierarchy failed with {}, failing closed for MIG selector", errorString(migRet));
            return std::unexpected(migRet);
        }
        log_debug("GetGpuInstanceHierarchy failed with {}, using empty hierarchy for parsing", errorString(migRet));
    }

    // Wildcard / gpu:* resolution needs the GPU inventory. Soft-failing GetAllGpuInfo
    // would make "*" succeed with an empty list and skip GROUP_IS_EMPTY in RunDiag.
    bool isGpuWildcard = false;
    if (gpuInfoRet != DCGM_ST_OK && HasGpuRequest(std::string { entityIds }, isGpuWildcard) && isGpuWildcard)
    {
        return std::unexpected(gpuInfoRet);
    }

    return DcgmNs::ParseEntityIdsAndFilterGpu(migHierarchy, gpuIdUuids, entityIds);
}

std::tuple<DcgmNs::Diag::WasExecuted_t, dcgmReturn_t> DcgmDiagManager::RerunEudDiagAsRoot(
    dcgmRunDiag_v12 *drd,
    std::string const &fakeGpuIds,
    std::string const &entityIds,
    std::unordered_set<std::string> const &testNames,
    dcgmReturn_t lastRunRet,
    DcgmDiagResponseWrapper &response,
    dcgm_connection_id_t connectionId,
    std::string_view statsPath)
{
    std::vector<std::string> eudRerunTestNames;
    static const std::string EUD_TEST     = "eud";
    static const std::string CPU_EUD_TEST = "cpu_eud";
    DcgmNs::Diag::WasExecuted_t wasExecuted { DcgmNs::Diag::WasExecuted_t::WAS_NOT_EXECUTED };

    if (drd->validate == DCGM_POLICY_VALID_SV_LONG || drd->validate == DCGM_POLICY_VALID_SV_XLONG
        || testNames.contains("production_testing"))
    {
        eudRerunTestNames.push_back(EUD_TEST);
        eudRerunTestNames.push_back(CPU_EUD_TEST);
        if (SupportNicEud())
        {
            eudRerunTestNames.push_back(NIC_EUD_PLUGIN_NAME);
        }
        if (drd->validate == DCGM_POLICY_VALID_SV_LONG || drd->validate == DCGM_POLICY_VALID_SV_XLONG)
        {
            if (auto ret = AddEudTestsOriginalLevel(drd, drd->validate); ret != DCGM_ST_OK)
            {
                return { DcgmNs::Diag::WasExecuted_t::WAS_NOT_EXECUTED, ret };
            }
        }
    }
    else
    {
        if (testNames.contains(EUD_TEST))
        {
            eudRerunTestNames.push_back(EUD_TEST);
        }
        if (testNames.contains(CPU_EUD_TEST))
        {
            eudRerunTestNames.push_back(CPU_EUD_TEST);
        }
        if (testNames.contains(NIC_EUD_PLUGIN_NAME))
        {
            eudRerunTestNames.push_back(NIC_EUD_PLUGIN_NAME);
        }
    }

    if (response.HasGpuTemperatureStop())
    {
        std::erase(eudRerunTestNames, EUD_TEST);
    }

    if (eudRerunTestNames.empty())
    {
        return { wasExecuted, DCGM_ST_OK };
    }

    std::unique_ptr<dcgmDiagResponse_v12> v12;
    std::unique_ptr<dcgmDiagResponse_v11> v11;
    std::unique_ptr<dcgmDiagResponse_v10> v10;
    std::unique_ptr<dcgmDiagResponse_v9> v9;
    std::unique_ptr<dcgmDiagResponse_v8> v8;
    DcgmDiagResponseWrapper eudResponse;

    switch (response.GetVersion())
    {
        case dcgmDiagResponse_version12:
            v12          = MakeUniqueZero<dcgmDiagResponse_v12>();
            v12->version = dcgmDiagResponse_version12;
            eudResponse.SetVersion(v12.get());
            break;
        case dcgmDiagResponse_version11:
            v11          = MakeUniqueZero<dcgmDiagResponse_v11>();
            v11->version = dcgmDiagResponse_version11;
            eudResponse.SetVersion(v11.get());
            break;
        case dcgmDiagResponse_version10:
            v10          = MakeUniqueZero<dcgmDiagResponse_v10>();
            v10->version = dcgmDiagResponse_version10;
            eudResponse.SetVersion(v10.get());
            break;
        case dcgmDiagResponse_version9:
            v9          = MakeUniqueZero<dcgmDiagResponse_v9>();
            v9->version = dcgmDiagResponse_version9;
            eudResponse.SetVersion(v9.get());
            break;
        case dcgmDiagResponse_version8:
            v8          = MakeUniqueZero<dcgmDiagResponse_v8>();
            v8->version = dcgmDiagResponse_version8;
            eudResponse.SetVersion(v8.get());
            break;
        case dcgmDiagResponse_version7:
            log_error("dcgmDiagResponse_version7 does not support eud.");
            return { wasExecuted, DCGM_ST_OK };
        default:
            log_error("unknown version: [{}].", response.GetVersion());
            return { wasExecuted, DCGM_ST_VER_MISMATCH };
    }

    auto serviceAccount = GetServiceAccount(m_coreProxy);
    if (!serviceAccount.has_value())
    {
        return { wasExecuted, DCGM_ST_OK };
    }

    if (!ExecuteEudPluginsAsRoot(*this,
                                 drd,
                                 eudResponse,
                                 (*serviceAccount).c_str(),
                                 fakeGpuIds,
                                 entityIds,
                                 eudRerunTestNames,
                                 connectionId,
                                 statsPath,
                                 m_userCredentialsOps))
    {
        return { wasExecuted, DCGM_ST_OK };
    }

    wasExecuted = DcgmNs::Diag::WasExecuted_t::WAS_EXECUTED;

    dcgmReturn_t eudRet = DCGM_ST_OK;
    if (lastRunRet == DCGM_ST_OK)
    {
        eudRet = response.MergeEudResponse(eudResponse);
    }
    else if (lastRunRet == DCGM_ST_NVVS_NO_AVAILABLE_TEST)
    {
        // If the last execution was DCGM_ST_NVVS_NO_AVAILABLE_TEST, most fields of the response will be
        // empty. In this case, we're relying on the EUD response instead.
        eudRet = response.AdoptEudResponse(eudResponse);
    }

    if (eudRet != DCGM_ST_OK)
    {
        log_error("failed to apply eud response, ret: [{}]", eudRet);
        return { wasExecuted, eudRet };
    }

    return { wasExecuted, DCGM_ST_OK };
}

dcgmReturn_t DcgmDiagManager::RunDiag(dcgmRunDiag_v12 *drd,
                                      DcgmDiagResponseWrapper &response,
                                      dcgm_connection_id_t connectionId,
                                      std::string_view statsPath)
{
    bool areAllSameSku = true;
    std::vector<unsigned int> gpuIds;
    std::string fakeGpuIds;
    std::string entityIds;

    /* NVVS is only allowed to run on a single SKU at a time. Returning this error gives
     * users a deterministic response. See bug 1714115 and its related bugs for details
     */
    if (strlen(drd->fakeGpuList) != 0U)
    {
        log_debug("Parsing fake GPU list: {}", drd->fakeGpuList);
        gpuIds        = ParseAndFilterGpuList(drd->fakeGpuList);
        areAllSameSku = m_coreProxy.AreAllGpuIdsSameSku(gpuIds);
        fakeGpuIds    = fmt::format("{}", fmt::join(gpuIds, ","));
    }
    else if (drd->groupId != DCGM_GROUP_NULL)
    {
        dcgmReturn_t ret = DCGM_ST_OK;
        // Check the group
        ret = m_coreProxy.AreAllTheSameSku(0, static_cast<unsigned int>(drd->groupId), &areAllSameSku);
        if (ret != DCGM_ST_OK)
        {
            log_error("Got st {} from AreAllTheSameSku()", (int)ret);
            return ret;
        }

        ret = m_coreProxy.GetGroupGpuIds(
            0, static_cast<unsigned int>(drd->groupId), EntityListOption::ActiveOnly, gpuIds);
        if (ret != DCGM_ST_OK)
        {
            log_error("Got st {} from GetGroupGpuIds()", (int)ret);
            return ret;
        }
        entityIds = fmt::format("{}", fmt::join(gpuIds, ","));
    }
    else
    {
        // Check entity ids
        log_debug("Parsing entity ids: {}", drd->entityIds);
        auto gpuIdsResult = ParseEntityIdsAndFilterGpu(drd->entityIds);
        if (!gpuIdsResult.has_value())
        {
            log_error("Failed to parse entity ids {}: {}", drd->entityIds, errorString(gpuIdsResult.error()));
            return gpuIdsResult.error();
        }
        gpuIds        = std::move(*gpuIdsResult);
        areAllSameSku = m_coreProxy.AreAllGpuIdsSameSku(gpuIds);
        entityIds     = drd->entityIds;
    }

    if (fakeGpuIds.empty() && entityIds.empty() && !IsDirectNicEudRequest(*drd))
    {
        log_debug("Cannot perform diag: {}", errorString(DCGM_ST_GROUP_IS_EMPTY));
        return DCGM_ST_GROUP_IS_EMPTY;
    }

    if (!areAllSameSku)
    {
        DCGM_LOG_DEBUG << "GPUs are incompatible for Validation";
        return DCGM_ST_GROUP_INCOMPATIBLE;
    }

    unsigned int expectedNumGpus = 0;
    auto err                     = DcgmNs::ParseExpectedNumEntitiesForGpus(drd->expectedNumEntities, expectedNumGpus);
    if (!err.empty())
    {
        log_error(err);
        return DCGM_ST_BADPARAM;
    }

    if (expectedNumGpus > 0 && expectedNumGpus != gpuIds.size())
    {
        auto const expectedGpuNoun = expectedNumGpus == 1 ? "GPU" : "GPUs";
        auto const foundGpuNoun    = gpuIds.size() == 1 ? "GPU" : "GPUs";
        auto const msg             = fmt::format("Expected {} {}, but found {} {} selected for the diagnostic.",
                                                 expectedNumGpus,
                                                 expectedGpuNoun,
                                                 gpuIds.size(),
                                                 foundGpuNoun);
        log_error("{}", msg);
        response.RecordSystemError(msg);
        return DCGM_ST_BADPARAM;
    }

    if (!fakeGpuIds.empty())
    {
        log_debug("Running diag on fake gpu ids: {}", fakeGpuIds);
    }
    else
    {
        log_debug("Running diag on entities: {}", entityIds);
    }

    if ((drd->validate == DCGM_POLICY_VALID_NONE) && (strlen(drd->testNames[0]) == 0))
    {
        return DCGM_ST_OK;
    }

    if (m_diagCallers.IsAlreadyStopped(connectionId))
    {
        log_debug("Caller already stopped.");
        return DCGM_ST_CALLER_ALREADY_STOPPED;
    }

    if (auto ret = CheckAndHandleRunningFlag(response); ret != DCGM_ST_OK)
    {
        return ret;
    }

    auto nvvsResults = ExecuteAndParseNvvs(*this, response, drd, connectionId, fakeGpuIds, entityIds, statsPath);

    HandleDetachedInaccessibleGpus(response, fakeGpuIds, entityIds);

    // Some tests require root access. If no tests are found to run, consider re-running them
    // with root privileges to attempt execution again. Need to check again below for NO_AVAILABLE_TEST.
    if (nvvsResults.ret != DCGM_ST_OK && nvvsResults.ret != DCGM_ST_NVVS_NO_AVAILABLE_TEST)
    {
        // Do not overwrite the response system error here as it should already have more specific information
        return nvvsResults.ret;
    }

    /*
     * EUD plugins requires root permissions to run even if the service account is specified.
     * At this moment, the EUD is included into long/xlong/production_testing and if specified directly via -r eud.
     * The nvvs binary skips EUD tests if run as non-root.
     * So we need to run EUD separately if the service account is specified, and it does not have root permissions.
     *
     * The production_testing is not a validation level and rather a "meta" test name. If individual tests are
     * specified, the validate is equal to none, and we need to check the test names manually.
     *
     * It should be forbidden to have validation level other than none if the test names are specified.
     */
    std::unordered_set<std::string> testNames;
    if (drd->validate == DCGM_POLICY_VALID_NONE)
    {
        for (auto const &testName : drd->testNames)
        {
            if (testName[0] != '\0')
            {
                testNames.insert(GetCompareTestName(testName));
            }
        }
    }

    if (m_diagCallers.IsAlreadyStopped(connectionId))
    {
        log_debug("Caller already stopped.");
        return DCGM_ST_CALLER_ALREADY_STOPPED;
    }

    if (auto ret = CheckAndHandleRunningFlag(response); ret != DCGM_ST_OK)
    {
        return ret;
    }

    auto [eudWasRerun, eudRet]
        = RerunEudDiagAsRoot(drd, fakeGpuIds, entityIds, testNames, nvvsResults.ret, response, connectionId, statsPath);
    if (eudRet != DCGM_ST_OK)
    {
        log_error("failed to rerun eud as root, err: [{}].", eudRet);
        return eudRet;
    }

    // NVVS may lack of root permission, we add cpu serials in host engine here.
    if (!response.AddCpuSerials())
    {
        log_debug("failed to add cpu serials to response.");
    }

    // Return any results previously skipped for RerunEudDiagAsRoot()
    if (eudWasRerun == DcgmNs::Diag::WasExecuted_t::WAS_NOT_EXECUTED && nvvsResults.ret != DCGM_ST_OK)
    {
        return nvvsResults.ret;
    }

    return DCGM_ST_OK;
}

std::string DcgmDiagManager::GetCompareTestName(const std::string &testname)
{
    std::string compareName(testname);
    std::transform(compareName.begin(), compareName.end(), compareName.begin(), [](unsigned char c) {
        if (c == ' ')
        {
            return '_';
        }
        return (char)std::tolower(c);
    });

    return compareName;
}

unsigned int DcgmDiagManager::GetTestIndex(const std::string &testName)
{
    std::string compareName = GetCompareTestName(testName);
    unsigned int index      = DCGM_PER_GPU_TEST_COUNT_V8;
    if (compareName == "diagnostic")
        index = DCGM_DIAGNOSTIC_INDEX;
    else if (compareName == "pcie")
        index = DCGM_PCI_INDEX;
    else if (compareName == "sm_stress")
        index = DCGM_SM_STRESS_INDEX;
    else if (compareName == "targeted_stress")
        index = DCGM_TARGETED_STRESS_INDEX;
    else if (compareName == "targeted_power")
        index = DCGM_TARGETED_POWER_INDEX;
    else if (compareName == "memory_bandwidth")
        index = DCGM_MEMORY_BANDWIDTH_INDEX;
    else if (compareName.find("memory") != std::string::npos)
        index = DCGM_MEMORY_INDEX;
    else if (compareName == "memtest")
        index = DCGM_MEMTEST_INDEX;
    else if (compareName == "context_create")
        index = DCGM_CONTEXT_CREATE_INDEX;
    else if (compareName == "pulse_test")
    {
        index = DCGM_PULSE_TEST_INDEX;
    }
    else if (compareName == "eud")
    {
        index = DCGM_EUD_TEST_INDEX;
    }
    else if (compareName == "nvbandwidth")
    {
        index = DCGM_NVBANDWIDTH_INDEX;
    }
    else if (compareName == "nccl_tests")
    {
        index = DCGM_NCCL_TESTS_INDEX;
    }

    return index;
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::RunDiagAndAction(dcgmRunDiag_v12 *drd,
                                               dcgmPolicyAction_t action,
                                               DcgmDiagResponseWrapper &response,
                                               dcgm_connection_id_t connectionId,
                                               std::string_view statsPath)
{
    auto const filenameLength = strnlen(drd->debugLogFile, sizeof(drd->debugLogFile));
    if (filenameLength == sizeof(drd->debugLogFile)
        || (filenameLength != 0 && std::string_view(drd->debugLogFile, filenameLength) != "-"
            && !dcgm_diag_common_is_valid_log_filename(std::string_view(drd->debugLogFile, filenameLength))))
    {
        return DCGM_ST_BADPARAM;
    }

    dcgmReturn_t dcgmReturn = DCGM_ST_OK; /* Return value from sub-calls */
    dcgmReturn_t retVal     = DCGM_ST_OK; /* Return value from this function */
    dcgmReturn_t retValidation;
    dcgmReturn_t retAction;
    std::vector<dcgmGroupEntityPair_t> entities;
    std::jthread heartbeatThread;

    log_debug("performing action {} on group {} with validation {}", action, drd->groupId, drd->validate);

    // RAII resource management - Not moving to member variable, need to release as soon as it goes out of this method
    DcgmResourceHandle lock(m_coreProxy);
    dcgmReturn_t resRet = lock.GetInitResult();
    if (resRet != DCGM_ST_OK)
    {
        return resRet;
    }

    {
        DcgmLockGuard lock(&m_mutex);
        m_diagRunningFlag = DiagRunningFlag();
    }
    DcgmNs::Defer clearDiagStopFlag([this]() {
        DcgmLockGuard lock(&m_mutex);
        m_diagRunningFlag = std::nullopt;
    });
    m_diagCallers.SetConnectionId(connectionId);
    DcgmNs::Defer defer([this, connectionId]() { m_diagCallers.ResetConnectionId(connectionId); });

    if (drd->flags & DCGM_RUN_FLAGS_ENABLE_HEARTBEAT)
    {
        m_diagCallers.SetHeartbeatEnabled(connectionId, true);
        heartbeatThread = std::jthread([this, connectionId](std::stop_token st) {
            std::condition_variable_any cv;
            std::mutex m;
            auto const heartbeatTimeout      = GetHeartbeatTimeout();
            auto constexpr heartbeatInterval = std::chrono::seconds(8);

            while (!st.stop_requested())
            {
                auto const lastHeartbeatTime = m_diagCallers.GetLastHeartbeatTime(connectionId);
                if (lastHeartbeatTime + heartbeatTimeout < std::chrono::steady_clock::now())
                {
                    log_error("Heartbeat timeout, connection {} is still running.", connectionId);
                    OnConnectionRemove(connectionId);
                    break;
                }
                std::unique_lock<std::mutex> lock(m);
                cv.wait_for(lock, st, heartbeatInterval, []() { return false; });
            }
        });
    }

    if (drd->groupId != DCGM_GROUP_NULL)
    {
        // Verify group id is valid and update it if no GPU list was specified
        unsigned int gId = (uintptr_t)drd->groupId;

        dcgmReturn = m_coreProxy.VerifyAndUpdateGroupId(&gId);
        if (DCGM_ST_OK != dcgmReturn)
        {
            DCGM_LOG_ERROR << "Error: Bad group id " << gId << ": " << errorString(dcgmReturn);
            return dcgmReturn;
        }

        dcgmReturn = m_coreProxy.GetGroupEntities(gId, EntityListOption::ActiveOnly, entities);
        if (dcgmReturn != DCGM_ST_OK)
        {
            DCGM_LOG_ERROR << "Error: Failed to get group entities for group " << gId << ": "
                           << errorString(dcgmReturn);
            return dcgmReturn;
        }

        drd->groupId = (dcgmGpuGrp_t)(long long)gId; // save the updated value
    }

    if (action != DCGM_POLICY_ACTION_NONE)
    {
        for (unsigned int i = 0; i < entities.size(); i++)
        {
            /* Policies only work on GPUs for now */
            if (entities[i].entityGroupId != DCGM_FE_GPU)
            {
                continue;
            }

            unsigned int gpuId = entities[i].entityId;
            retAction          = ResetGpuAndEnforceConfig(gpuId, action, connectionId);

            if (retAction != DCGM_ST_OK)
            {
                retVal = retAction; /* Tell caller the error */
            }
        }
    }

    if ((drd->validate != DCGM_POLICY_VALID_NONE) || (strlen(drd->testNames[0]) > 0))
    {
        if (m_diagCallers.IsAlreadyStopped(connectionId))
        {
            log_debug("Caller already stopped.");
            return DCGM_ST_CALLER_ALREADY_STOPPED;
        }

        if (auto ret = CheckAndHandleRunningFlag(response); ret != DCGM_ST_OK)
        {
            return ret;
        }

        retValidation = RunDiag(drd, response, connectionId, statsPath);

        if (retValidation != DCGM_ST_OK)
        {
            retVal = retValidation; /* Tell caller the error */
        }
    }

    return retVal;
}

dcgmReturn_t DcgmDiagManager::CanRunNewNvvsInstance() const
{
    if (m_amShuttingDown)
    {
        DCGM_LOG_WARNING << "Not running diag due to DCGM shutting down.";
        return DCGM_ST_DIAG_ALREADY_RUNNING; // Not perfect but seems to be the sanest return that already exists
    }

    if (m_nvvsPID > 0)
    {
        // nvvs instance already running - do not launch a new one
        log_warning("Previous instance of nvvs is still running. PID: {}", m_nvvsPID);
        return DCGM_ST_DIAG_ALREADY_RUNNING;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmDiagManager::PauseResumeHostEngine(bool pause = false)
{
    dcgm_core_msg_pause_resume_v1 msg {};

    memset(&msg, 0, sizeof(msg));
    msg.header.length     = sizeof(msg);
    msg.header.moduleId   = DcgmModuleIdCore;
    msg.header.subCommand = DCGM_CORE_SR_PAUSE_RESUME;
    msg.header.version    = dcgm_core_msg_pause_resume_version1;
    msg.pause             = pause;

    dcgmReturn_t ret = m_coreProxy.SendModuleCommand(&msg);
    log_debug("PauseResumeHostEngine({}) returns {} ({})", pause, ret, errorString(ret));
    return ret;
}

dcgmReturn_t DcgmDiagManager::ReadDataFromFd(DcgmNs::Utils::FileHandle &dataFd, DcgmDiagResponseWrapper &response)
{
    int bytesRead;
    unsigned int receivedResultFrameNum = 0;
    constexpr size_t buffCapacity       = std::max({ sizeof(dcgmDiagStatus_v1),
                                                     sizeof(dcgmDiagResponse_v12),
                                                     sizeof(dcgmDiagResponse_v11),
                                                     sizeof(dcgmDiagResponse_v10),
                                                     sizeof(dcgmDiagResponse_v9),
                                                     sizeof(dcgmDiagResponse_v8),
                                                     sizeof(dcgmDiagResponse_v7) });
    static_assert(buffCapacity >= sizeof(unsigned int),
                  "buffCapacity must be greater than or equal to sizeof(unsigned int)");
    std::vector<std::byte> buffer(buffCapacity);

    while (true)
    {
        bytesRead = dataFd.ReadExact(buffer.data(), sizeof(unsigned int));
        if (bytesRead == 0)
        {
            // EOF
            break;
        }
        if (bytesRead < 0)
        {
            log_error("Error reading from data channel: {}", strerror(dataFd.GetErrno()));
            return DCGM_ST_NVVS_ERROR;
        }

        auto version        = GetStructVersion(buffer);
        size_t expectedSize = 0;
        switch (version)
        {
            case DcgmNs::Nvvs::c_runStatusVersion1:
                expectedSize = sizeof(DcgmNs::Nvvs::RunStatus_v1);
                break;
            case dcgmDiagStatus_version1:
                expectedSize = sizeof(dcgmDiagStatus_v1);
                break;
            case dcgmDiagResponse_version12:
                expectedSize = sizeof(dcgmDiagResponse_v12);
                break;
            case dcgmDiagResponse_version11:
                expectedSize = sizeof(dcgmDiagResponse_v11);
                break;
            case dcgmDiagResponse_version10:
                expectedSize = sizeof(dcgmDiagResponse_v10);
                break;
            case dcgmDiagResponse_version9:
                expectedSize = sizeof(dcgmDiagResponse_v9);
                break;
            case dcgmDiagResponse_version8:
                expectedSize = sizeof(dcgmDiagResponse_v8);
                break;
            case dcgmDiagResponse_version7:
                expectedSize = sizeof(dcgmDiagResponse_v7);
                break;
            default:
                log_error("Unexpected struct with version {} from nvvs channel", version);
                return DCGM_ST_NVVS_ERROR;
        }

        if (expectedSize > buffCapacity)
        {
            log_error("Expected size {} is greater than buffCapacity {}", expectedSize, buffCapacity);
            return DCGM_ST_NVVS_ERROR;
        }

        bytesRead = dataFd.ReadExact(buffer.data() + sizeof(unsigned int), expectedSize - sizeof(unsigned int));
        if (bytesRead == 0)
        {
            // EOF
            return DCGM_ST_NVVS_ERROR;
        }
        if (bytesRead < 0)
        {
            log_error("Error reading from data channel: {}", strerror(dataFd.GetErrno()));
            return DCGM_ST_NVVS_ERROR;
        }

        if (version == dcgmDiagStatus_version1)
        {
            UpdateDiagStatus({ buffer.data(), expectedSize });
        }
        else if (version == DcgmNs::Nvvs::c_runStatusVersion1)
        {
            DcgmNs::Nvvs::RunStatus_v1 status {};
            memcpy(&status, buffer.data(), sizeof(status));
            response.RecordGpuTemperatureStop(status.gpuTemperatureStop != 0);
        }
        else
        {
            auto const &ret = response.SetResult({ buffer.data(), expectedSize });
            if (ret != DCGM_ST_OK)
            {
                log_error("failed to set results, err: [{}]", ret);
                return ret;
            }
            receivedResultFrameNum++;
        }
    }

    if (receivedResultFrameNum == 0)
    {
        log_error("Diag result struct not received from NVVS.");
        return DCGM_ST_NVVS_ERROR;
    }
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmDiagManager::CheckAndHandleRunningFlag(DcgmDiagResponseWrapper &response)
{
    DcgmLockGuard lock(&m_mutex);
    if (m_diagRunningFlag.has_value() && m_diagRunningFlag->IsStopped())
    {
        log_info("Diagnostic is being stopped. Reason: {}", m_diagRunningFlag->GetStopReason());
        response.RecordSystemError(m_diagRunningFlag->GetStopReason());
        return DCGM_ST_DIAG_STOPPED;
    }
    return DCGM_ST_OK;
}

void DcgmDiagManager::OnConnectionRemove(dcgm_connection_id_t connectionId)
{
    if (!m_diagCallers.Exists(connectionId) || !m_diagCallers.IsHeartbeatEnabled(connectionId))
    {
        return;
    }

    DcgmLockGuard lock(&m_mutex);
    m_diagCallers.SetAlreadyStopped(connectionId);
    if (!m_connectionId.has_value() || m_connectionId.value() != connectionId)
    {
        return;
    }
    log_error("Stopping running diag for connection {}", connectionId);
    if (auto ret = StopRunningDiag("Stopped running diagnostic due to connection is no longer active");
        ret != DCGM_ST_OK)
    {
        log_debug("failed to stop running diag, err: [{}]", ret);
    }
}

void DcgmDiagManager::ReceiveHeartbeat(dcgm_connection_id_t connectionId)
{
    if (!m_diagCallers.Exists(connectionId))
    {
        return;
    }
    log_verbose("Received heartbeat from connection {}", connectionId);
    m_diagCallers.ReceiveHeartbeat(connectionId);
}

void DcgmDiagManager::OnAttachDetachGpus(bool isAttached)
{
    log_info("GPUs are {}, stopping diagnostic", isAttached ? "attached" : "detached");
    if (auto ret = StopRunningDiag("Stopped running diagnostic due to GPUs being attached or detached");
        ret != DCGM_ST_OK)
    {
        log_error("failed to stop running diag, err: [{}]", ret);
    }
}

dcgmReturn_t DcgmDiagManager::GetDetachedGpus(std::string const &entityIds,
                                              bool &isGpuWildcard,
                                              std::vector<DetachedGpuInfo> &detachedGpuInfos,
                                              bool &allDetached)
{
    // Check if this is a GPU-related request (wildcard or explicit)
    if (!HasGpuRequest(entityIds, isGpuWildcard))
    {
        allDetached   = false;
        isGpuWildcard = false;
        detachedGpuInfos.clear();
        return DCGM_ST_OK;
    }

    detachedGpuInfos.clear();

    // Get all GPUs from the system
    std::vector<dcgmcm_gpu_info_cached_t> allGpuInfos;
    dcgmReturn_t ret = m_coreProxy.GetAllGpuInfo(allGpuInfos);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to get GPU info: {}", errorString(ret));
        return ret;
    }

    std::vector<std::pair<unsigned, std::string>> allGpuIdUuids;
    std::unordered_map<unsigned int, DetachedGpuInfo> detachedGpuMap;

    // Get the detached GPUs
    for (auto const &gpuInfo : allGpuInfos)
    {
        allGpuIdUuids.emplace_back(gpuInfo.gpuId, gpuInfo.uuid);

        if (gpuInfo.status == DcgmEntityStatusDetached || gpuInfo.status == DcgmEntityStatusInaccessible)
        {
            DetachedGpuInfo info;
            info.gpuId       = gpuInfo.gpuId;
            info.status      = gpuInfo.status;
            info.skuDeviceId = fmt::format("{:04X}", gpuInfo.pciInfo.pciDeviceId >> 16);
            info.serialNum   = gpuInfo.serial;

            detachedGpuMap[gpuInfo.gpuId] = info;
        }
    }

    if (detachedGpuMap.empty())
    {
        allDetached = false;
        detachedGpuInfos.clear();
        return DCGM_ST_OK;
    }

    // Get the requested GPUs from entityIds
    std::vector<unsigned int> requestedGpuIds;
    if (isGpuWildcard)
    {
        // For GPU wildcard (*, gpu:*, g:*), all GPUs are considered "requested"
        for (auto const &[gpuId, uuid] : allGpuIdUuids)
        {
            requestedGpuIds.push_back(gpuId);
        }
    }
    else
    {
        // Get MIG hierarchy for parsing, use empty hierarchy if it fails
        dcgmMigHierarchy_v2 migHierarchy {};
        migHierarchy.version = dcgmMigHierarchy_version2;
        migHierarchy.count   = 0;

        auto ret = m_coreProxy.GetGpuInstanceHierarchy(migHierarchy);
        if (ret != DCGM_ST_OK)
        {
            log_debug("GetGpuInstanceHierarchy failed with {}, using empty hierarchy for parsing", errorString(ret));
        }

        auto requestedGpuIdsResult = DcgmNs::ParseEntityIdsAndFilterGpu(migHierarchy, allGpuIdUuids, entityIds);
        if (!requestedGpuIdsResult.has_value())
        {
            log_error("Failed to parse entity ids {}: {}", entityIds, errorString(requestedGpuIdsResult.error()));
            return requestedGpuIdsResult.error();
        }
        requestedGpuIds = std::move(*requestedGpuIdsResult);
    }

    // Find intersection: which detached GPUs were actually requested?
    for (auto const &gpuId : requestedGpuIds)
    {
        if (auto it = detachedGpuMap.find(gpuId); it != detachedGpuMap.end())
        {
            detachedGpuInfos.push_back(it->second);
        }
    }

    // Check if all requested GPUs (that exist in system) are detached
    if (!requestedGpuIds.empty() && detachedGpuInfos.size() == requestedGpuIds.size())
    {
        allDetached = true;
    }

    return DCGM_ST_OK;
}

bool DcgmDiagManager::HasGpuRequest(std::string const &gpuIdsStr, bool &isGpuWildcard)
{
    auto tokens           = DcgmNs::Split(gpuIdsStr, ',');
    bool hasGpuToken      = false;
    bool hasWildcardToken = false;

    for (auto const &tokenView : tokens)
    {
        // Remove empty spaces
        std::string token = DcgmNs::Trim(tokenView);

        // Skip empty tokens
        if (token.empty())
        {
            continue;
        }

        // Skip MIG patterns (contain '/')
        if (token.find('/') != std::string::npos)
        {
            continue;
        }

        // Skip non-GPU entity prefixes
        if (DcgmNs::EntityPrefixes::IsNonGpuPrefix(token))
        {
            continue;
        }

        // GPU wildcard: "*", "gpu:*", "g:*"
        if (token == "*" || token == "gpu:*" || token == "g:*")
        {
            hasGpuToken      = true;
            hasWildcardToken = true;
            continue;
        }

        // Explicit GPU with prefix: "gpu:0", "g:1"
        if (token.starts_with("gpu:") || token.starts_with("g:"))
        {
            hasGpuToken = true;
            continue;
        }

        // GPU range without prefix: "{0-2}"
        if (token.contains('{') && token.contains('}') && !token.contains(':'))
        {
            hasGpuToken = true;
            continue;
        }

        // Plain number without prefix (default = GPU): "0", "1", "2"
        bool isNumber = std::ranges::all_of(token, [](char c) { return std::isdigit(c); });
        if (isNumber)
        {
            hasGpuToken = true;
        }
    }

    if (!hasGpuToken)
    {
        log_debug("Skipping detached GPU handling for non-GPU request: {}", gpuIdsStr);
        return false;
    }

    isGpuWildcard = hasWildcardToken;
    return true;
}

void DcgmDiagManager::HandleDetachedGpuResponse(std::vector<DetachedGpuInfo> &detachedGpuInfos,
                                                DcgmDiagResponseWrapper &response,
                                                bool isTestResultFailed)
{
    // Add per-test results for each detached GPU
    for (auto const &info : detachedGpuInfos)
    {
        if (auto addRet = response.AddGpuStatusToAllTests(
                info.gpuId, info.status, info.skuDeviceId, info.serialNum, isTestResultFailed);
            addRet != DCGM_ST_OK)
        {
            log_error("Failed to add detached GPU {} to response: {}", info.gpuId, errorString(addRet));
        }
    }
}

void DcgmDiagManager::HandleDetachedInaccessibleGpus(DcgmDiagResponseWrapper &response,
                                                     std::string const &fakeGpuIds,
                                                     std::string const &entityIds)
{
    std::string const &entityIdsStr = !fakeGpuIds.empty() ? fakeGpuIds : entityIds;
    bool allDetached                = false;
    bool isGpuWildcard              = false;
    std::vector<DetachedGpuInfo> detachedGpuInfos;

    if (auto ret = GetDetachedGpus(entityIdsStr, isGpuWildcard, detachedGpuInfos, allDetached); ret != DCGM_ST_OK)
    {
        log_debug("Failed to get detached GPUs: {}", errorString(ret));
    }

    if (!detachedGpuInfos.empty())
    {
        if (allDetached)
        {
            std::string sysError = fmt::format("All {} requested GPUs are detached. No diagnostic will be run.",
                                               detachedGpuInfos.size());
            response.RecordSystemError(sysError);
        }
        else
        {
            HandleDetachedGpuResponse(detachedGpuInfos, response, !isGpuWildcard);
        }
    }
}

dcgmReturn_t DcgmDiagManager::AddDebugLogFile(std::vector<std::string> &cmdArgs,
                                              dcgmRunDiag_v12 const &drd,
                                              ExecuteWithServiceAccount useServiceAccount) const
{
    auto const length = strnlen(drd.debugLogFile, sizeof(drd.debugLogFile));
    if (length == sizeof(drd.debugLogFile))
    {
        return DCGM_ST_BADPARAM;
    }
    std::string_view const filename(drd.debugLogFile, length);
    if (filename == "-")
    {
        cmdArgs.emplace_back("-l");
        cmdArgs.emplace_back(filename);
        return DCGM_ST_OK;
    }
    if (!filename.empty() && !dcgm_diag_common_is_valid_log_filename(filename))
    {
        return DCGM_ST_BADPARAM;
    }
    std::string configuredLogFile;
    if (auto const ret = m_coreProxy.GetConfiguredLogFilePath(configuredLogFile); ret != DCGM_ST_OK)
    {
        return ret;
    }
    if (filename.empty() && configuredLogFile == "-")
    {
        return DCGM_ST_OK;
    }
    auto const resolved = dcgm_diag_common_resolve_log_filename(configuredLogFile, filename);
    if (!resolved)
    {
        return DCGM_ST_BADPARAM;
    }
    auto const directory = std::filesystem::path(*resolved).parent_path();
    if (mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST)
    {
        return DCGM_ST_GENERIC_ERROR;
    }
    DcgmNs::Utils::FileHandle directoryFd(open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (directoryFd.Get() < 0)
    {
        return DCGM_ST_GENERIC_ERROR;
    }
    if (useServiceAccount == ExecuteWithServiceAccount::Yes)
    {
        std::string account;
        if (auto const ret = m_coreProxy.GetServiceAccount(account); ret != DCGM_ST_OK)
        {
            return ret;
        }
        if (!account.empty())
        {
            auto const credentials = m_userCredentialsOps.GetUserCredentials(account.c_str());
            if (!credentials.has_value())
            {
                return DCGM_ST_BADPARAM;
            }
            if (fchown(directoryFd.Get(), credentials->uid, credentials->gid) != 0
                || fchmod(directoryFd.Get(), S_IRWXU) != 0)
            {
                return DCGM_ST_GENERIC_ERROR;
            }
        }
    }
    cmdArgs.emplace_back("-l");
    cmdArgs.push_back(*resolved);
    return DCGM_ST_OK;
}

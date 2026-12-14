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

#include <atomic>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#include "DcgmDiagCallers.h"
#include "DcgmDiagResponseWrapper.h"
#include "DcgmMutex.h"
#include "DcgmUtilities.h"
#include "PluginStrings.h"
#include "UserCredentialsOpsAnyValue.hpp"
#include "dcgm_agent.h"
#include "dcgm_structs.h"
#include <DcgmCoreProxy.h>
#include <fmt/format.h>
#include <json/json.h>
#include <unordered_set>

#define NVVS_PLUGIN_DIR "NVVS_PLUGIN_DIR"

namespace DcgmNs::Diag
{

/** Whether a privileged diagnostic rerun was executed. */
enum class WasExecuted_t : bool
{
    WAS_NOT_EXECUTED,
    WAS_EXECUTED
};

} // namespace DcgmNs::Diag

struct DetachedGpuInfo
{
    unsigned int gpuId;        //!< GPU ID
    DcgmEntityStatus_t status; //!< Status (Detached or Inaccessible)
    std::string skuDeviceId;   //!< PCI device ID (formatted as hex string, e.g., "2335")
    std::string serialNum;     //!< GPU serial number
};

class DiagRunningFlag
{
public:
    DiagRunningFlag() = default;

    bool IsStopped() const
    {
        return m_stopDiag;
    }

    void Stop(std::string reason)
    {
        m_stopDiag = true;
        m_reason   = std::move(reason);
    }

    std::string GetStopReason() const
    {
        return m_reason;
    }

private:
    bool m_stopDiag = false;
    std::string m_reason;
};

class DcgmDiagManager
{
public:
    /* ctor/dtor responsible for nvmlInit/nvmlShutdown in case not already open */
    explicit DcgmDiagManager(dcgmCoreCallbacks_t &dcc,
                             UserCredentialsOpsAnyValue userCredentialsOps = UserCredentialsOps {});

    ~DcgmDiagManager();

    /**
     * Detects if the NVVS_BIN_PATH Environment Variable is set
     * Validate the given path to the nvvs binary to use
     * Decides whether to use the default path or the path set by the user
     */
    std::string GetNvvsBinPath();


    /**
     * Possibly reset the GPU and enforce its config as part of a policy action
     */
    dcgmReturn_t ResetGpuAndEnforceConfig(unsigned int gpuId,
                                          dcgmPolicyAction_t action,
                                          dcgm_connection_id_t connectionId);

    /**
     * Perform the specified validation.
     * @param[in,out] drd Diagnostic request; NVVS and EUD handling may update it.
     * @param[in,out] response Diagnostic results.
     * @param[in] connectionId Calling connection.
     * @param[in] statsPath Host-selected statistics directory. Empty leaves the NVVS default unchanged.
     * @return
     * - DCGM_ST_OK on success.
     * - DCGM_ST_GROUP_IS_EMPTY or DCGM_ST_GROUP_INCOMPATIBLE for an unsuitable group.
     * - DCGM_ST_BADPARAM for invalid diagnostic parameters.
     * - DCGM_ST_CALLER_ALREADY_STOPPED if the caller has stopped the diagnostic.
     * - An error from group queries, running-state checks, NVVS or EUD.
     */
    dcgmReturn_t RunDiag(dcgmRunDiag_v12 *drd,
                         DcgmDiagResponseWrapper &response,
                         dcgm_connection_id_t connectionId,
                         std::string_view statsPath = {});

    /** Adds exact full-GPU profile guidance to a current diagnostic's incompatible-MIG system error.
     *
     * @param[in,out] response Response whose current errors are checked against the GPU's MIG hierarchy.
     * @note Leaves the error unchanged unless a partial layout and complete trustworthy names are verified.
     *       Preserves the original error prefix, error code, and other entries. Invoke after the diagnostic's
     *       resource reservation has been released and without holding a lock across the core/NVML requests.
     */
    void EnrichMigConfigurationError(DcgmDiagResponseWrapper &response);

    /**
     * Run the diagnostic and requested policy action.
     * @param[in,out] drd Diagnostic request; group resolution and diagnostic handling may update it.
     * @param[in] action Policy action to perform.
     * @param[in,out] response Diagnostic results.
     * @param[in] connectionId Calling connection.
     * @param[in] statsPath Host-selected statistics directory. Empty leaves the NVVS default unchanged.
     * @return DCGM_ST_OK on success; DCGM_ST_CALLER_ALREADY_STOPPED, or an error returned by resource initialization,
     *         group queries, running-state checks, policy action, or RunDiag.
     */
    dcgmReturn_t RunDiagAndAction(dcgmRunDiag_v12 *drd,
                                  dcgmPolicyAction_t action,
                                  DcgmDiagResponseWrapper &response,
                                  dcgm_connection_id_t connectionId,
                                  std::string_view statsPath = {});

    /*
     * Stops a running diagnostic if any. Does not stop diagnostics that are not launched by nv-hostengine .
     *
     * @param reason - the reason for stopping the diagnostic
     * Returns: DCGM_ST_OK on success or if no diagnostic is currently running.
     *          DCGM_ST_* on failure. Currently there are no failure conditions.
     */
    dcgmReturn_t StopRunningDiag(std::string const &reason);

    /**
     * Enforces User defined configuration for the GPU
     * @param gpuId
     * @param connectionId
     * @return
     */
    dcgmReturn_t EnforceGPUConfiguration(unsigned int gpuId, dcgm_connection_id_t connectionId);


    enum class ExecuteWithServiceAccount
    {
        No,
        Yes,
    };

    /* Execute NVVS.
     * Currently output is stored in a local variable and JSON output is not collected but
     * place holders are there for when these pieces should be inserted
     */
    dcgmReturn_t PerformNVVSExecute(std::string *stdoutStr,
                                    std::string *stderrStr,
                                    dcgmRunDiag_v12 *drd,
                                    DcgmDiagResponseWrapper &response,
                                    dcgm_connection_id_t connectionId,
                                    std::string const &fakeGpuIds               = "",
                                    std::string const &entityIds                = "",
                                    ExecuteWithServiceAccount useServiceAccount = ExecuteWithServiceAccount::Yes,
                                    std::string_view statsPath                  = {});

    /* Should not be made public... for testing purposes only */
    dcgmReturn_t PerformDummyTestExecute(std::string *stdoutStr, std::string *stderrStr);

    using ConfigFileCleanupType = DcgmNs::Defer<std::function<void()>>;
    using ConfigFileGuard       = std::optional<ConfigFileCleanupType>;
    /*************************************************************************/
    /*
     * Create the nvvs command for execution.
     *
     * The executable to run and its arguments are placed in the cmds vector.
     *
     * @param cmdArgs: vector in which the args will be stored
     * @param statsPath: host-selected statistics directory; empty preserves the NVVS configuration.
     * @param drd: struct containing details for the diag to run
     * @param diagResponseVersion: expected diag response version to be returned from nvvs.
     * @param configFileGuard: guard for the config file cleanup
     * @param fakeGpuIds: csv list of fake gpu ids for the nvvs command
     * @param entityIds: entity ids for the nvvs command
     *
     * Returns: DCGM_ST_OK on SUCCESS
     *          DCGM_ST_BADPARAM if the given cmdArgs vector is non-empty
     *
     */
    dcgmReturn_t CreateNvvsCommand(std::vector<std::string> &cmdArgs,
                                   dcgmRunDiag_v12 *drd,
                                   unsigned int diagResponseVersion,
                                   ConfigFileGuard &configFileGuard,
                                   std::string const &fakeGpuIds               = "",
                                   std::string const &entityIds                = "",
                                   ExecuteWithServiceAccount useServiceAccount = ExecuteWithServiceAccount::Yes,
                                   std::string_view statsPath                  = {});

    /* perform external command - switched to public for testing*/
    dcgmReturn_t PerformExternalCommand(std::vector<std::string> &args,
                                        DcgmDiagResponseWrapper &response,
                                        dcgm_connection_id_t connectionId,
                                        std::string *stdoutStr,
                                        std::string *stderrStr,
                                        ExecuteWithServiceAccount useServiceAccount = ExecuteWithServiceAccount::Yes);

    /**
     * Called when a connection is removed.
     * @param connectionId
     */
    void OnConnectionRemove(dcgm_connection_id_t connectionId);

    /**
     * Receive a heartbeat.
     * @param connectionId
     */
    void ReceiveHeartbeat(dcgm_connection_id_t connectionId);

    /**
     * Called when GPUs are attached or detached.
     * @param isAttached - true if the GPUs are attached, false if the GPUs are detached
     */
    void OnAttachDetachGpus(bool isAttached);

protected:
    /* variables */
    const std::string m_nvvsPath;

    /* Variables for ensuring only one instance of nvvs is running at a time */
    mutable DcgmMutex m_mutex; // mutex for m_nvvsPid and m_ticket
    pid_t m_nvvsPID;           // Do not directly modify this variable. Use UpdateRunningNvvsState instead.
    uint64_t m_ticket;         // Ticket used to prevent invalid updates to pid of child process.
    ChildProcessHandle_t m_childProcessHandle; // Handle for the spawned child process
    std::optional<dcgm_connection_id_t>
        m_connectionId; // Which connection is executing the nvvs, std::nullopt if nvvs is not running
    std::optional<DiagRunningFlag>
        m_diagRunningFlag; // This optional will indicate an ongoing diagnostic; it will be set
                           // to `std::nullopt` when no diagnostic is active. If present, it can
                           // be used to ask the worker to leave early and avoid invoking NVVS.

    /* pointers to libdcgm callback functions */
    DcgmCoreProxy m_coreProxy;

    bool m_amShuttingDown; /* Is the diag manager in the process of shutting down?. This
                              is guarded by m_mutex and only set by ~DcgmDiagManager() */

    mutable std::atomic_size_t m_nextMatrixSeedIndex { 0 }; /* Next matrix seed for a diagnostic NVVS process */

    /* Information about the callers of the diag */
    DcgmDiagCallers m_diagCallers;

    /* Map to hold plugin name - plugin test result mapping */
    std::unordered_map<std::string, unsigned short> const m_testNameResultFieldId
        = { { MEMORY_PLUGIN_NAME, DCGM_FI_DEV_DIAG_MEMORY_RESULT },
            { DIAGNOSTIC_PLUGIN_NAME, DCGM_FI_DEV_DIAG_DIAGNOSTIC_RESULT },
            { PCIE_PLUGIN_NAME, DCGM_FI_DEV_DIAG_PCIE_RESULT },
            { TS_PLUGIN_NAME, DCGM_FI_DEV_DIAG_TARGETED_STRESS_RESULT },
            { TP_PLUGIN_NAME, DCGM_FI_DEV_DIAG_TARGETED_POWER_RESULT },
            { MEMBW_PLUGIN_NAME, DCGM_FI_DEV_DIAG_MEMORY_BANDWIDTH_RESULT },
            { MEMTEST_PLUGIN_NAME, DCGM_FI_DEV_DIAG_MEMTEST_RESULT },
            { PULSE_TEST_PLUGIN_NAME, DCGM_FI_DEV_DIAG_PULSE_TEST_RESULT },
            { EUD_PLUGIN_NAME, DCGM_FI_DEV_DIAG_EUD_RESULT },
            { CPU_EUD_TEST_NAME, DCGM_FI_DEV_DIAG_CPU_EUD_RESULT },
            { SW_PLUGIN_NAME, DCGM_FI_DEV_DIAG_SOFTWARE_RESULT },
            { NVBANDWIDTH_PLUGIN_NAME, DCGM_FI_DEV_DIAG_NVBANDWIDTH_RESULT },
            { NCCL_TESTS_PLUGIN_NAME, DCGM_FI_DEV_DIAG_NCCL_TESTS_RESULT },
            { CPU_SDC_PLUGIN_NAME, DCGM_FI_DEV_DIAG_CPU_SDC_RESULT },
            { NIC_EUD_PLUGIN_NAME, DCGM_FI_DEV_DIAG_NIC_EUD_RESULT } };

    /* User-credential lookup, injectable for unit tests */
    UserCredentialsOpsAnyValue m_userCredentialsOps;

    /* methods */

    static unsigned int GetTestIndex(const std::string &testName);

    /*
     * Get a ticket for updating the PID of nvvs child. The ticket helps ensure that updates to the child PID are valid.
     *
     * Caller MUST ensure that m_mutex is locked by the calling thread before calling this method.
     */
    uint64_t GetTicket();

    /*
     * Updates the PID of the nvvs child and the connection id of the nvvs caller.
     * myTicket is used to ensure that the current thread is allowed to update the pid. (e.g. ensure another thread
     * has not modified the PID since the calling thread last updated it.)
     *
     * @param value[in] - the PID of the nvvs child
     * @param myTicket[in] - the ticket used to prevent invalid updates to pid of child process
     * @param connectionId[in] - the connection id of the nvvs caller
     */
    void UpdateRunningNvvsState(pid_t value, uint64_t myTicket, std::optional<dcgm_connection_id_t> connectionId);

    /*
     * Adds the arguments related to the run option based on the contents of the dcgmRunDiag_v12 struct.
     */
    dcgmReturn_t AddRunOptions(std::vector<std::string> &cmdArgs, dcgmRunDiag_v12 *drd) const;

    dcgmReturn_t AddDebugLogFile(std::vector<std::string> &cmdArgs,
                                 dcgmRunDiag_v12 const &drd,
                                 ExecuteWithServiceAccount useServiceAccount) const;

    dcgmReturn_t AddMiscellaneousNvvsOptions(std::vector<std::string> &cmdArgs,
                                             dcgmRunDiag_v12 *drd,
                                             std::string const &fakeGpuIds,
                                             std::string const &entityIds,
                                             std::string_view statsPath = {}) const;

    /*
     * Kill an active NVVS process within the specified number of retries.
     *
     * @param maxRetires[in] - number of times to retry killing NVVS. NOTE: must be at least 3 to send a SIGKILL
     * @return DCGM_ST_OK if the process was killed
     *         DCGM_ST_NOT_KILLED if the process wouldn't die
     */
    dcgmReturn_t KillActiveNvvs(unsigned int maxRetries);

    static std::string GetCompareTestName(const std::string &testname);

    /*
     * If drd->configFileContents is non-empty, writes it to a temporary /tmp/tmp-dcgm-* file,
     * appends --config <path> to cmdArgs, and populates configFileGuard with a RAII guard
     * that will unlink the file when it fires.
     * If drd->configFileContents is empty, appends --configless to cmdArgs instead and leaves
     * configFileGuard empty.
     * On any error after the file is created, the file is deleted before returning.
     *
     * @param drd             : struct containing details for the diag to run
     * @param cmdArgs         : command arguments vector to append --config or --configless to
     * @param configFileGuard : receives ownership of the temp file cleanup on success
     *
     * Returns: DCGM_ST_OK on success, DCGM_ST_GENERIC_ERROR on failure
     */
    dcgmReturn_t AddConfigFile(dcgmRunDiag_v12 *drd,
                               std::vector<std::string> &cmdArgs,
                               ConfigFileGuard &configFileGuard) const;
    static void AppendDummyArgs(std::vector<std::string> &args);
    dcgmReturn_t CanRunNewNvvsInstance() const;

    /**
     * Pause or resume the HostEngine.
     *
     * @param pause - if true, pause, else resume
     * @return Result from m_coreProxy.SendModuleCommand()
     * @see DcgmCoreProxy::SendModuleCommand
     */
    dcgmReturn_t PauseResumeHostEngine(bool pause);

    std::tuple<DcgmNs::Diag::WasExecuted_t, dcgmReturn_t> RerunEudDiagAsRoot(
        dcgmRunDiag_v12 *drd,
        std::string const &fakeGpuIds,
        std::string const &entityIds,
        std::unordered_set<std::string> const &testNames,
        dcgmReturn_t lastRunRet,
        DcgmDiagResponseWrapper &response,
        dcgm_connection_id_t connectionId,
        std::string_view statsPath);

    /**
     * Update the diag status field in the Cache Manager.
     *
     * @param data - dcgmDiagStatus_t struct data
     */
    void UpdateDiagStatus(std::span<std::byte> data) const;

    /**
     * Read data from a file descriptor.
     *
     * @param fd - the file descriptor to read from
     * @param response - the response wrapper to update
     */
    dcgmReturn_t ReadDataFromFd(DcgmNs::Utils::FileHandle &dataFd, DcgmDiagResponseWrapper &response);

    /**
     * Check if the diagnostic is being stopped and handle it.
     *
     * @param response - the response wrapper to update
     */
    dcgmReturn_t CheckAndHandleRunningFlag(DcgmDiagResponseWrapper &response);

    /**
     * Get detached or inaccessible GPUs from the requested entities.
     *
     * @param[in] entityIds - the entity IDs string (e.g., "0,1,2" or "gpu:0,1" or "*")
     * @param[out] isGpuWildcard - set to true if the request contains GPU wildcard tokens (*, gpu:*, g:*)
     * @param[out] detachedGpuInfos - vector of DetachedGpuInfo with GPU IDs, status, and SKU device ID
     * @param[out] allDetached - Set to true if all requested GPUs are detached or inaccessible; false otherwise
     * @return DCGM_ST_OK on success, error code otherwise
     */
    dcgmReturn_t GetDetachedGpus(std::string const &entityIds,
                                 bool &isGpuWildcard,
                                 std::vector<DetachedGpuInfo> &detachedGpuInfos,
                                 bool &allDetached);

    /**
     * Parse entityIds via the core proxy.
     *
     * GPU inventory and MIG hierarchy lookups may fail. Numeric and brace GPU
     * selectors still parse with empty metadata. GPU wildcards fail closed if
     * GetAllGpuInfo fails. Instance and compute-instance selectors fail closed
     * if GetGpuInstanceHierarchy fails, returning that lookup's status.
     *
     * @param[in] entityIds Entity-id selector text
     * @return GPU ids on success, or a dcgmReturn_t parse or metadata-lookup failure
     */
    DcgmResult<std::vector<std::uint32_t>> ParseEntityIdsAndFilterGpu(std::string_view entityIds);

    /**
     * Check if entity IDs string contains any GPU-related request.
     *
     * Parses comma-separated tokens to identify GPU entities and wildcard patterns.
     * Returns false for requests containing only non-GPU entities / MIG patterns.
     *
     * @param[in] gpuIdsStr - Entity IDs string with comma-separated tokens
     * @param[out] isGpuWildcard - Set to true if request contains GPU wildcard tokens (*, gpu:*, g:*)
     * @return true if this contains at least one GPU-related token, false otherwise
     */
    bool HasGpuRequest(std::string const &gpuIdsStr, bool &isGpuWildcard);

    /**
     * Handle detached or inaccessible GPUs after NVVS execution.
     * Updates the response with detached GPU information.
     *
     * @param[in] detachedGpuInfos - Vector of DetachedGpuInfo with GPU information
     * @param[in,out] response - The diagnostic response to update
     * @param[in] isTestResultFailed - If true, mark test results as FAIL; if false, keep as NOT_RUN
     */
    void HandleDetachedGpuResponse(std::vector<DetachedGpuInfo> &detachedGpuInfos,
                                   DcgmDiagResponseWrapper &response,
                                   bool isTestResultFailed);

    /**
     * Handle detached or inaccessible GPUs after NVVS execution.
     * Updates the response with detached GPU information.
     *
     * @param[in] response - The diagnostic response to update
     * @param[in] fakeGpuIds - The fake GPU IDs string
     * @param[in] entityIds - The entity IDs string
     */
    void HandleDetachedInaccessibleGpus(DcgmDiagResponseWrapper &response,
                                        std::string const &fakeGpuIds,
                                        std::string const &entityIds);
};

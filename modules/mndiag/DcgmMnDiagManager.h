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

#ifndef DCGM_MNDIAG_MANAGER_H
#define DCGM_MNDIAG_MANAGER_H

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fmt/format.h>
#include <functional>
#include <json/json.h>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "DcgmMutex.h"
#include "DcgmUtilities.h"
#include "MnDiagCommon.h"
#include "MnDiagConnectionTypes.h"
#include "MnDiagMpiRunner.h"
#include "MnDiagSkuConfig.h"
#include "dcgm_agent.h"
#include "dcgm_mndiag_structs.hpp"
#include "dcgm_structs.h"
#include <DcgmCoreProxy.h>
#include <DcgmOpsAnyRef.hpp>
#include <DcgmResourceHandle.h>

#include "DcgmCoreProxyBase.h"
#include "DcgmResourceHandleBase.h"
#include "DcgmResourceHandleFactoryBase.h"
#include "MnDiagConnectionManagerBase.h"
#include "MnDiagMpiRunnerFactoryBase.h"
#include "MnDiagStateMachineBase.h"
#include "MnDiagWorkloadFile.h"

/**
 * Information about the current test
 */
struct TestInfo
{
    dcgmMultinodeTestType_t testType { dcgmMultinodeTestType_t::mnubergemm }; //!< Type of the test
    std::string testName;                                                     //!< Name of the test
    std::string testBinaryPath;                                               //!< Path to the test binary
    std::string testPrefix;                   //!< Test parameter prefix (e.g. "mnubergemm.")
    std::chrono::seconds startupAllowance {}; //!< Startup allowance added to time_to_run; zero means the default
};

class DcgmMnDiagManager
{
public:
    /**
     * Creates a manager using a borrowed DCGM operations implementation.
     *
     * @param[in] dcc Core callback functions supplied by the module.
     * @param[in] dcgmOps Borrowed DCGM operations implementation. The caller must keep it alive for the manager
     * lifetime.
     */
    DcgmMnDiagManager(dcgmCoreCallbacks_t &dcc, DcgmNs::DcgmOpsAnyRef const &dcgmOps);

    ~DcgmMnDiagManager();

    /**
     * Run a head-node diagnostic while holding exclusive run admission through cleanup.
     *
     * @param[in] params Host list and diagnostic settings.
     * @param[in] effectiveUid Effective UID of the caller.
     * @param[out] response Diagnostic response populated when execution reaches the runner.
     * @param[in] connectionId Connection that owns disconnect-driven cancellation for this run.
     * @return `DCGM_ST_OK` when execution and cleanup succeed.
     * @return `DCGM_ST_IN_USE` when another head-node run owns admission.
     * @return A validation, setup, execution, or cleanup error from the corresponding diagnostic phase.
     * @note Thread-safe. Concurrent calls are serialized by head-node run admission.
     */
    dcgmReturn_t HandleRunHeadNode(dcgmRunMnDiag_t const &params,
                                   uid_t effectiveUid,
                                   dcgmMnDiagResponse_t &response,
                                   dcgm_connection_id_t connectionId);

    /**
     * Request cancellation when the initiating client disconnects.
     *
     * Disconnects from other clients and repeated disconnects are successful no-ops. This callback requests
     * cancellation only; the run-owning thread performs teardown.
     *
     * @param[in] connectionId Connection reported by the core disconnect notification.
     * @return `DCGM_ST_OK` when no matching run is active, cancellation was already requested, or the stop signal was
     * sent.
     * @return A child-process error when the stop signal could not be sent.
     * @note Thread-safe.
     */
    dcgmReturn_t HandleClientDisconnect(dcgm_connection_id_t connectionId);

    /**
     * Request cancellation of the active head-node diagnostic and wait for owner-driven cleanup.
     *
     * @return `DCGM_ST_OK` when idle or cleanup completed after cancellation.
     * @return `DCGM_ST_TIMEOUT` when cleanup did not complete within the lifecycle timeout.
     * @return A child-process error when the cancellation signal could not be sent.
     * @note Thread-safe. Simultaneous callers wait for the same owner-driven cleanup.
     */
    dcgmReturn_t StopHeadNode();

    // Methods for handling remote node requests
    dcgmReturn_t HandleReserveResources(dcgm_module_command_header_t *moduleCommand);
    dcgmReturn_t HandleReleaseResources(dcgm_module_command_header_t *moduleCommand);
    dcgmReturn_t HandleDetectProcess(dcgm_module_command_header_t *moduleCommand);
    dcgmReturn_t HandleBroadcastRunParameters(dcgm_module_command_header_t *moduleCommand);
    dcgmReturn_t HandleGetNodeInfo(dcgm_module_command_header_t *moduleCommand);
    dcgmReturn_t HandleBroadcastEnvVariables(dcgm_module_command_header_t *moduleCommand);

    // Methods to manage authorization
    dcgmReturn_t HandleAuthorizeConnection(size_t connectionId);
    dcgmReturn_t HandleRevokeAuthorization(size_t connectionId);
    dcgmReturn_t HandleIsConnectionAuthorized(size_t connectionId);

    std::unordered_map<std::string, DcgmNs::MnDiag::MnDiagSkuSettings> GetSupportedSkus();

    /** @name Dependency-injection setters
     *
     * Replace the default collaborator created by the constructor. Intended
     * for production composition variants and test-mock injection.
     */
    ///@{

    /** Replace the connection and tunnel lifecycle manager.
     *
     * @param[in] connectionManager Owning pointer to the new manager.
     */
    void SetConnectionManager(std::unique_ptr<MnDiagConnectionManagerBase> connectionManager);

    /** Replace the diagnostic lifecycle state machine.
     *
     * @param[in] stateMachine Owning pointer to the new state machine.
     */
    void SetStateMachine(std::unique_ptr<MnDiagStateMachineBase> stateMachine);

    /** Replace the DCGM core proxy.
     *
     * The default @c MnDiagConnectionManager holds a reference to the active
     * core proxy.  Call @c SetConnectionManager after this method when the
     * connection manager must observe the new proxy.
     *
     * @param[in] coreProxy Owning pointer to the new core proxy.
     */
    void SetCoreProxy(std::unique_ptr<DcgmCoreProxyBase> coreProxy);

    /** Replace the resource handle factory.
     *
     * @param[in] factory Owning pointer to the new factory.
     */
    void SetResourceHandleFactory(std::unique_ptr<DcgmResourceHandleFactoryBase> factory);

    /** Replace the MPI runner factory.
     *
     * @param[in] factory Owning pointer to the new factory.
     */
    void SetMpiRunnerFactory(std::unique_ptr<MnDiagMpiRunnerFactoryBase> factory);

    /** Replace the filesystem operations used to write and remove workload files.
     *
     * @param[in] ops Owning pointer to the new operations.
     */
    void SetWorkloadFileOps(std::unique_ptr<MnDiagDetail::MnDiagWorkloadFileOpsBase> ops);
    ///@}

    /** Configure process-detection timing.
     *
     * @param[in] timeout        Maximum time to wait for process detection.
     * @param[in] retryInterval  Interval between detection attempts.
     */
    void SetProcessDetectionParams(std::chrono::seconds timeout, std::chrono::milliseconds retryInterval);

    /** Get the current diagnostic status.
     *
     * @return The current status of the diagnostic.
     */
    MnDiagStatus GetStatus();

    /** Look up the mndiag settings of the local GPUs' SKU.
     *
     * The `deviceId + ssid` entry takes precedence over the `deviceId` entry.
     *
     * @return The matched SKU settings when all local GPUs are the same supported SKU,
     *         or `std::nullopt` when the local GPU devices are not supported for
     *         multi-node diagnostics.
     */
    std::optional<DcgmNs::MnDiag::MnDiagSkuSettings> GetLocalSkuSettings();

    /** Get the per-host metadata map for the current cluster.
     *
     * @return Const reference to the hostname-to-nodeInfo map.
     */
    nodeInfoMap_t const &GetNodeInfoMap() const;

    /** Get the MPI runner factory.
     *
     * @return Raw pointer to the current factory. The caller must not delete it.
     */
    MnDiagMpiRunnerFactoryBase *GetMpiRunnerFactory();

    /** Get the DCGM core proxy.
     *
     * @return Raw pointer to the current core proxy. The caller must not delete it.
     */
    DcgmCoreProxyBase *GetCoreProxy();

    /** Get the connection manager.
     *
     * @return Raw pointer to the current connection manager. The caller must not delete it.
     */
    MnDiagConnectionManagerBase *GetConnectionManager();

    /** Check whether a resource handle is currently held.
     *
     * @return `true` when a resource handle exists.
     */
    bool HasResourceHandle() const;

    /** Create a status-update callback bound to this manager.
     *
     * Useful for wiring a mock state machine to the same status path that the
     * production state machine adapter uses.
     *
     * @return A callable that sets the diagnostic status.
     */
    std::function<void(MnDiagStatus)> MakeStatusCallback();

    /** @name Internal operations
     *
     * Exposed as public so that tests and module-layer code can exercise
     * individual phases. These are sub-steps of `HandleRunHeadNode` and the
     * `Handle*` request handlers.
     */
    ///@{

    /** Acquire local diagnostic resources via the resource handle factory.
     *
     * @return @c DCGM_ST_OK on success, or an error code if the resource is
     *         already in use.
     */
    dcgmReturn_t AcquireResources();

    /** Release previously acquired local diagnostic resources.
     *
     * @return @c DCGM_ST_OK.
     */
    dcgmReturn_t ReleaseResources();

    /** Reserve diagnostic resources on all remote nodes.
     *
     * @param[in] testType The multinode test type being run.
     * @return @c DCGM_ST_OK on success, or @c DCGM_ST_IN_USE if a remote
     *         node cannot reserve resources.
     */
    dcgmReturn_t ReserveRemoteResources(dcgmMultinodeTestType_t testType);

    /** Release diagnostic resources on all remote nodes.
     *
     * @param[in] testType The multinode test type being run.
     * @return @c DCGM_ST_OK on success, or the first remote error encountered.
     */
    dcgmReturn_t ReleaseRemoteResources(dcgmMultinodeTestType_t testType);

    /** Revoke authorizations and clean up all remote-node connections.
     *
     * @return @c DCGM_ST_OK on success, or the first error encountered during
     *         revocation or cleanup.
     */
    dcgmReturn_t DisconnectRemoteNodes();

    /** Collect GPU and node information from all participating nodes.
     *
     * @param[in] testType The multinode test type being run.
     * @return @c DCGM_ST_OK on success, or an error code on failure.
     */
    dcgmReturn_t GetNodeInfo(dcgmMultinodeTestType_t testType);

    /** Authorize the head node and all remote nodes for the diagnostic run.
     *
     * @param[in] testType The multinode test type being run.
     * @return @c DCGM_ST_OK on success, or the first authorization error.
     */
    dcgmReturn_t AuthorizeRemoteConnections(dcgmMultinodeTestType_t testType);

    /** Revoke authorization on the head node and all remote nodes.
     *
     * @return @c DCGM_ST_OK on success, or the first revocation error.
     */
    dcgmReturn_t RevokeRemoteAuthorizations();

    /** Send run parameters to the head node and all remote nodes.
     *
     * Every node, including the head node, writes @p workload to
     * `/tmp/<workload->fileName>` while handling the message. The head node sends the
     * user name of @p sessionUid, and each node resolves the file owner from that name.
     *
     * @param[in] params      The diagnostic run parameters.
     * @param[in] timeToRunSeconds  Maximum run duration in seconds; 0 means
     *                              use the default.
     * @param[in] workload    Workload file to distribute; std::nullopt sends none.
     * @param[in] sessionUid  Head-node session UID whose user name owns the workload
     *                        file; std::nullopt means the effective UID of this process.
     * @return @c DCGM_ST_OK on success, or the first remote error encountered.
     * @return @c DCGM_ST_BADPARAM when @p workload or the session user name does not fit in
     *         the message.
     * @return @c DCGM_ST_NO_PERMISSION when the session UID has no local user name on the
     *         head node, or the user name has no local account on some node. Nothing is sent
     *         in the former case.
     */
    dcgmReturn_t BroadcastRunParametersToRemoteNodes(dcgmRunMnDiag_t const &params,
                                                     unsigned int timeToRunSeconds                 = 0,
                                                     std::optional<MnDiagWorkload> const &workload = std::nullopt,
                                                     std::optional<uid_t> sessionUid               = std::nullopt);

    /** Query the CUDA version from the core proxy.
     *
     * @return The CUDA version as an integer, or 0 on failure.
     */
    int GetCudaVersion();

    /** Merge additional supported SKUs from the environment variable. */
    void LoadSupportedSkusFromEnv();

    /** Populate a response struct with MPI runner failure details.
     *
     * @param[in]     mpiRunner  The MPI runner that completed.
     * @param[in,out] response   The response struct to populate.
     * @param[in]     mpiPID     PID of the MPI process, if available.
     * @param[in]     logPaths   Paths to diagnostic log files.
     */
    void PopulateMpiFailureResponseStruct(MnDiagMpiRunnerBase *mpiRunner,
                                          dcgmMnDiagResponse_v2 &response,
                                          std::optional<pid_t> mpiPID,
                                          DcgmNs::Utils::LogPaths const &logPaths);

    /** Set the current test binary and prefix information for the active run.
     *
     * @param[in] testInfo Test identity and binary path information.
     */
    void SetCurrentTestInfo(TestInfo testInfo);

    ///@}

private:
    using HeadNodeRunId = std::uint64_t; //!< Monotonic identifier that distinguishes successive admitted runs.

    enum class RunnerPublication
    {
        Published,
        CancellationRequested,
        RunNoLongerActive,
    };

    /** Records which setup phases the run-owning thread must undo. */
    struct AcquisitionPhases
    {
        // The run-owning thread records side effects as they occur so terminal cleanup
        // neither skips partial setup nor tears down state it never acquired.
        bool tunnelsInitialized { false };     //!< Whether SSH tunnel managers were initialized.
        bool connectionsEstablished { false }; //!< Whether connection setup produced state requiring cleanup.
        bool resourcesReserved { false };      //!< Whether remote resources were successfully reserved.
    };

    /** Run-owner-local data used to perform phase-aware terminal cleanup. */
    struct HeadNodeRunContext
    {
        AcquisitionPhases phases;                        //!< Setup phases acquired by this run.
        std::optional<dcgmMultinodeTestType_t> testType; //!< Test type needed to release reserved resources.
    };

    /** Manager-owned cancellation state for the currently admitted run. */
    struct ActiveHeadNodeRun
    {
        ActiveHeadNodeRun(HeadNodeRunId runId, dcgm_connection_id_t initiatingConnectionId)
            : id(runId)
            , connectionId(initiatingConnectionId)
        {}

        HeadNodeRunId id;                           //!< Identity of this admitted run.
        dcgm_connection_id_t connectionId;          //!< Initiating connection that owns disconnect cancellation.
        bool isCancellationRequested { false };     //!< Sticky cancellation state for this run.
        bool isRunnerStopRequestInFlight { false }; //!< Whether the borrowed runner is in use outside the lock.
        MnDiagMpiRunnerBase *runner { nullptr };    /*!< Borrowed from the run-owning thread. The owner waits for an
                                                         in-flight stop request before clearing and destroying it. */
    };

    /** Shared admission and cancellation control protected by a single lifecycle mutex. */
    struct HeadNodeRunControl
    {
        std::mutex mutex; //!< Protects every field below and serializes cancellation with runner publication/removal.
        std::condition_variable completionCv;    //!< Signals that the owning run released admission after cleanup.
        std::condition_variable runnerStopCv;    //!< Signals that the borrowed runner stop request has completed.
        std::optional<ActiveHeadNodeRun> active; //!< State for the admitted run, or empty while idle.
        HeadNodeRunId lastId { 0 };              //!< Last allocated run identifier.
    };

    /**
     * Execute a diagnostic using manager-owned lifecycle control.
     *
     * @param[in] params Host list and diagnostic settings.
     * @param[in] effectiveUid Effective UID of the caller.
     * @param[out] response Diagnostic response populated by the runner.
     * @param[in] runId Admitted run identity.
     * @param[in,out] runContext Setup phases acquired while executing the run.
     * @return `DCGM_ST_OK` on successful execution.
     * @return A validation, setup, or child-process error from the phase that failed.
     */
    dcgmReturn_t RunHeadNode(dcgmRunMnDiag_t const &params,
                             uid_t effectiveUid,
                             dcgmMnDiagResponse_t &response,
                             HeadNodeRunId runId,
                             HeadNodeRunContext &runContext);

    /**
     * Mark cancellation sticky and retain a published runner for stop forwarding.
     *
     * @param[in,out] activeRun Active lifecycle state protected by `HeadNodeRunControl::mutex`.
     * @pre The caller holds `HeadNodeRunControl::mutex`.
     * @return The runner when cancellation is newly requested after publication.
     * @return `nullptr` when cancellation was already requested or no runner is published yet.
     */
    MnDiagMpiRunnerBase *RequestHeadNodeRunCancellation(ActiveHeadNodeRun &activeRun);

    /**
     * Forward the retained runner stop request without holding the lifecycle mutex.
     *
     * @param[in] runId Identity of the active run that retained `runner`.
     * @param[in] runner Borrowed runner retained under the lifecycle mutex.
     * @return `DCGM_ST_OK` when the stop signal was sent.
     * @return A child-process error when the stop signal could not be sent.
     * @note A failed request restores retryability only when the same active run still owns `runner`.
     */
    dcgmReturn_t ForwardRunnerStopRequest(HeadNodeRunId runId, MnDiagMpiRunnerBase *runner);

    /**
     * Publish the borrowed runner and replay a cancellation that arrived before publication.
     *
     * @param[in] runId Admitted run identity.
     * @param[in] runner Borrowed runner owned by the run thread.
     * @return The publication state when publication and any required cancellation forwarding succeed.
     * @return A child-process error when a pending cancellation could not be forwarded.
     */
    std::expected<RunnerPublication, dcgmReturn_t> PublishHeadNodeRunner(HeadNodeRunId runId,
                                                                         MnDiagMpiRunnerBase *runner);

    /**
     * Remove the borrowed runner reference before the run-owning thread destroys it.
     *
     * @param[in] runId Admitted run identity.
     * @param[in] runner Borrowed runner being removed.
     */
    void ClearHeadNodeRunner(HeadNodeRunId runId, MnDiagMpiRunnerBase *runner);

    /**
     * Undo every setup phase acquired by the run while preserving the first cleanup error.
     *
     * @param[in] runContext Setup phases owned by the terminating run.
     * @return `DCGM_ST_OK` when all applicable cleanup phases succeed.
     * @return The first error reported by an applicable cleanup phase.
     */
    dcgmReturn_t CleanupHeadNodeRun(HeadNodeRunContext const &runContext);

    /**
     * Wait for the local resource state machine to return to `MnDiagStatus::READY`.
     *
     * @return `DCGM_ST_OK` when the state machine reaches `READY`.
     * @return `DCGM_ST_TIMEOUT` when it does not reach `READY` within `MnDiagConstants::MAX_WAIT_MS`.
     * @return `DCGM_ST_GENERIC_ERROR` when the condition-variable wait fails.
     */
    dcgmReturn_t WaitForReadyState();

    /** Launch the MPI process, detect it on all nodes, and wait for completion.
     *
     * @param[in] params        Host list and diagnostic settings.
     * @param[in] effectiveUid  Effective UID of the caller.
     * @param[out] response     Diagnostic response populated by the runner.
     * @param[in] runId         Admitted run identity.
     * @param[in] testType      Validated test type.
     * @param[in] mpiRunner     Runner created by the factory.
     * @return `DCGM_ST_OK` on success.
     * @return A child-process or detection error.
     */
    dcgmReturn_t LaunchAndMonitorTest(dcgmRunMnDiag_t const &params,
                                      uid_t effectiveUid,
                                      dcgmMnDiagResponse_t &response,
                                      HeadNodeRunId runId,
                                      dcgmMultinodeTestType_t testType,
                                      std::unique_ptr<MnDiagMpiRunnerBase> &mpiRunner);

    dcgmReturn_t BroadcastEnvVariablesToRemoteNodes();

    // Generate a unique ID for the current node
    size_t GenerateCurrentNodeId() const;

    /** Set the diagnostic status.
     *
     * Used by the state machine callback.
     *
     * @param[in] status The new status of the diagnostic.
     */
    void SetStatus(MnDiagStatus status);

    /**
     * Remove every workload file recorded by HandleBroadcastRunParameters and not yet removed.
     *
     * Paths whose removal fails stay recorded so that a later call retries them.
     */
    void RemoveWorkloadFile();

    static constexpr std::size_t c_maxConcurrentHostRequests = 64; //!< Max hosts per batch in MultinodeRequest fan-out

    // Member variables
    HostInfo m_localHostInfo;                     //!< Local host information including hostname and IP addresses
    std::optional<size_t> m_authorizedConnection; //!< Optional ID of the authorized connection
    DcgmMutex m_authMutex { 0 };                  //!< Mutex to protect authorization state
    DcgmMutex m_resourceMutex { 0 };              //!< Mutex to protect m_status

    // Condition variable for status change notifications
    std::condition_variable m_statusCV;

    std::unique_ptr<MnDiagConnectionManagerBase> m_connectionManager; //!< Connection and tunnel lifecycle manager

    MnDiagStatus m_status;                          //!< Current status of the diagnostic
    std::unique_ptr<DcgmCoreProxyBase> m_coreProxy; //!< Proxy for interacting with DCGM core
    size_t m_currentNodeId;                         //!< Unique identifier for the current node
    TestInfo m_currentTestInfo;                     //!< Information about the current test

    mutable pid_t m_mpiPID { -1 }; //!< PID of the MPI process

    std::unique_ptr<MnDiagStateMachineBase> m_stateMachine; //!< State machine for managing diagnostic lifecycle

    std::unique_ptr<DcgmResourceHandleBase> m_resourceHandle; //!< Resource handle for interacting with the hostengine
    std::unique_ptr<DcgmResourceHandleFactoryBase> m_resourceHandleFactory; //!< Factory for creating resource handles

    DcgmNs::DcgmOpsAnyRef m_dcgmOps; //!< Borrowed DCGM operations used by the manager

    std::unique_ptr<MnDiagMpiRunnerFactoryBase> m_mpiRunnerFactory; //!< Factory for creating MPI runners

    std::unique_ptr<MnDiagDetail::MnDiagWorkloadFileOpsBase> m_workloadFileOps; //!< Workload file write/remove ops
    std::mutex m_workloadFileMutex;                                             //!< Protects m_workloadFilePaths
    std::list<std::filesystem::path> m_workloadFilePaths; //!< Workload files written by broadcasts and not yet removed

    HeadNodeRunControl m_headNodeRun; //!< Head-node run admission, cancellation, and completion state.

    std::unordered_map<std::string, DcgmNs::MnDiag::MnDiagSkuSettings>
        m_supportedSkus; //!< Supported GPU SKUs and their mndiag settings

    nodeInfoMap_t m_nodeInfo; //!< Map of node information for all nodes in the cluster

    std::chrono::seconds m_processDetectionTimeout {
        MnDiagConstants::PROCESS_DETECTION_TIMEOUT
    }; //!< Timeout for detecting MPI processes (configurable for testing)
    std::chrono::milliseconds m_processDetectionRetryInterval {
        MnDiagConstants::PROCESS_DETECTION_RETRY_INTERVAL
    }; //!< Retry interval for process detection (configurable for testing)
};

#endif // DCGM_MNDIAG_MANAGER_H

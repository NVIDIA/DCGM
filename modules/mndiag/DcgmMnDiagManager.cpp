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

#include "DcgmMnDiagManager.h"

#include "MnDiagConnectionManager.h"
#include "MnDiagNetworkUtils.h"
#include "MnDiagProcessUtils.h"
#include "MnDiagRemoteOps.hpp"
#include "MnDiagSkuConfig.h"
#include "MnDiagStateMachine.h"
#include <DcgmBuildInfo.hpp>
#include <DcgmLogging.h>
#include <DcgmStringHelpers.h>
#include <DcgmUtilities.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <thread>

#include <expected>

#include "DcgmCoreProxyAdapter.h"
#include "DcgmResourceHandleAdapter.h"
#include "DcgmResourceHandleFactory.h"
#include "MnDiagMpiRunnerAdapter.h"
#include "MnDiagMpiRunnerFactory.h"
#include "MnDiagStateMachineAdapter.h"

using DcgmNs::MnDiag::BatchedFanOut;
using DcgmNs::MnDiag::FanOutMultinodeRequest;

DcgmMnDiagManager::DcgmMnDiagManager(dcgmCoreCallbacks_t &dcc, DcgmNs::DcgmOpsAnyRef const &dcgmOps)
    : m_status(MnDiagStatus::READY)
    , m_currentNodeId(GenerateCurrentNodeId())
    , m_dcgmOps(dcgmOps)
{
    auto localHostInfo = DcgmNs::MnDiag::GetLocalHostInfo();
    if (!localHostInfo.has_value())
    {
        log_error("Failed to get local host info");
        m_localHostInfo = HostInfo {
            .hostname      = "unknown-host",
            .ipv4Addresses = { "unknown-ip" },
            .shortHostname = "unknown-host",
        };
    }
    else
    {
        m_localHostInfo = localHostInfo.value();
    }

    m_coreProxy             = std::make_unique<DcgmCoreProxyAdapter>(dcc);
    m_resourceHandleFactory = std::make_unique<DcgmResourceHandleFactory>();
    m_mpiRunnerFactory      = std::make_unique<MnDiagMpiRunnerFactory>();
    m_workloadFileOps       = std::make_unique<MnDiagDetail::MnDiagWorkloadFileOps>();
    m_connectionManager     = std::make_unique<MnDiagConnectionManager>(m_dcgmOps, *m_coreProxy, m_localHostInfo);

    // Create and initialize the state machine with our callback methods
    m_stateMachine = std::make_unique<MnDiagStateMachineAdapter>(
        // Is process running callback
        [this](pid_t pid) { return DcgmNs::Common::ProcessUtils::IsProcessRunning(pid); },
        // Stop process callback
        [this](pid_t pid) { return DcgmNs::Common::ProcessUtils::StopProcess(pid); },
        // Acquire resources callback
        [this]() { return this->AcquireResources(); },
        // Release resources callback
        [this]() { return this->ReleaseResources(); },
        // Set status callback
        [this](MnDiagStatus status) { this->SetStatus(status); },
        // Get MPI process info callback
        []() { return DcgmNs::Common::ProcessUtils::GetMpiProcessInfo(); });

    // Start the state machine
    m_stateMachine->Start();

    m_supportedSkus = DcgmNs::MnDiag::LoadMnDiagAllowedSkus();
    LoadSupportedSkusFromEnv();
}

DcgmMnDiagManager::~DcgmMnDiagManager()
{
    // Stop the state machine
    if (m_stateMachine)
    {
        m_stateMachine->Stop();
    }
    RemoveWorkloadFile();
}

dcgmReturn_t DcgmMnDiagManager::DisconnectRemoteNodes()
{
    log_debug("Disconnecting from all remote nodes");

    // First revoke all authorizations
    dcgmReturn_t revokeResult = RevokeRemoteAuthorizations();
    if (revokeResult != DCGM_ST_OK)
    {
        log_error("Failed to revoke remote authorizations: {}", errorString(revokeResult));
        // Continue with cleanup even if revocation fails
    }

    // Then clean up all connections
    dcgmReturn_t cleanupResult = m_connectionManager->CleanupConnections();
    m_nodeInfo.clear();
    if (cleanupResult != DCGM_ST_OK)
    {
        log_error("Failed to cleanup connections: {}", errorString(cleanupResult));
        return cleanupResult;
    }

    // Return revocation error if cleanup succeeded but revocation failed
    if (revokeResult != DCGM_ST_OK)
    {
        return revokeResult;
    }

    log_info("Successfully disconnected from all remote nodes");
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleRunHeadNode(dcgmRunMnDiag_t const &params,
                                                  uid_t effectiveUid,
                                                  dcgmMnDiagResponse_t &response,
                                                  dcgm_connection_id_t connectionId)
{
    HeadNodeRunId runId;
    {
        std::lock_guard lock(m_headNodeRun.mutex);
        if (m_headNodeRun.active)
        {
            log_info("Rejecting concurrent head-node diagnostic run");
            return DCGM_ST_IN_USE;
        }
        runId = ++m_headNodeRun.lastId;
        m_headNodeRun.active.emplace(runId, connectionId);
    }
    // Admission remains owned through terminal cleanup. Only this run clears its ID,
    // which prevents an older owner from releasing admission held by a later run.
    DcgmNs::Defer releaseAdmission([this, runId] {
        {
            std::lock_guard lock(m_headNodeRun.mutex);
            if (m_headNodeRun.active && m_headNodeRun.active->id == runId)
            {
                m_headNodeRun.active.reset();
            }
        }
        m_headNodeRun.completionCv.notify_all();
    });

    HeadNodeRunContext runContext;
    m_connectionManager->InitializeSSHTunnelManagers();
    runContext.phases.tunnelsInitialized = true;
    log_debug("SSH tunnel managers initialized");

    dcgmReturn_t const executionResult = RunHeadNode(params, effectiveUid, response, runId, runContext);
    dcgmReturn_t const cleanupResult   = CleanupHeadNodeRun(runContext);
    return executionResult != DCGM_ST_OK ? executionResult : cleanupResult;
}

std::expected<DcgmMnDiagManager::RunnerPublication, dcgmReturn_t> DcgmMnDiagManager::PublishHeadNodeRunner(
    HeadNodeRunId runId,
    MnDiagMpiRunnerBase *runner)
{
    MnDiagMpiRunnerBase *runnerToStop = nullptr;
    {
        std::lock_guard lock(m_headNodeRun.mutex);
        if (!m_headNodeRun.active || m_headNodeRun.active->id != runId)
        {
            return RunnerPublication::RunNoLongerActive;
        }

        m_headNodeRun.active->runner = runner;
        if (!m_headNodeRun.active->isCancellationRequested)
        {
            return RunnerPublication::Published;
        }

        m_headNodeRun.active->isRunnerStopRequestInFlight = true;
        runnerToStop                                      = runner;
    }

    dcgmReturn_t const result = ForwardRunnerStopRequest(runId, runnerToStop);
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to stop runner after an earlier cancellation request: {}", errorString(result));
        return std::unexpected(result);
    }
    return RunnerPublication::CancellationRequested;
}

void DcgmMnDiagManager::ClearHeadNodeRunner(HeadNodeRunId runId, MnDiagMpiRunnerBase *runner)
{
    std::unique_lock lock(m_headNodeRun.mutex);
    if (m_headNodeRun.active && m_headNodeRun.active->id == runId && m_headNodeRun.active->runner == runner)
    {
        m_headNodeRun.runnerStopCv.wait(
            lock, [this] { return !m_headNodeRun.active || !m_headNodeRun.active->isRunnerStopRequestInFlight; });
        if (m_headNodeRun.active && m_headNodeRun.active->id == runId && m_headNodeRun.active->runner == runner)
        {
            m_headNodeRun.active->runner = nullptr;
        }
    }
}

dcgmReturn_t DcgmMnDiagManager::HandleClientDisconnect(dcgm_connection_id_t connectionId)
{
    HeadNodeRunId runId;
    MnDiagMpiRunnerBase *runnerToStop = nullptr;
    {
        std::lock_guard lock(m_headNodeRun.mutex);
        if (!m_headNodeRun.active || m_headNodeRun.active->connectionId != connectionId)
        {
            return DCGM_ST_OK;
        }

        runId        = m_headNodeRun.active->id;
        runnerToStop = RequestHeadNodeRunCancellation(*m_headNodeRun.active);
    }

    dcgmReturn_t const result = runnerToStop != nullptr ? ForwardRunnerStopRequest(runId, runnerToStop) : DCGM_ST_OK;
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to request cancellation for disconnected client {}: {}", connectionId, errorString(result));
    }
    return result;
}

MnDiagMpiRunnerBase *DcgmMnDiagManager::RequestHeadNodeRunCancellation(ActiveHeadNodeRun &activeRun)
{
    if (activeRun.isCancellationRequested)
    {
        return nullptr;
    }
    activeRun.isCancellationRequested = true;
    if (activeRun.runner == nullptr)
    {
        return nullptr;
    }

    activeRun.isRunnerStopRequestInFlight = true;
    return activeRun.runner;
}

dcgmReturn_t DcgmMnDiagManager::ForwardRunnerStopRequest(HeadNodeRunId runId, MnDiagMpiRunnerBase *runner)
{
    dcgmReturn_t const result = runner->RequestStopMpiProcess();
    {
        std::lock_guard lock(m_headNodeRun.mutex);
        if (m_headNodeRun.active && m_headNodeRun.active->id == runId && m_headNodeRun.active->runner == runner)
        {
            m_headNodeRun.active->isRunnerStopRequestInFlight = false;
            if (result != DCGM_ST_OK)
            {
                m_headNodeRun.active->isCancellationRequested = false;
            }
        }
    }
    m_headNodeRun.runnerStopCv.notify_all();
    return result;
}

std::expected<dcgmMultinodeTestType_t, dcgmReturn_t> GetTestTypeFromName(std::string_view testName)
{
    if (testName == "mnubergemm")
    {
        return dcgmMultinodeTestType_t::mnubergemm;
    }
    if (testName == "nvloom")
    {
        return dcgmMultinodeTestType_t::nvloom;
    }
    if (testName == "mnnvbandwidth")
    {
        return dcgmMultinodeTestType_t::mnnvbandwidth;
    }
    return std::unexpected(DCGM_ST_BADPARAM);
}

dcgmReturn_t DcgmMnDiagManager::RunHeadNode(dcgmRunMnDiag_t const &params,
                                            uid_t effectiveUid,
                                            dcgmMnDiagResponse_t &response,
                                            HeadNodeRunId runId,
                                            HeadNodeRunContext &runContext)
{
    // 1. Validate GPU support
    auto const skuSettings = GetLocalSkuSettings();
    if (!skuSettings.has_value())
    {
        log_error("MnDiag is not supported on the current GPU devices");
        return DCGM_ST_NOT_SUPPORTED;
    }

    // 2. Resolve and validate the test type
    auto testTypeResult = GetTestTypeFromName(params.testName);
    if (!testTypeResult.has_value())
    {
        log_error("Unknown test name '{}': {}", params.testName, errorString(testTypeResult.error()));
        return testTypeResult.error();
    }
    dcgmMultinodeTestType_t const testType = testTypeResult.value();
    m_currentTestInfo.testType             = testType;
    runContext.testType                    = testType;

    // 3. Build the host list
    std::vector<std::string> hostList;
    for (int i = 0; i < DCGM_MNDIAG_MAX_NUM_HOSTS && params.hostList[i][0] != '\0'; i++)
    {
        hostList.emplace_back(params.hostList[i]);
    }
    if (hostList.size() > DCGM_MN_DIAG_RESPONSE_HOSTS_MAX)
    {
        log_error(
            "Host count {} exceeds the maximum reportable hosts {}", hostList.size(), DCGM_MN_DIAG_RESPONSE_HOSTS_MAX);
        return DCGM_ST_BADPARAM;
    }

    log_debug("Starting multi-node diagnostic on {} hosts", hostList.size());

    // 4. Connect to remote nodes
    dcgmReturn_t result = m_connectionManager->ConnectRemoteNodes(hostList, effectiveUid);
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to connect to remote nodes");
        return result;
    }
    runContext.phases.connectionsEstablished = true;

    // 5. Authorize remote connections
    result = AuthorizeRemoteConnections(testType);
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to authorize remote connections");
        return result;
    }

    // 6. Collect node metadata
    result = GetNodeInfo(testType);
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to get node info from remote nodes");
        return result;
    }

    // 7. Reserve resources on all nodes
    result = ReserveRemoteResources(testType);
    if (result != DCGM_ST_OK)
    {
        log_error("Resource reservation failed");
        return result;
    }
    runContext.phases.resourcesReserved = true;

    // 8. Create runner, broadcast parameters, launch and monitor the test
    auto mpiRunner
        = m_mpiRunnerFactory->CreateMpiRunner(*m_coreProxy, testType, effectiveUid, skuSettings->ubergemmBin);
    if (!mpiRunner)
    {
        log_error("Factory could not create a runner for test type {}", static_cast<int>(testType));
        return DCGM_ST_BADPARAM;
    }

    return LaunchAndMonitorTest(params, effectiveUid, response, runId, testType, mpiRunner);
}

dcgmReturn_t DcgmMnDiagManager::LaunchAndMonitorTest(dcgmRunMnDiag_t const &params,
                                                     uid_t effectiveUid,
                                                     dcgmMnDiagResponse_t &response,
                                                     HeadNodeRunId runId,
                                                     dcgmMultinodeTestType_t testType,
                                                     std::unique_ptr<MnDiagMpiRunnerBase> &mpiRunner)
{
    auto const runnerPublication = PublishHeadNodeRunner(runId, mpiRunner.get());
    DcgmNs::Defer clearRunner([this, runId, runner = mpiRunner.get()] { ClearHeadNodeRunner(runId, runner); });
    if (!runnerPublication.has_value())
    {
        return runnerPublication.error();
    }
    switch (*runnerPublication)
    {
        case RunnerPublication::Published:
            break;
        case RunnerPublication::CancellationRequested:
            return DCGM_ST_CHILD_SIGNAL_RECEIVED;
        case RunnerPublication::RunNoLongerActive:
            log_error("Head-node run {} was no longer active when its runner was published", runId);
            return DCGM_ST_GENERIC_ERROR;
    }

    std::string testBinaryPath;
    dcgmReturn_t result = mpiRunner->GetTestBinaryPath(testBinaryPath);
    if (testBinaryPath.empty() || result != DCGM_ST_OK)
    {
        log_error("Failed to get test binary path");
        return DCGM_ST_INIT_ERROR;
    }

    m_currentTestInfo = {
        .testType         = testType,
        .testName         = params.testName,
        .testBinaryPath   = testBinaryPath,
        .testPrefix       = std::string(mpiRunner->GetTestPrefix()),
        .startupAllowance = mpiRunner->GetStartupAllowance(),
    };

    // Get the test run time from the mpi runner
    auto testRunTimeResult = mpiRunner->GetTestRunTime(params);
    if (!testRunTimeResult.has_value())
    {
        log_error("Invalid time_to_run in run params: {}", errorString(testRunTimeResult.error()));
        return testRunTimeResult.error();
    }
    unsigned int const timeToRunSeconds
        = static_cast<unsigned int>(std::chrono::duration_cast<std::chrono::seconds>(*testRunTimeResult).count());

    // The workload must be prepared before the broadcast so that every node holds
    // the file at the path ConstructMpiCommand passes to the test binary.
    auto workload = mpiRunner->PrepareWorkload(params);
    if (!workload.has_value())
    {
        log_error("Failed to prepare the test workload: {}", errorString(workload.error()));
        return workload.error();
    }

    result = BroadcastRunParametersToRemoteNodes(params, timeToRunSeconds, *workload, effectiveUid);
    if (result != DCGM_ST_OK)
    {
        log_error("Failed to broadcast parameters to remote nodes");
        return result;
    }

    if (testType == dcgmMultinodeTestType_t::mnnvbandwidth && IsGpuPairMode(params))
    {
        auto batchResult             = mpiRunner->RunBatch(params, m_nodeInfo, response, *testRunTimeResult);
        dcgmReturn_t executionResult = DCGM_ST_OK;
        if (!batchResult.has_value())
        {
            executionResult    = batchResult.error();
            auto const version = response.version;
            response           = {};
            response.version   = version;
        }
        return executionResult;
    }

    // Redirect MPI output to files
    DcgmNs::Utils::LogPaths logPaths = DcgmNs::Utils::GetLogFilePath(mpiRunner->GetLogFilePrefix());

    auto commandResult = mpiRunner->ConstructMpiCommand(&params);
    if (!commandResult.has_value())
    {
        log_error("Failed to construct MPI command: {}", errorString(commandResult.error()));
        return commandResult.error();
    }
    log_debug("Generated MPI command: {}", mpiRunner->GetLastCommand());

    mpiRunner->SetLogFileNames(std::make_pair(logPaths.stdoutFileName.string(), logPaths.stderrFileName.string()));

    mpiRunner->SetOutputCallback([&mpiRunner](int fd, void *responseStruct, nodeInfoMap_t const &nodeInfo) {
        return mpiRunner->MnDiagOutputCallback(fd, responseStruct, nodeInfo);
    });

    // Launch the MPI process
    result = mpiRunner->LaunchMpiProcess();
    if (result != DCGM_ST_OK)
    {
        auto const mpiPid = mpiRunner->GetMpiProcessPid();
        if (mpiPid.has_value())
        {
            dcgmReturn_t const destroyResult = mpiRunner->StopMpiProcess();
            PopulateMpiFailureResponseStruct(mpiRunner.get(), response, *mpiPid, logPaths);
            if (destroyResult != DCGM_ST_OK)
            {
                log_error("Failed to destroy MPI process {} after interrupted launch: {}",
                          *mpiPid,
                          errorString(destroyResult));
                if (result == DCGM_ST_CHILD_SIGNAL_RECEIVED)
                {
                    return destroyResult;
                }
            }
        }

        if (result == DCGM_ST_CHILD_SIGNAL_RECEIVED)
        {
            log_info("MPI process launch was interrupted by cancellation");
        }
        else
        {
            log_error("Failed to launch MPI process: {}", errorString(result));
        }
        return result;
    }

    auto finalizeMpiRunner = [&mpiRunner](dcgmReturn_t executionResult) {
        dcgmReturn_t const cleanupResult = mpiRunner->StopMpiProcess();
        if (cleanupResult != DCGM_ST_OK)
        {
            log_error("Failed to destroy MPI process during terminal run cleanup: {}", errorString(cleanupResult));
        }
        return executionResult != DCGM_ST_OK ? executionResult : cleanupResult;
    };

    std::optional<pid_t> mpiPID = mpiRunner->GetMpiProcessPid();
    if (!mpiPID.has_value())
    {
        log_error("Failed to get valid MPI process PID");
        return finalizeMpiRunner(DCGM_ST_CHILD_SPAWN_FAILED);
    }

    log_debug("Started MPI diagnostic process with PID: {}", *mpiPID);

    // Detect MPI processes on all nodes in parallel
    std::atomic<bool> anyFailure { false };
    dcgm_mndiag_msg_resource_t headNodeMsg {};
    dcgmReturn_t fanOutResult = DCGM_ST_OK;

    {
        std::jthread headNodeThread([this, &headNodeMsg, &anyFailure]() {
            HandleDetectProcess((dcgm_module_command_header_t *)&headNodeMsg);
            if (headNodeMsg.resource.response != MnDiagStatus::RUNNING)
            {
                anyFailure.store(true, std::memory_order_relaxed);
                log_error("No MPI process running on head node");
            }
        });

        fanOutResult = FanOutMultinodeRequest(
            m_connectionManager->GetConnections(),
            m_dcgmOps,
            c_maxConcurrentHostRequests,
            m_currentTestInfo.testType,
            MnDiagRequestType::DetectProcess,
            [this](std::string const &, dcgmMultinodeRequest_t &request) {
                request.requestData.resource.headNodeId = m_currentNodeId;
                request.requestData.resource.response   = MnDiagStatus::UNKNOWN;
            },
            [](std::string const &hostname, dcgmMultinodeRequest_t &request, dcgmReturn_t rpcResult) -> dcgmReturn_t {
                if (rpcResult != DCGM_ST_OK)
                {
                    log_error("Failed to send detect process message to remote node {}. Return: ({}): {}",
                              hostname,
                              std::to_underlying(rpcResult),
                              errorString(rpcResult));
                    return rpcResult;
                }
                if (request.requestData.resource.response != MnDiagStatus::RUNNING)
                {
                    log_error("No MPI process running on remote node {}", hostname);
                    return DCGM_ST_CHILD_SPAWN_FAILED;
                }
                return DCGM_ST_OK;
            },
            DCGM_ST_CHILD_SPAWN_FAILED,
            &anyFailure);
    }

    if (anyFailure.load(std::memory_order_relaxed))
    {
        PopulateMpiFailureResponseStruct(mpiRunner.get(), response, *mpiPID, logPaths);
        if (headNodeMsg.resource.response != MnDiagStatus::RUNNING)
        {
            return finalizeMpiRunner(DCGM_ST_CHILD_SPAWN_FAILED);
        }
        return finalizeMpiRunner(fanOutResult);
    }

    // Wait for the MPI process to complete
    log_debug("Waiting for MPI process with PID {} to complete...", *mpiPID);
    dcgmReturn_t waitResult = mpiRunner->Wait();

    PopulateMpiFailureResponseStruct(mpiRunner.get(), response, *mpiPID, logPaths);

    if (waitResult != DCGM_ST_OK)
    {
        log_error("Failed to wait for MPI process with PID {}: {}", *mpiPID, errorString(waitResult));
        return finalizeMpiRunner(waitResult);
    }

    return finalizeMpiRunner(DCGM_ST_OK);
}

dcgmReturn_t DcgmMnDiagManager::WaitForReadyState()
{
    dcgmMutexReturn_t waitResult;
    {
        DcgmLockGuard lock(&m_resourceMutex);
        waitResult = m_resourceMutex.CondWait(
            m_statusCV, MnDiagConstants::MAX_WAIT_MS.count(), [this]() { return m_status == MnDiagStatus::READY; });
    }
    if (waitResult == DCGM_MUTEX_ST_OK)
    {
        return DCGM_ST_OK;
    }
    if (waitResult == DCGM_MUTEX_ST_TIMEOUT)
    {
        log_error("State machine did not stabilize to READY within {}ms", MnDiagConstants::MAX_WAIT_MS.count());
        return DCGM_ST_TIMEOUT;
    }

    log_error("Error waiting for state machine to stabilize: {}", waitResult);
    return DCGM_ST_GENERIC_ERROR;
}

dcgmReturn_t DcgmMnDiagManager::CleanupHeadNodeRun(HeadNodeRunContext const &runContext)
{
    dcgmReturn_t finalResult = DCGM_ST_OK;
    // Cleanup is best-effort: preserve the first error while completing every phase
    // acquired by this run so admission can always be released.
    auto recordError = [&finalResult](dcgmReturn_t result) {
        if (result != DCGM_ST_OK && finalResult == DCGM_ST_OK)
        {
            finalResult = result;
        }
    };

    bool runnerStillActive;
    {
        std::lock_guard lock(m_headNodeRun.mutex);
        runnerStillActive = m_headNodeRun.active && m_headNodeRun.active->runner != nullptr;
    }
    if (runnerStillActive)
    {
        log_error("Head-node runner is still active at terminal cleanup");
        recordError(DCGM_ST_GENERIC_ERROR);
    }

    if (runContext.phases.resourcesReserved && runContext.testType.has_value())
    {
        recordError(ReleaseRemoteResources(*runContext.testType));
        recordError(WaitForReadyState());
    }

    if (runContext.phases.connectionsEstablished)
    {
        // Authorization follows connection setup and may partially succeed, so always attempt revocation.
        recordError(DisconnectRemoteNodes());
    }

    if (runContext.phases.tunnelsInitialized)
    {
        m_connectionManager->ResetSSHTunnelManagers();
        DcgmNs::Common::ProcessUtils::ReapOrphanedSshProcesses();
    }

    return finalResult;
}

/****************************************************************************/
dcgmReturn_t DcgmMnDiagManager::StopHeadNode()
{
    dcgmReturn_t requestResult        = DCGM_ST_OK;
    bool completed                    = true;
    MnDiagMpiRunnerBase *runnerToStop = nullptr;
    {
        std::unique_lock lock(m_headNodeRun.mutex);
        if (!m_headNodeRun.active)
        {
            return DCGM_ST_OK;
        }

        HeadNodeRunId const runId = m_headNodeRun.active->id;
        runnerToStop              = RequestHeadNodeRunCancellation(*m_headNodeRun.active);
        lock.unlock();
        if (runnerToStop != nullptr)
        {
            requestResult = ForwardRunnerStopRequest(runId, runnerToStop);
        }
        lock.lock();
        // coverity[atomicity] `runId` is a scalar copy, not an alias to protected lifecycle state.
        completed = m_headNodeRun.completionCv.wait_for(lock, MnDiagConstants::MAX_WAIT_MS, [this, runId] {
            return !m_headNodeRun.active || m_headNodeRun.active->id != runId;
        });
    }

    if (requestResult != DCGM_ST_OK)
    {
        log_error("Failed to request explicit head-node run cancellation: {}", errorString(requestResult));
    }
    if (!completed)
    {
        log_error("Head-node run cleanup did not complete within {}ms", MnDiagConstants::MAX_WAIT_MS.count());
        return DCGM_ST_TIMEOUT;
    }
    return requestResult;
}

dcgmReturn_t DcgmMnDiagManager::ReserveRemoteResources(dcgmMultinodeTestType_t testType)
{
    // Handle the head node first
    dcgm_mndiag_msg_resource_t dummyMsgOnHeadNode {};
    HandleReserveResources((dcgm_module_command_header_t *)&dummyMsgOnHeadNode);
    if (dummyMsgOnHeadNode.resource.response != MnDiagStatus::RESERVED)
    {
        log_error("Failed to reserve resources on head node");
        return DCGM_ST_IN_USE;
    }

    dcgmReturn_t const fanOutResult = FanOutMultinodeRequest(
        m_connectionManager->GetConnections(),
        m_dcgmOps,
        c_maxConcurrentHostRequests,
        testType,
        MnDiagRequestType::ReserveResources,
        [this](std::string const &, dcgmMultinodeRequest_t &request) {
            request.requestData.resource.headNodeId = m_currentNodeId;
            request.requestData.resource.response   = MnDiagStatus::UNKNOWN;
        },
        [](std::string const &hostname, dcgmMultinodeRequest_t &request, dcgmReturn_t rpcResult) -> dcgmReturn_t {
            if (rpcResult != DCGM_ST_OK)
            {
                log_error("Failed to send reserve resources message to remote node {}. Return: ({}): {}",
                          hostname,
                          std::to_underlying(rpcResult),
                          errorString(rpcResult));
                return rpcResult;
            }
            if (request.requestData.resource.response != MnDiagStatus::RESERVED)
            {
                log_error("Failed to set remote node {} status to RESERVED", hostname);
                return DCGM_ST_IN_USE;
            }
            return DCGM_ST_OK;
        },
        DCGM_ST_IN_USE);

    if (fanOutResult != DCGM_ST_OK)
    {
        ReleaseRemoteResources(testType);
        return fanOutResult;
    }

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::ReleaseRemoteResources(dcgmMultinodeTestType_t testType)
{
    dcgmReturn_t finalResult = FanOutMultinodeRequest(
        m_connectionManager->GetConnections(),
        m_dcgmOps,
        c_maxConcurrentHostRequests,
        testType,
        MnDiagRequestType::ReleaseResources,
        [this](std::string const &, dcgmMultinodeRequest_t &request) {
            request.requestData.resource.headNodeId = m_currentNodeId;
            request.requestData.resource.response   = MnDiagStatus::UNKNOWN;
        },
        [](std::string const &hostname, dcgmMultinodeRequest_t &request, dcgmReturn_t rpcResult) -> dcgmReturn_t {
            if (rpcResult != DCGM_ST_OK)
            {
                log_error("Failed to send release resources message to remote node {}. Return: ({}): {}",
                          hostname,
                          std::to_underlying(rpcResult),
                          errorString(rpcResult));
                return rpcResult;
            }
            if (request.requestData.resource.response != MnDiagStatus::READY)
            {
                log_error("Failed to release resources on remote node {}", hostname);
                return DCGM_ST_GENERIC_ERROR;
            }
            return DCGM_ST_OK;
        });

    // Always handle the head node, even when a remote release failed.
    dcgm_mndiag_msg_resource_t dummyMsgOnHeadNode {};
    HandleReleaseResources(reinterpret_cast<dcgm_module_command_header_t *>(&dummyMsgOnHeadNode));
    if (dummyMsgOnHeadNode.resource.response != MnDiagStatus::READY)
    {
        log_error("Failed to release resources on head node");
        if (finalResult == DCGM_ST_OK)
        {
            finalResult = DCGM_ST_GENERIC_ERROR;
        }
    }

    return finalResult;
}

dcgmReturn_t DcgmMnDiagManager::GetNodeInfo(dcgmMultinodeTestType_t testType)
{
    // Handle the head node first
    dcgm_mndiag_msg_node_info_t dummyMsgOnHeadNode {};
    dummyMsgOnHeadNode.header.version = dcgm_mndiag_msg_node_info_version;
    if (auto ret = HandleGetNodeInfo((dcgm_module_command_header_t *)&dummyMsgOnHeadNode); ret != DCGM_ST_OK)
    {
        log_error("Failed to get node info on head node: {}", errorString(ret));
        return ret;
    }
    if (dummyMsgOnHeadNode.nodeInfo.numGpus > std::size(dummyMsgOnHeadNode.nodeInfo.gpus))
    {
        return DCGM_ST_BADPARAM;
    }

    nodeInfo_t localNodeInfo;
    localNodeInfo.dcgmVersion      = dummyMsgOnHeadNode.nodeInfo.dcgmVersion;
    localNodeInfo.driverVersion    = dummyMsgOnHeadNode.nodeInfo.driverVersion;
    localNodeInfo.reportedHostname = dummyMsgOnHeadNode.nodeInfo.hostname;
    for (auto const &gpu : std::span(dummyMsgOnHeadNode.nodeInfo.gpus, dummyMsgOnHeadNode.nodeInfo.numGpus))
    {
        localNodeInfo.gpus.emplace_back(nodeInfo_t::GpuInfo { .gpuId = gpu.gpuId, .uuid = gpu.uuid });
    }
    // Handle loopback entries synchronously before launching remote threads
    for (auto const &[hostname, connInfo] : m_connectionManager->GetConnections())
    {
        if (connInfo.isLoopback)
        {
            log_debug("Adding version info for host {}: dcgmVersion - {}, driverVersion - {}",
                      hostname,
                      localNodeInfo.dcgmVersion,
                      localNodeInfo.driverVersion);
            // Open MPI records its head node under gethostname(), even when the user selected it by IP address.
            // Preserve that canonical node identifier for rankfiles while retaining the requested host as the map key.
            localNodeInfo.mpiNodeName = m_localHostInfo.hostname;
            m_nodeInfo[hostname]      = localNodeInfo;
        }
    }

    // Protects m_nodeInfo writes across worker threads. The result callback
    // runs without the helper's internal mutex, so callers that touch shared
    // state must supply their own synchronization.
    DcgmMutex nodeInfoMutex(0);

    return FanOutMultinodeRequest(
        m_connectionManager->GetConnections(),
        m_dcgmOps,
        c_maxConcurrentHostRequests,
        testType,
        MnDiagRequestType::GetNodeInfo,
        [](std::string const &, dcgmMultinodeRequest_t &) {},
        [this, &nodeInfoMutex](
            std::string const &hostname, dcgmMultinodeRequest_t &request, dcgmReturn_t rpcResult) -> dcgmReturn_t {
            if (rpcResult != DCGM_ST_OK)
            {
                log_error("Failed to send get node info message to remote node {}. Return: ({}): {}",
                          hostname,
                          std::to_underlying(rpcResult),
                          errorString(rpcResult));
                return rpcResult;
            }
            if (request.requestData.nodeInfo.numGpus > std::size(request.requestData.nodeInfo.gpus))
            {
                return DCGM_ST_BADPARAM;
            }
            log_debug("Adding version info for host {}: dcgmVersion - {}, driverVersion - {}",
                      hostname,
                      request.requestData.nodeInfo.dcgmVersion,
                      request.requestData.nodeInfo.driverVersion);
            {
                DcgmLockGuard lg(&nodeInfoMutex);
                auto &nodeInfo            = m_nodeInfo[hostname];
                nodeInfo.dcgmVersion      = request.requestData.nodeInfo.dcgmVersion;
                nodeInfo.driverVersion    = request.requestData.nodeInfo.driverVersion;
                nodeInfo.mpiNodeName      = hostname;
                nodeInfo.reportedHostname = request.requestData.nodeInfo.hostname;
                nodeInfo.gpus.clear();
                for (auto const &gpu :
                     std::span(request.requestData.nodeInfo.gpus, request.requestData.nodeInfo.numGpus))
                {
                    nodeInfo.gpus.emplace_back(nodeInfo_t::GpuInfo { .gpuId = gpu.gpuId, .uuid = gpu.uuid });
                }
            }
            return DCGM_ST_OK;
        });
}

dcgmReturn_t DcgmMnDiagManager::HandleGetNodeInfo(dcgm_module_command_header_t *moduleCommand)
{
    // Cast to our new struct type
    dcgm_mndiag_msg_node_info_t *nodeInfoMsg = std::bit_cast<dcgm_mndiag_msg_node_info_t *>(moduleCommand);

    if (nodeInfoMsg->header.version != dcgm_mndiag_msg_node_info_version3)
    {
        log_error("Unsupported node info message version: {}", nodeInfoMsg->header.version);
        return DCGM_ST_VER_MISMATCH;
    }

    SafeCopyTo(nodeInfoMsg->nodeInfo.hostname, m_localHostInfo.hostname.c_str());

    auto dcgmVersion = std::string(DcgmNs::DcgmBuildInfo().GetVersion());
    SafeCopyTo(nodeInfoMsg->nodeInfo.dcgmVersion, dcgmVersion.c_str());
    std::string driverVersion;
    if (auto ret = m_coreProxy->GetDriverVersion(driverVersion); ret != DCGM_ST_OK)
    {
        log_error("Failed to get driver version: {}", errorString(ret));
        return ret;
    }
    SafeCopyTo(nodeInfoMsg->nodeInfo.driverVersion, driverVersion.c_str());

    // The head node expands gpuPairs=all from this UUID inventory.
    std::vector<unsigned int> gpuIds;
    std::vector<dcgmcm_gpu_info_cached_t> gpuInfos;
    nodeInfoMsg->nodeInfo.numGpus = 0;
    if (auto ret = m_coreProxy->GetGpuIds(1, gpuIds); ret != DCGM_ST_OK)
    {
        log_warning("Unable to collect active GPU IDs for multinode inventory: {}", errorString(ret));
        return ret;
    }
    if (auto ret = m_coreProxy->GetAllGpuInfo(gpuInfos); ret != DCGM_ST_OK)
    {
        log_warning("Unable to collect GPU metadata for multinode inventory: {}", errorString(ret));
        return ret;
    }
    if (gpuIds.size() > std::size(nodeInfoMsg->nodeInfo.gpus))
    {
        log_warning("Active GPU count {} exceeds multinode inventory capacity", gpuIds.size());
        return DCGM_ST_INSUFFICIENT_SIZE;
    }
    for (auto const gpuId : gpuIds)
    {
        auto const gpu = std::ranges::find(gpuInfos, gpuId, &dcgmcm_gpu_info_cached_t::gpuId);
        if (gpu == gpuInfos.end())
        {
            log_warning("Unable to find metadata for active GPU {}", gpuId);
            nodeInfoMsg->nodeInfo.numGpus = 0;
            return DCGM_ST_NO_DATA;
        }
        auto &output = nodeInfoMsg->nodeInfo.gpus[nodeInfoMsg->nodeInfo.numGpus++];
        output.gpuId = gpuId;
        SafeCopyTo(output.uuid, gpu->uuid);
    }
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleReserveResources(dcgm_module_command_header_t *moduleCommand)
{
    // Cast to our new struct type
    dcgm_mndiag_msg_resource_t *resourceMsg = std::bit_cast<dcgm_mndiag_msg_resource_t *>(moduleCommand);

    // Notify the state machine to reserve resources
    if (!m_stateMachine->NotifyToReserve())
    {
        log_error("State machine fail to reserve resources");
        return DCGM_ST_IN_USE;
    }

    // m_status is set in the state machine using the callback function
    resourceMsg->resource.response = GetStatus();

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleReleaseResources(dcgm_module_command_header_t *moduleCommand)
{
    // Cast to our new struct type
    dcgm_mndiag_msg_resource_t *resourceMsg = std::bit_cast<dcgm_mndiag_msg_resource_t *>(moduleCommand);

    log_debug("Handling release resources request");

    // Notify the state machine that the diagnostic is finished
    m_stateMachine->NotifyDiagnosticFinished();
    RemoveWorkloadFile();

    // Set the response to the status
    resourceMsg->resource.response = MnDiagStatus::READY;

    log_debug("Resources released successfully");
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleDetectProcess(dcgm_module_command_header_t *moduleCommand)
{
    // Cast to our new struct type
    dcgm_mndiag_msg_resource_t *resourceMsg = std::bit_cast<dcgm_mndiag_msg_resource_t *>(moduleCommand);

    // Retry logic: MPI processes may take time to start and attach to GPUs
    // We retry detection at intervals until timeout
    auto const timeout       = m_processDetectionTimeout;
    auto const retryInterval = m_processDetectionRetryInterval;
    auto const startTime     = std::chrono::steady_clock::now();

    bool detected = false;
    int attempt   = 0;

    while (std::chrono::steady_clock::now() - startTime < timeout)
    {
        attempt++;
        // Try to get the detected MPI process PID from the state machine
        // This uses nvidia-smi to detect processes running on GPUs
        if (auto ret = m_stateMachine->TryGetDetectedMpiPid(); ret == DCGM_ST_OK)
        {
            log_debug("MPI process detected on attempt {}", attempt);
            detected = true;
            break;
        }

        // Wait before next retry
        std::this_thread::sleep_for(retryInterval);
    }

    if (!detected)
    {
        log_error("No MPI process related to this run detected after {} attempts ({} seconds)",
                  attempt,
                  std::chrono::duration_cast<std::chrono::seconds>(timeout).count());
        // Let the state machine handle the resource release
        m_stateMachine->NotifyDiagnosticFinished();
    }

    // m_status is set in the state machine using the callback function
    resourceMsg->resource.response = GetStatus();

    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleBroadcastRunParameters(dcgm_module_command_header_t *moduleCommand)
{
    // Cast to our parameter broadcast struct type
    dcgm_mndiag_msg_run_params_t *paramMsg = std::bit_cast<dcgm_mndiag_msg_run_params_t *>(moduleCommand);

    // Version incompatibility is not supported between the head node and the remote nodes
    if (paramMsg->header.version != dcgm_mndiag_msg_run_params_version3)
    {
        log_error("Unsupported version of broadcast run parameters message: {}", paramMsg->header.version);
        return DCGM_ST_VER_MISMATCH;
    }

    RemoveWorkloadFile();

    log_debug("Handling broadcast parameters request from head node {}, current node ID - {}",
              paramMsg->runParams.headNodeId,
              static_cast<unsigned int>(m_currentNodeId));

    // Resolve the run time to use for the process execution timeout.
    // timeToRunSeconds > 0: pre-validated by the head node (normal production path).
    // timeToRunSeconds == 0: fall back to testParms parsing (unit tests / legacy callers).
    std::optional<unsigned int> timeToRun;
    if (paramMsg->runParams.timeToRunSeconds > 0)
    {
        timeToRun = paramMsg->runParams.timeToRunSeconds;
        log_debug("Using pre-validated time_to_run from message: {} seconds", *timeToRun);
    }
    else
    {
        std::string const timeToRunKey = std::string(paramMsg->runParams.testPrefix) + "time_to_run";
        auto result                    = ParseTimeToRunSeconds(paramMsg->runParams.runMnDiag, timeToRunKey);
        if (!result.has_value())
        {
            log_error("Failed to parse time_to_run from testParms: {}", errorString(result.error()));
            return result.error();
        }
        if (*result > 0)
        {
            timeToRun = static_cast<unsigned int>(*result);
            log_debug("Extracted time_to_run from testParms: {} seconds", *timeToRun);
        }
    }

    // Always set the process execution timeout, defaulting to 3600 seconds if not specified.
    // This ensures the timeout is reset between runs.
    auto const timeout
        = timeToRun.has_value() ? std::chrono::seconds(*timeToRun) : MnDiagConstants::DEFAULT_TIME_TO_RUN_SECONDS;
    if (!timeToRun.has_value())
    {
        log_debug("No time_to_run parameter specified, using default: {} seconds", timeout.count());
    }

    auto startupAllowance = std::chrono::seconds(paramMsg->runParams.startupAllowanceSeconds);
    if (startupAllowance.count() == 0)
    {
        startupAllowance = MnDiagStateMachine::TimeoutValues::DEFAULT_STARTUP_ALLOWANCE_SEC;
        log_debug("No startup allowance in message, using default: {} seconds", startupAllowance.count());
    }
    else
    {
        log_debug("Using startup allowance from message: {} seconds", startupAllowance.count());
    }
    // Pair children are runner-owned, so keep the state machine in RESERVED for the complete batch budget.
    m_stateMachine->SetProcessExecutionTimeout(timeout, startupAllowance, IsGpuPairMode(paramMsg->runParams.runMnDiag));

    // Set the expected test binary path in the state machine
    if (paramMsg->runParams.testBinaryPath[0] == '\0')
    {
        log_warning("Received empty test binary path on node {}, not setting path.",
                    static_cast<unsigned int>(m_currentNodeId));
        m_stateMachine->SetExpectedBinaryPath("");
    }
    else
    {
        log_debug("Setting expected test binary path to: {} on node: {}",
                  paramMsg->runParams.testBinaryPath,
                  static_cast<unsigned int>(m_currentNodeId));
        m_stateMachine->SetExpectedBinaryPath(paramMsg->runParams.testBinaryPath);
    }

    auto const &runParams = paramMsg->runParams;
    if (runParams.workloadFileName[0] != '\0')
    {
        auto const fileNameLength = strnlen(runParams.workloadFileName, sizeof(runParams.workloadFileName));
        auto const userNameLength = strnlen(runParams.sessionUserName, sizeof(runParams.sessionUserName));
        if (fileNameLength == sizeof(runParams.workloadFileName) || userNameLength == sizeof(runParams.sessionUserName)
            || runParams.workloadSize > sizeof(runParams.workloadContent))
        {
            log_error("Rejecting malformed workload in broadcast run parameters (size {})", runParams.workloadSize);
            return DCGM_ST_BADPARAM;
        }

        auto written
            = MnDiagDetail::WriteMnDiagWorkloadFile(std::string_view(runParams.sessionUserName, userNameLength),
                                                    std::string_view(runParams.workloadFileName, fileNameLength),
                                                    std::string_view(runParams.workloadContent, runParams.workloadSize),
                                                    *m_workloadFileOps);
        if (!written.has_value())
        {
            return written.error();
        }
        log_debug(
            "Recorded workload file {} on node {}", written->string(), static_cast<unsigned int>(m_currentNodeId));
        std::list<std::filesystem::path> recorded;
        recorded.push_back(std::move(*written));
        std::lock_guard lock(m_workloadFileMutex);
        m_workloadFilePaths.splice(m_workloadFilePaths.end(), recorded);
    }

    log_debug("Successfully processed broadcast parameters");
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleAuthorizeConnection(size_t connectionId)
{
    dcgmReturn_t result = DCGM_ST_OK;

    {
        DcgmLockGuard lg(&m_authMutex);

        if (m_authorizedConnection.has_value() && *m_authorizedConnection != connectionId)
        {
            result = DCGM_ST_MNDIAG_CONNECTION_UNAUTHORIZED;
        }
        else
        {
            m_authorizedConnection = connectionId;
        }
    }

    if (result != DCGM_ST_OK)
    {
        log_warning("Rejecting authorization request from connection {} - already authorized to {}",
                    connectionId,
                    m_authorizedConnection.value());
    }
    else
    {
        log_info("Authorized connection: {}", connectionId);
    }

    return result;
}

dcgmReturn_t DcgmMnDiagManager::HandleRevokeAuthorization(size_t connectionId)
{
    std::optional<size_t> authorizedConnection;

    {
        DcgmLockGuard lg(&m_authMutex);
        authorizedConnection = m_authorizedConnection;
        if (authorizedConnection.has_value() && authorizedConnection.value() == connectionId)
        {
            m_authorizedConnection.reset();
        }
    }

    // Handle error cases outside the critical section
    if (!authorizedConnection.has_value())
    {
        log_warning("Rejecting revocation request from connection {}: no connection is currently authorized",
                    connectionId);
        return DCGM_ST_MNDIAG_CONNECTION_NOT_AVAILABLE;
    }

    if (authorizedConnection.value() != connectionId)
    {
        log_warning("Rejecting revocation request from connection {}: authorized connection is {}",
                    connectionId,
                    authorizedConnection.value());
        return DCGM_ST_MNDIAG_CONNECTION_UNAUTHORIZED;
    }

    // Success case - we know the connection was revoked in the critical section
    log_info("Revoked authorization for connection: {}", connectionId);
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmMnDiagManager::HandleIsConnectionAuthorized(size_t connectionId)
{
    DcgmLockGuard lg(&m_authMutex);

    if (!m_authorizedConnection.has_value())
    {
        return DCGM_ST_MNDIAG_CONNECTION_NOT_AVAILABLE;
    }

    if (m_authorizedConnection.value() != connectionId)
    {
        return DCGM_ST_MNDIAG_CONNECTION_UNAUTHORIZED;
    }

    return DCGM_ST_OK;
}

// Generate a unique ID for this head node based on hostname
size_t DcgmMnDiagManager::GenerateCurrentNodeId() const
{
    char hostname[256];
    // Initialize the buffer to ensure it's not used uninitialized in case of error
    memset(hostname, 0, sizeof(hostname));

    if (gethostname(hostname, sizeof(hostname)) != 0)
    {
        // Handle error case
        log_error("Failed to get hostname: {}", strerror(errno));

        // Use a fallback value based on current time and process ID
        std::string fallback = fmt::format("fallback_host_{}_{}", time(nullptr), getpid());
        log_info("Using fallback hostname: {}", fallback);

        // Copy fallback to hostname buffer
        SafeCopyTo(hostname, fallback.c_str());
    }
    else if (hostname[sizeof(hostname) - 1] != '\0')
    {
        // In case hostname was truncated and not null-terminated
        hostname[sizeof(hostname) - 1] = '\0';
        log_warning("Hostname may have been truncated: {}", hostname);
    }

    // Create a hash of the hostname
    std::hash<std::string> hasher;
    size_t hash = static_cast<size_t>(hasher(hostname));

    log_info("Generated head node ID: {} from hostname: {}", hash, hostname);
    return hash;
}

dcgmReturn_t DcgmMnDiagManager::AcquireResources()
{
    // This is the callback used by the StateMachine
    if (GetStatus() == MnDiagStatus::READY)
    {
        auto resourceHandle
            = m_resourceHandleFactory->CreateDcgmResourceHandle(m_coreProxy->GetUnderlyingDcgmCoreProxy());
        dcgmReturn_t resRet = resourceHandle->GetInitResult();
        if (resRet != DCGM_ST_OK)
        {
            log_error("Cannot reserve resources - {} already in use", errorString(resRet));
            return resRet;
        }
        m_resourceHandle = std::move(resourceHandle);
        SetStatus(MnDiagStatus::RESERVED);
        return DCGM_ST_OK;
    }

    log_error("Cannot reserve resources - not in READY state");
    return DCGM_ST_IN_USE;
}

dcgmReturn_t DcgmMnDiagManager::ReleaseResources()
{
    // This is the callback used by the StateMachine
    m_resourceHandle.reset();
    RemoveWorkloadFile();
    SetStatus(MnDiagStatus::READY);
    return DCGM_ST_OK;
}

void DcgmMnDiagManager::RemoveWorkloadFile()
{
    std::list<std::filesystem::path> pending;
    {
        std::lock_guard lock(m_workloadFileMutex);
        pending.swap(m_workloadFilePaths);
    }
    pending.remove_if([this](std::filesystem::path const &path) {
        if (MnDiagDetail::RemoveMnDiagWorkloadFile(path, *m_workloadFileOps))
        {
            log_debug("Removed workload file {}", path.string());
            return true;
        }
        log_error(
            "Failed to remove workload file {}, keeping it for a later retry: {}", path.string(), strerror(errno));
        return false;
    });
    if (pending.empty())
    {
        return;
    }
    std::lock_guard lock(m_workloadFileMutex);
    m_workloadFilePaths.splice(m_workloadFilePaths.begin(), pending);
}

void DcgmMnDiagManager::SetStatus(MnDiagStatus status)
{
    // This is the callback used by the StateMachine
    DcgmLockGuard lg(&m_resourceMutex);
    m_status = status;

    // Notify any threads waiting for status changes
    m_statusCV.notify_all();
}

void DcgmMnDiagManager::SetCurrentTestInfo(TestInfo testInfo)
{
    m_currentTestInfo = std::move(testInfo);
}

MnDiagStatus DcgmMnDiagManager::GetStatus()
{
    DcgmLockGuard lg(&m_resourceMutex);
    return m_status;
}

void DcgmMnDiagManager::SetConnectionManager(std::unique_ptr<MnDiagConnectionManagerBase> connectionManager)
{
    m_connectionManager = std::move(connectionManager);
}

void DcgmMnDiagManager::SetStateMachine(std::unique_ptr<MnDiagStateMachineBase> stateMachine)
{
    m_stateMachine = std::move(stateMachine);
}

void DcgmMnDiagManager::SetCoreProxy(std::unique_ptr<DcgmCoreProxyBase> coreProxy)
{
    m_coreProxy = std::move(coreProxy);
}

void DcgmMnDiagManager::SetResourceHandleFactory(std::unique_ptr<DcgmResourceHandleFactoryBase> factory)
{
    m_resourceHandleFactory = std::move(factory);
}

void DcgmMnDiagManager::SetMpiRunnerFactory(std::unique_ptr<MnDiagMpiRunnerFactoryBase> factory)
{
    m_mpiRunnerFactory = std::move(factory);
}

void DcgmMnDiagManager::SetWorkloadFileOps(std::unique_ptr<MnDiagDetail::MnDiagWorkloadFileOpsBase> ops)
{
    m_workloadFileOps = std::move(ops);
}

void DcgmMnDiagManager::SetProcessDetectionParams(std::chrono::seconds timeout, std::chrono::milliseconds retryInterval)
{
    m_processDetectionTimeout       = timeout;
    m_processDetectionRetryInterval = retryInterval;
}

nodeInfoMap_t const &DcgmMnDiagManager::GetNodeInfoMap() const
{
    return m_nodeInfo;
}

MnDiagMpiRunnerFactoryBase *DcgmMnDiagManager::GetMpiRunnerFactory()
{
    return m_mpiRunnerFactory.get();
}

DcgmCoreProxyBase *DcgmMnDiagManager::GetCoreProxy()
{
    return m_coreProxy.get();
}

MnDiagConnectionManagerBase *DcgmMnDiagManager::GetConnectionManager()
{
    return m_connectionManager.get();
}

bool DcgmMnDiagManager::HasResourceHandle() const
{
    return m_resourceHandle != nullptr;
}

std::function<void(MnDiagStatus)> DcgmMnDiagManager::MakeStatusCallback()
{
    return [this](MnDiagStatus status) {
        SetStatus(status);
    };
}

std::optional<DcgmNs::MnDiag::MnDiagSkuSettings> DcgmMnDiagManager::GetLocalSkuSettings()
{
    std::vector<unsigned int> gpuIds;
    std::vector<dcgmcm_gpu_info_cached_t> gpuInfo;

    // Get the GPU IDs and info
    dcgmReturn_t ret = m_coreProxy->GetGpuIds(1, gpuIds); //Active gpus only
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to get GPU IDs");
        return std::nullopt;
    }

    ret = m_coreProxy->GetAllGpuInfo(gpuInfo);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to get GPU info");
        return std::nullopt;
    }

    if (gpuIds.empty() || gpuInfo.empty())
    {
        log_error("No GPUs found or no GPU info found");
        return std::nullopt;
    }

    bool areAllSameSku = m_coreProxy->AreAllGpuIdsSameSku(gpuIds);
    if (!areAllSameSku)
    {
        log_error("All GPUs must be the same SKU");
        return std::nullopt;
    }

    // Check if first GPU is supported by looking into the SKU list, all other gpus are of same SKU
    unsigned int gpuId = gpuIds[0];
    auto it            = std::find_if(
        gpuInfo.begin(), gpuInfo.end(), [gpuId](const dcgmcm_gpu_info_cached_t &info) { return info.gpuId == gpuId; });

    if (it == gpuInfo.end())
    {
        log_error("No GPU info found for GPU ID {}", gpuId);
        return std::nullopt;
    }

    std::stringstream ss;
    unsigned int pciDeviceId = it->pciInfo.pciDeviceId >> 16;
    ss << std::hex << std::setw(4) << std::setfill('0') << pciDeviceId;
    std::string deviceId = ss.str();
    std::ranges::transform(deviceId, deviceId.begin(), ::tolower);

    ss.str("");
    ss.clear();
    unsigned int pciSubSystemId = it->pciInfo.pciSubSystemId >> 16;
    ss << std::hex << std::setw(4) << std::setfill('0') << pciSubSystemId;
    std::string ssid = ss.str();
    std::ranges::transform(ssid, ssid.begin(), ::tolower);

    if (auto const skuIt = m_supportedSkus.find(deviceId + ssid); skuIt != m_supportedSkus.end())
    {
        log_debug("Device {} ({}{}) is supported", gpuId, deviceId, ssid);
        return skuIt->second;
    }
    if (auto const skuIt = m_supportedSkus.find(deviceId); skuIt != m_supportedSkus.end())
    {
        log_debug("Device {} ({}) is supported", gpuId, deviceId);
        return skuIt->second;
    }

    log_error("Device {} ({}{}) is not supported", gpuId, deviceId, ssid);
    return std::nullopt;
}

void DcgmMnDiagManager::LoadSupportedSkusFromEnv()
{
    const char *envSkus = std::getenv(MnDiagConstants::ENV_SUPPORTED_SKUS.data());
    if (envSkus && *envSkus)
    {
        std::stringstream ss(envSkus);
        std::string sku;
        while (std::getline(ss, sku, ','))
        {
            // Remove whitespace
            sku.erase(std::remove_if(sku.begin(), sku.end(), ::isspace), sku.end());
            if (!sku.empty())
            {
                std::ranges::transform(sku, sku.begin(), ::tolower);
                m_supportedSkus.try_emplace(sku);
            }
        }
        log_info("Overriding supported SKUs from environment: {}", envSkus);
    }
}

std::unordered_map<std::string, DcgmNs::MnDiag::MnDiagSkuSettings> DcgmMnDiagManager::GetSupportedSkus()
{
    return m_supportedSkus;
}

dcgmReturn_t DcgmMnDiagManager::BroadcastRunParametersToRemoteNodes(dcgmRunMnDiag_t const &params,
                                                                    unsigned int timeToRunSeconds,
                                                                    std::optional<MnDiagWorkload> const &workload,
                                                                    std::optional<uid_t> sessionUid)
{
    if (workload.has_value()
        && (workload->fileName.size() >= DCGM_MAX_STR_LENGTH
            || workload->content.size() > DCGM_MNDIAG_MAX_WORKLOAD_SIZE))
    {
        log_error("Workload {} ({} bytes) does not fit in the broadcast run parameters",
                  workload->fileName,
                  workload->content.size());
        return DCGM_ST_BADPARAM;
    }
    uid_t const workloadOwner = sessionUid.value_or(m_workloadFileOps->GetProcessEuid());
    std::optional<std::string> workloadOwnerName;
    if (workload.has_value())
    {
        workloadOwnerName = m_workloadFileOps->GetUserName(workloadOwner);
        if (!workloadOwnerName.has_value())
        {
            log_error(
                "Workload {} owner UID {} has no local account on the head node", workload->fileName, workloadOwner);
            return DCGM_ST_NO_PERMISSION;
        }
        if (workloadOwnerName->size() >= DCGM_MAX_STR_LENGTH)
        {
            log_error("Workload {} owner user name '{}' does not fit in the broadcast run parameters",
                      workload->fileName,
                      *workloadOwnerName);
            return DCGM_ST_BADPARAM;
        }
    }
    auto const fillWorkload = [&workload, &workloadOwnerName](dcgmMultinodeRunParams_v3 &runParams) {
        if (workload.has_value())
        {
            SafeCopyTo(runParams.sessionUserName, workloadOwnerName->c_str());
            SafeCopyTo(runParams.workloadFileName, workload->fileName.c_str());
            runParams.workloadSize = static_cast<unsigned int>(workload->content.size());
            memcpy(runParams.workloadContent, workload->content.data(), workload->content.size());
        }
    };

    // Handle the head node first (local processing)
    dcgm_mndiag_msg_run_params_t dummyMsgOnHeadNode {};
    dummyMsgOnHeadNode.header.version             = dcgm_mndiag_msg_run_params_version3;
    dummyMsgOnHeadNode.header.length              = sizeof(dummyMsgOnHeadNode);
    dummyMsgOnHeadNode.runParams.headNodeId       = m_currentNodeId;
    dummyMsgOnHeadNode.runParams.timeToRunSeconds = timeToRunSeconds;
    dummyMsgOnHeadNode.runParams.startupAllowanceSeconds
        = static_cast<unsigned int>(m_currentTestInfo.startupAllowance.count());
    memcpy(&dummyMsgOnHeadNode.runParams.runMnDiag, &params, sizeof(dcgmRunMnDiag_v2));

    SafeCopyTo(dummyMsgOnHeadNode.runParams.testBinaryPath, m_currentTestInfo.testBinaryPath.c_str());
    SafeCopyTo(dummyMsgOnHeadNode.runParams.testPrefix, m_currentTestInfo.testPrefix.c_str());
    fillWorkload(dummyMsgOnHeadNode.runParams);

    auto headResult = HandleBroadcastRunParameters((dcgm_module_command_header_t *)&dummyMsgOnHeadNode);
    if (headResult != DCGM_ST_OK)
    {
        log_error("Failed to apply broadcast run parameters on head node: {}", errorString(headResult));
        return headResult;
    }

    dcgmReturn_t const fanOutResult = FanOutMultinodeRequest(
        m_connectionManager->GetConnections(),
        m_dcgmOps,
        c_maxConcurrentHostRequests,
        m_currentTestInfo.testType,
        MnDiagRequestType::BroadcastRunParameters,
        [this, &params, timeToRunSeconds, &fillWorkload](std::string const &, dcgmMultinodeRequest_t &request) {
            request.requestData.runParams.headNodeId       = m_currentNodeId;
            request.requestData.runParams.timeToRunSeconds = timeToRunSeconds;
            request.requestData.runParams.startupAllowanceSeconds
                = static_cast<unsigned int>(m_currentTestInfo.startupAllowance.count());
            memcpy(&request.requestData.runParams.runMnDiag, &params, sizeof(dcgmRunMnDiag_v2));
            SafeCopyTo(request.requestData.runParams.testBinaryPath, m_currentTestInfo.testBinaryPath.c_str());
            SafeCopyTo(request.requestData.runParams.testPrefix, m_currentTestInfo.testPrefix.c_str());
            fillWorkload(request.requestData.runParams);
        },
        [](std::string const &hostname, dcgmMultinodeRequest_t &, dcgmReturn_t rpcResult) -> dcgmReturn_t {
            if (rpcResult != DCGM_ST_OK)
            {
                log_error("Failed to broadcast parameters to remote node {}. Return: ({}): {}",
                          hostname,
                          std::to_underlying(rpcResult),
                          errorString(rpcResult));
                return rpcResult;
            }
            log_debug("Successfully broadcast parameters to remote node {}", hostname);
            return DCGM_ST_OK;
        });

    if (fanOutResult == DCGM_ST_OK)
    {
        log_info("Successfully broadcast parameters to all remote nodes");
    }
    return fanOutResult;
}


void DcgmMnDiagManager::PopulateMpiFailureResponseStruct(MnDiagMpiRunnerBase *mpiRunner,
                                                         dcgmMnDiagResponse_v2 &response,
                                                         std::optional<pid_t> mpiPID,
                                                         DcgmNs::Utils::LogPaths const &logPaths)
{
    mpiRunner->PopulateResponse(&response, m_nodeInfo);

    if (auto exitCode = mpiRunner->GetMpiProcessExitCode(); exitCode.has_value() && *exitCode != 0)
    {
        log_error("MPI process with PID {} exited with non-zero exit code: {}", *mpiPID, *exitCode);
        // Set the response status to FAILED
        response.tests[0].result = DCGM_DIAG_RESULT_FAIL;
        SafeCopyTo(response.tests[0].auxData.data,
                   fmt::format("MPI exited with code: {}; Check logs: {}, {} for more details",
                               *exitCode,
                               logPaths.stdoutFileName.string(),
                               logPaths.stderrFileName.string())
                       .c_str());
        response.tests[0].auxData.version = dcgmMnDiagTestAuxData_version1;
    }
}

int DcgmMnDiagManager::GetCudaVersion()
{
    int cudaVersion = 0;
    m_coreProxy->GetCudaVersion(cudaVersion);
    return cudaVersion;
}

dcgmReturn_t DcgmMnDiagManager::AuthorizeRemoteConnections(dcgmMultinodeTestType_t testType)
{
    log_debug("Starting authorization of remote connections");

    // First authorize the head node
    dcgmReturn_t dcgmResult = HandleAuthorizeConnection(m_currentNodeId);
    if (dcgmResult != DCGM_ST_OK)
    {
        log_error("Failed to authorize head node connection");
        return dcgmResult;
    }

    dcgmReturn_t const fanOutResult = FanOutMultinodeRequest(
        m_connectionManager->GetConnections(),
        m_dcgmOps,
        c_maxConcurrentHostRequests,
        testType,
        MnDiagRequestType::AuthorizeConnection,
        [this](std::string const &, dcgmMultinodeRequest_t &request) {
            request.requestData.authorization.headNodeId = m_currentNodeId;
        },
        [](std::string const &hostname, dcgmMultinodeRequest_t &, dcgmReturn_t rpcResult) -> dcgmReturn_t {
            if (rpcResult != DCGM_ST_OK)
            {
                log_error("Failed to authorize connection with {}: {}", hostname, errorString(rpcResult));
                return rpcResult;
            }
            log_debug("Successfully authorized connection with {}", hostname);
            return DCGM_ST_OK;
        });

    if (fanOutResult == DCGM_ST_OK)
    {
        log_info("Successfully authorized all remote connections");
    }
    return fanOutResult;
}

dcgmReturn_t DcgmMnDiagManager::RevokeRemoteAuthorizations()
{
    log_debug("Starting revocation of remote authorizations");

    // First revoke authorization on the head node
    dcgmReturn_t dcgmResult = HandleRevokeAuthorization(m_currentNodeId);
    if (dcgmResult != DCGM_ST_OK)
    {
        log_error("Failed to revoke authorization for head node");
        return dcgmResult;
    }

    dcgmReturn_t const fanOutResult = FanOutMultinodeRequest(
        m_connectionManager->GetConnections(),
        m_dcgmOps,
        c_maxConcurrentHostRequests,
        m_currentTestInfo.testType,
        MnDiagRequestType::RevokeAuthorization,
        [this](std::string const &, dcgmMultinodeRequest_t &request) {
            request.requestData.authorization.headNodeId = m_currentNodeId;
        },
        [](std::string const &hostname, dcgmMultinodeRequest_t &, dcgmReturn_t rpcResult) -> dcgmReturn_t {
            if (rpcResult != DCGM_ST_OK)
            {
                log_error("Failed to revoke authorization for connection: {}. Return: ({}): {}",
                          hostname,
                          std::to_underlying(rpcResult),
                          errorString(rpcResult));
                return rpcResult;
            }
            log_debug("Successfully revoked authorization for connection with {}", hostname);
            return DCGM_ST_OK;
        });

    if (fanOutResult == DCGM_ST_OK)
    {
        log_info("Successfully revoked all remote authorizations");
    }
    return fanOutResult;
}

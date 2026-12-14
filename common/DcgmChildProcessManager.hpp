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

#include "dcgm_structs.h"
#include "dcgm_structs_internal.h"

#include <ChildProcess/ChildProcess.hpp>
#include <ChildProcess/IoContext.hpp>
#include <DcgmUtilities.h>
#include <FileHandle/FileHandle.hpp>

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#define INVALID_CHILD_PROCESS_HANDLE ((ChildProcessHandle_t)0)

using ChildProcessFactory = std::function<std::unique_ptr<DcgmNs::Common::Subprocess::ChildProcessBase>()>;
using IoContextFactory    = std::function<std::unique_ptr<IoContext>()>;

static ChildProcessFactory DefaultChildProcessFactory = []() {
    return std::make_unique<DcgmNs::Common::Subprocess::ChildProcess>();
};

static IoContextFactory DefaultIoContextFactory = []() {
    return std::make_unique<IoContext>();
};

dcgmReturn_t WriteToFd(std::byte const *data, size_t size, DcgmNs::Utils::FileHandle &fd, std::stop_token &stopToken);

class DcgmChildProcessManager
{
public:
    /**
     * @param[in] processFactory    Produces ChildProcess instances on Spawn. Defaults to the real ChildProcess. Each
     *                              returned object's Stop, Kill, IsAlive, and GetPid methods must be thread-safe when
     *                              called on that same object by different threads. Destroy or Reset may call Kill
     *                              while an earlier Stop is still running.
     * @param[in] ioContextFactory  Produces the IoContext owned by the manager. Called once at construction and again
     *                              during Reset() to rebuild the IoContext. The factory may throw; Reset() reports the
     *                              failure via DCGM_ST_GENERIC_ERROR and leaves the manager in a state where every
     *                              handle-based operation rejects with DCGM_ST_BADPARAM and Spawn rejects with
     *                              DCGM_ST_UNINITIALIZED until a subsequent Reset() succeeds.
     */
    explicit DcgmChildProcessManager(ChildProcessFactory processFactory = DefaultChildProcessFactory,
                                     IoContextFactory ioContextFactory  = DefaultIoContextFactory);
    /**
     * Destroy the manager. Waits for any in-flight Reset() to finish, then enters the reset gate
     * (blocking new handle-based operations), waits for active spawns, invalidates all handles, and
     * kills the managed processes. It then waits for already-entered operations to release their
     * ProcessInfoGuard before destroying the extracted process state. Killing before waiting lets
     * an already-entered Wait() finish. Concurrent destruction with Reset() or accessors is therefore
     * safe, but callers still must not call into the manager after destruction begins.
     */
    ~DcgmChildProcessManager();
    /**
     * Spawn a new child process.
     * If Reset has already started, this returns DCGM_ST_PENDING without creating a process.
     * If Spawn is already active, Reset waits for it to finish before replacing the manager IoContext.
     *
     * @param[in] params       Parameters required to spawn the child process
     * @param[out] handle      Handle to the ChildProcess instance
     * @param[out] pid         Process ID of the spawned process
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t Spawn(dcgmChildProcessParams_t const &params, ChildProcessHandle_t &handle, int &pid);
    /**
     * Stop the child process (issues a SIGTERM, unless specified otherwise).
     * Verify that the process was stopped with IsAlive().
     * If Reset has already started, the handle is invalidated and this returns DCGM_ST_BADPARAM.
     * An already-started Stop may overlap Reset's Kill; Reset waits for Stop before destroying process state.
     *
     * @param[in] handle      Handle to the ChildProcess instance
     * @param[in] force       Whether to force the process to stop with SIGKILL
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t Stop(ChildProcessHandle_t handle, bool force = false);
    /**
     * Get the status of the child process.
     * If Reset has already started, the handle is invalidated and this returns DCGM_ST_BADPARAM.
     * Calls that already resolved the handle before Reset started complete against the retained process state.
     *
     * @param[in] handle      Handle to the ChildProcess instance
     * @param[out] status     Status of the child process
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t GetStatus(ChildProcessHandle_t handle, dcgmChildProcessStatus_t &status);
    /**
     * Wait for the child process to exit. Default is -1 (no timeout).
     * If Reset has already started, the handle is invalidated and this returns DCGM_ST_BADPARAM.
     * Calls that already resolved the handle before Reset started keep waiting on that process; Reset kills the
     * process so an unbounded wait can unblock naturally, then waits for the call to exit before destroying state.
     *
     * @param[in] handle      Handle to the ChildProcess instance
     * @param[in] timeoutSec  Timeout in seconds
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t Wait(ChildProcessHandle_t handle, int timeoutSec = -1);
    /**
     * Destroy the child process.
     * Accessor functions that already resolved the handle may continue safely;
     * later lookups for the same handle will fail after Destroy removes it.
     * Destroy and Reset are winner-takes-handle: whichever removes the handle owns process teardown, and the loser
     * returns DCGM_ST_BADPARAM without touching the process.
     *
     * @param[in] handle             Handle to the ChildProcess instance
     * @param[in] sigTermTimeoutSec  Timeout in seconds for SIGTERM
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t Destroy(ChildProcessHandle_t handle, int sigTermTimeoutSec = 10);
    /**
     * Get the standard error handle of the child process.
     * If Reset has already started, the handle is invalidated and this returns DCGM_ST_BADPARAM.
     * Calls that already resolved the handle before Reset started complete against the retained process state.
     *
     * @param[in] handle      Handle to the ChildProcess instance
     * @param[out] fd         Duplicated file descriptor of the standard error. Caller owns the descriptor and must
     *                        close it.
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t GetStdErrHandle(ChildProcessHandle_t handle, int &fd);
    /**
     * Get the standard output handle of the child process.
     * If Reset has already started, the handle is invalidated and this returns DCGM_ST_BADPARAM.
     * Calls that already resolved the handle before Reset started complete against the retained process state.
     *
     * @param[in] handle      Handle to the ChildProcess instance
     * @param[out] fd         Duplicated file descriptor of the standard output. Caller owns the descriptor and must
     *                        close it.
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t GetStdOutHandle(ChildProcessHandle_t handle, int &fd);
    /**
     * Get the data channel handle of the child process.
     * If Reset has already started, the handle is invalidated and this returns DCGM_ST_BADPARAM.
     * Calls that already resolved the handle before Reset started complete against the retained process state.
     *
     * @param[in] handle      Handle to the ChildProcess instance
     * @param[out] fd         Duplicated file descriptor of the data channel. Caller owns the descriptor and must
     *                        close it.
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t GetDataChannelHandle(ChildProcessHandle_t handle, int &fd);

    /**
     * Reset the ChildProcessManager to clean state.
     * Cleans up all processes and resets internal state to prevent
     * signal handling corruption between runs.
     * Reset blocks new handle-based operations, waits for any active Spawn to finish, invalidates all handles, kills
     * moved processes, waits for already-entered operations to exit, destroys old process state, then replaces the
     * manager IoContext by invoking the IoContext factory supplied at construction.
     * If another Reset is already pending or running, this returns DCGM_ST_IN_USE.
     * If the IoContext factory throws while building the new IoContext, this returns DCGM_ST_GENERIC_ERROR. In that
     * case the manager is left in a degraded but consistent state: the process map and IoContext have been cleared,
     * the reset gate is released, every handle-based operation returns DCGM_ST_BADPARAM, and Spawn returns
     * DCGM_ST_UNINITIALIZED until a subsequent Reset() succeeds and rebuilds the IoContext.
     *
     * @returns DCGM_ST_OK if successful, error code otherwise
     */
    dcgmReturn_t Reset();

    /**
     * Set the hang detection monitor.
     *
     * @param[in] monitor Non-owning ptr to hang detect monitor; caller must ensure monitor remains valid.
     *                    May be nullptr if hang detection is disabled.
     */
    void SetHangDetectMonitor(class HangDetectMonitor *monitor);

    /**
     * Start hang detection for a process.
     *
     * @param[in] pid Process to monitor for hangs.
     *
     * @note This monitors the process as a whole: individual threads and sub-processes are not monitored.
     *       See NVVS for an example of how individual threads and sub-processes can be monitored.
     */
    void StartHangDetection(pid_t const pid);

    /**
     * Stop hang detection for a process.
     *
     * @param[in] pid Process to stop monitoring for hangs.
     */
    void StopHangDetection(pid_t const pid);

private:
    struct PipeInfo
    {
        DcgmNs::Utils::FileHandle readFd; //!< Manager-owned read end of the pipe
        std::jthread thread;              //!< Thread to write stdout/stderr/data-channel data to the pipe.
    };
    ChildProcessFactory m_processFactory; //!< Factory used to allocate a ChildProcess per Spawn().
    IoContextFactory m_ioContextFactory;  //!< Factory used to build m_ioContext at construction and during Reset().

    /**
     * Per-process state held in m_processes by shared_ptr so that operations that already resolved
     * a handle keep the ProcessInfo alive even if Destroy()/Reset() remove the map entry.
     */
    struct ProcessInfo
    {
        std::unique_ptr<DcgmNs::Common::Subprocess::ChildProcessBase> process; //!< Owned ChildProcess for this handle.
        PipeInfo stdErrPipe;                                                   //!< stderr pipe + reader thread.
        PipeInfo stdOutPipe;                                                   //!< stdout pipe + reader thread.
        PipeInfo dataChannelPipe; //!< Optional data-channel pipe + reader thread.
        pid_t hangDetectPid = 0;  //!< Stable process PID used for hang detection and logging.
    };
    using ProcessInfoPtr
        = std::shared_ptr<ProcessInfo>; //!< Strong reference type used by GetProcessInfo / ExtractProcessInfo.
    using ProcessInfoMap = std::unordered_map<ChildProcessHandle_t, ProcessInfoPtr>; //!< Handle → ProcessInfo map.

    struct ProcessCleanupResult
    {
        size_t processCount;     //!< Number of processes removed from the manager.
        dcgmReturn_t returnCode; //!< Worst process termination result.
    };

    /*
     * ActiveOperationGuard is the raw reset-gate token. Holding one keeps m_activeOperations incremented; if the token
     * represents a spawn it also keeps m_activeSpawns incremented. Process cleanup uses those counters in two phases:
     * - active spawns must drain before cleanup can invalidate handles and Reset can later replace m_ioContext;
     * - all active operations must drain after cleanup kills old processes and before old state is destroyed.
     *
     * The guard is movable so helpers can return it, but it is not copyable because each active count increment must
     * have exactly one matching decrement.
     */
    class ActiveOperationGuard
    {
    public:
        /** Empty (disengaged) guard; destruction is a no-op. */
        ActiveOperationGuard() = default;
        /** Engaged guard. Caller has already incremented m_activeOperations (and m_activeSpawns if isSpawn) under
         * m_resetMutex. */
        ActiveOperationGuard(DcgmChildProcessManager &manager, bool isSpawn) noexcept;
        ActiveOperationGuard(ActiveOperationGuard const &)            = delete;
        ActiveOperationGuard &operator=(ActiveOperationGuard const &) = delete;
        ActiveOperationGuard(ActiveOperationGuard &&other) noexcept;
        /** Decrements the counters and notifies m_resetCv if engaged. */
        ~ActiveOperationGuard();

        /** True if engaged (i.e., holds a counter increment). */
        explicit operator bool() const noexcept;
        /** Decrement now and disengage. Idempotent. */
        void Reset() noexcept;

    private:
        DcgmChildProcessManager *m_manager = nullptr; //!< Non-owning. nullptr ⇔ disengaged.
        bool m_isSpawn                     = false;   //!< True if this guard also tracks m_activeSpawns.
    };

    /*
     * ProcessInfoGuard combines two things that must have the same lifetime for handle-based operations:
     * - a retained shared_ptr<ProcessInfo>, so Destroy/Reset can remove the handle without destroying state used by an
     *   already-entered operation;
     * - an embedded ActiveOperationGuard, so Reset waits for the operation to stop using ProcessInfo before clearing
     *   the old process map and replacing m_ioContext.
     *
     * GetProcessInfo() and ExtractProcessInfo() return this guard only after entering the reset gate and resolving or
     * extracting the handle. The destruction order of the two members is the correctness invariant; see the comment
     * on the members below. Move-assignment is deleted because it cannot preserve that invariant without going back to
     * the hand-written ordering this class is meant to eliminate; the guard is move-constructible only.
     */
    class ProcessInfoGuard
    {
    public:
        /** Empty (no ProcessInfo); operator bool() returns false. */
        ProcessInfoGuard() = default;
        /** Engaged guard. Caller has already entered the reset gate and resolved/extracted the handle. */
        ProcessInfoGuard(ActiveOperationGuard guard, ProcessInfoPtr processInfo) noexcept;
        ProcessInfoGuard(ProcessInfoGuard const &)                = delete;
        ProcessInfoGuard &operator=(ProcessInfoGuard const &)     = delete;
        ProcessInfoGuard(ProcessInfoGuard &&) noexcept            = default;
        ProcessInfoGuard &operator=(ProcessInfoGuard &&) noexcept = delete;
        ~ProcessInfoGuard()                                       = default;

        /** True if a ProcessInfo was resolved; false on lookup miss or disengaged guard. */
        explicit operator bool() const noexcept;
        /** Member-access on the retained ProcessInfo. UB if !*this. */
        ProcessInfo *operator->() const noexcept;

    private:
        /*
         * Declaration order encodes a correctness invariant. m_processInfo is declared last, so it is destroyed
         * first - releasing the shared_ptr while m_guard still keeps m_activeOperations > 0. Only then is m_guard
         * destroyed, which decrements the counter and lets Reset proceed. Reordering these two fields lets Reset
         * tear down m_ioContext while we still own a ProcessInfo that uses it. Do not reorder.
         */
        ActiveOperationGuard m_guard;
        ProcessInfoPtr m_processInfo;
    };

    std::unique_ptr<IoContext> m_ioContext; //!< Single shared IoContext for all live processes. Rebuilt by Reset().
                                            //!< nullptr while the manager is in the degraded post-failed-Reset state.
    std::atomic<ChildProcessHandle_t>
        m_nextHandle //!< Monotonically increasing handle source. Reset() resets to INVALID to invalidate prior handles.
        = INVALID_CHILD_PROCESS_HANDLE;
    std::mutex m_processesMutex; //!< Guards m_processes lookup/insert/extract. See lock order below.
    ProcessInfoMap m_processes;  //!< Live process handles. Guarded by m_processesMutex.

    /*
     * Lock ordering:
     * 1. m_resetMutex gates reset entry and tracks active operations.
     * 2. m_processesMutex protects handle lookup/extraction in m_processes.
     * Code may take m_resetMutex and then m_processesMutex for a short map lookup/extract.
     * Code must not take m_processesMutex before m_resetMutex.
     * Code must not call process Stop/Kill/Wait, join pipe threads, or destroy process state while holding either
     * m_resetMutex or m_processesMutex.
     *
     * Reset and the destructor mark m_resetPendingOrRunning under m_resetMutex before cleanup. Cleanup waits for active
     * spawns, extracts all handles under m_processesMutex, kills moved processes, then waits for
     * m_activeOperations to drain before destroying process state. A Kill may overlap an already-entered Stop. Reset
     * subsequently replaces m_ioContext and reopens the gate; the destructor leaves the gate closed.
     */
    std::mutex m_resetMutex;           //!< Gates reset entry and tracks active operations. Top of lock order.
    std::condition_variable m_resetCv; //!< Signalled when m_activeOperations or m_resetPendingOrRunning change.
    bool m_resetPendingOrRunning
        = false; //!< True while Reset() or ~DcgmChildProcessManager holds the gate; blocks new Spawn/accessor.
    size_t m_activeOperations = 0; //!< Count of in-flight Spawn/accessor calls that have entered past the gate.
    size_t m_activeSpawns
        = 0; //!< Subset of m_activeOperations currently inside Spawn (in Create against the current IoContext).

    class HangDetectMonitor *m_monitor
        = nullptr; //!< Non-owning. Caller must keep alive. nullptr disables hang detection.

    /**
     * Enter the reset gate as a spawn. Increments m_activeOperations and m_activeSpawns under
     * m_resetMutex if no Reset is pending; otherwise returns a disengaged guard. Caller must check
     * operator bool() before proceeding.
     */
    ActiveOperationGuard BeginSpawnOperation();
    /**
     * Enter the reset gate and look up `handle` in m_processes. Returns an engaged guard holding
     * a shared_ptr to the ProcessInfo on success; a disengaged guard if the handle is invalid or
     * Reset has marked the gate.
     */
    ProcessInfoGuard GetProcessInfo(ChildProcessHandle_t handle);
    /**
     * Enter the reset gate and extract `handle` from m_processes. Same semantics as
     * GetProcessInfo() except the handle is also removed from the map on success — the caller
     * "wins" the handle versus a concurrent Reset/Destroy.
     */
    ProcessInfoGuard ExtractProcessInfo(ChildProcessHandle_t handle);
    /** Counter-decrement counterpart to BeginSpawnOperation / Get / ExtractProcessInfo. */
    void EndActiveOperation(bool isSpawn) noexcept;
    /**
     * Remove and terminate all managed processes while the reset gate is held.
     *
     * Waits for active spawns before invalidating handles, kills the extracted processes so active Wait() calls can
     * finish, then waits for all active operations before destroying the extracted process state.
     *
     * @pre m_resetPendingOrRunning is true.
     */
    ProcessCleanupResult CleanupProcesses(int sigTermTimeoutSec);
    /** Allocate a fresh non-INVALID handle. Wraps around 2^32 - 1. */
    ChildProcessHandle_t GetNextHandle();

    /** Spawn a pipe thread that drains a channel into a write fd. Implementation detail of Spawn(). */
    template <typename ChannelType, typename WriteFunction>
    dcgmReturn_t CreateChannelPipe(ChannelType &channelSource, WriteFunction writeFunction, PipeInfo &outPipe);

    /** Insert a fully-populated ProcessInfo into m_processes under m_processesMutex. */
    void AddProcessInfo(ChildProcessHandle_t handle, ProcessInfoPtr processInfo);
};

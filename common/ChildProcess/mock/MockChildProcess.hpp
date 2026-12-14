/**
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

#include <ChildProcess/ChildProcess.hpp>
#include <ChildProcess/FramedChannel.hpp>
#include <ChildProcess/StdLines.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

/**
 * MockChildProcess class used for testing DcgmChildProcessManager.
 *
 * Per-process state (alive/exit/pid/wait timeout/spawn params/pipes) is stored on each
 * instance, so multiple concurrently-spawned mocks do not alias each other. A small set of
 * static helpers (SetPid, Reset, CloseAllPipes, GetLast*, Simulate*, Write*, Get*) is
 * preserved for backward compatibility with the existing single-mock test patterns; each
 * targets either the most recently constructed live instance or aggregate state, as
 * documented per method.
 */
class MockChildProcess final : public DcgmNs::Common::Subprocess::ChildProcessBase
{
public:
    /**
     * Create a mock child process with configured parameters.
     *
     * @param[in] ioContext        I/O context used to manage the child process.
     * @param[in] executable       Executable path to record.
     * @param[in] args             Optional argument vector to record.
     * @param[in] env              Optional environment entries to record.
     * @param[in] userName         Optional user name to record.
     * @param[in] channelFd        Optional legacy framed data-channel descriptor to record and register.
     * @param[in] environmentMode  Environment composition mode to record.
     * @param[in] allowedFds       Optional close-all-except descriptor allow-list to record.
     * @param[in] commandLineLoggingEnabled  Whether command-line logging is enabled to record.
     */
    void Create(IoContext &ioContext,
                boost::filesystem::path const &executable,
                std::optional<std::vector<std::string>> const &args                    = std::nullopt,
                std::optional<std::unordered_map<std::string, std::string>> const &env = std::nullopt,
                std::optional<std::string> const &userName                             = std::nullopt,
                std::optional<int> channelFd                                           = std::nullopt,
                DcgmNs::Common::Subprocess::ChildProcessEnvironmentMode environmentMode
                = DcgmNs::Common::Subprocess::ChildProcessEnvironmentMode::Inherit,
                std::optional<DcgmNs::Common::Subprocess::ChildProcessFds> const &allowedFds = std::nullopt,
                bool commandLineLoggingEnabled                                               = false) override;

    /**
     * Simulate running the child process
     */
    void Run() override;

    /**
     * Stop the mock child process
     *
     * @param force Whether to send SIGKILL (true) or SIGTERM (false)
     */
    void Stop(bool force = false) override;

    /**
     * Kill the mock child process, sending SIGTERM and then SIGKILL if needed
     *
     * @param sigTermTimeoutSec Timeout in seconds for SIGTERM
     */
    void Kill(int sigTermTimeoutSec = 10) override;

    /**
     * Get standard error buffer
     *
     * @param errorStrings Buffer to write error strings to
     * @param block Whether to block until data is available
     */
    void GetStdErrBuffer(fmt::memory_buffer &errorStrings, bool block) override;

    /**
     * Get standard output buffer
     *
     * @param outStrings Buffer to write output strings to
     * @param block Whether to block until data is available
     */
    void GetStdOutBuffer(fmt::memory_buffer &outStrings, bool block) override;

    /**
     * Get standard output lines
     *
     * @return Reference to the standard output lines
     */
    DcgmNs::Common::Subprocess::StdLines &StdOut() override;

    /**
     * Get standard error lines
     *
     * @return Reference to the standard error lines
     */
    DcgmNs::Common::Subprocess::StdLines &StdErr() override;

    /**
     * Register or replace a framed data channel in the mock.
     *
     * @param[in] fd Child-visible file descriptor represented by the framed channel.
     *
     * This method is not thread-safe. It is not expected to throw except for allocation failure.
     */
    void AddFramedChannel(int fd) override;

    /**
     * Get the mock's legacy framed data channel.
     *
     * @return Reference to the channel associated with the legacy fd, or std::nullopt if no legacy fd is configured.
     *
     * This method is not thread-safe. It does not throw.
     */
    std::optional<std::reference_wrapper<DcgmNs::Common::Subprocess::FramedChannel>> GetFdChannel() override;

    /**
     * Get the mock framed data channel for a specific fd.
     *
     * @param[in] fd Child-visible file descriptor to look up.
     *
     * @return Reference to the registered channel, or std::nullopt if fd is not registered.
     *
     * This method is not thread-safe. It does not throw.
     */
    std::optional<std::reference_wrapper<DcgmNs::Common::Subprocess::FramedChannel>> GetFdChannel(int fd) override;

    /**
     * Register a deterministic timeout callback for a framed channel in the mock.
     *
     * @param[in] fd Registered framed channel file descriptor.
     * @param[in] duration Positive idle duration to store for later inspection.
     * @param[in] handler Callback stored until TriggerChannelTimeout(fd) invokes it.
     *
     * @return Empty expected on success; InvalidDuration for non-positive duration; NotRegistered for unknown fd.
     *
     * @thread-safety Not thread-safe. The handler is never invoked by this method; TriggerChannelTimeout(fd) invokes it
     * on the caller's thread and not under an internal lock. Callers must make the handler safe for that context.
     */
    std::expected<void, DcgmNs::Common::Subprocess::ChannelTimeoutError> OnChannelTimeout(
        int fd,
        std::chrono::milliseconds duration,
        std::function<void()> handler) override;

    /**
     * Get the process ID
     *
     * @return Process ID (simulated in mock)
     */
    std::optional<pid_t> GetPid() const override;

    /**
     * Check if the process is alive
     *
     * @return True if the process is alive, false otherwise
     */
    bool IsAlive() const override;

    /**
     * Check whether the mock child process failed during launch.
     *
     * @return True when the mock is configured as a failed launch; false otherwise.
     */
    bool FailedToLaunch() const override;

    /**
     * Get the exit code
     *
     * @return Exit code of the process
     */
    std::optional<int> GetExitCode() const override;

    /**
     * Get the signal that caused the process to terminate
     *
     * @return Signal number or std::nullopt if none
     */
    std::optional<int> ReceivedSignal() const override;

    /**
     * Wait for the process to exit
     *
     * @param timeout Timeout to wait for process to exit
     */
    void Wait(std::optional<std::chrono::milliseconds> timeout = std::nullopt) override;

    /**
     * Snapshot of the arguments most recently passed to Create() on the current live instance.
     * Populated by Create() and read by tests via GetSpawnParams().
     */
    struct SpawnParams
    {
        boost::filesystem::path executable;               //!< Executable path passed to Create().
        std::vector<std::string> args;                    //!< Argument vector passed to Create().
        std::unordered_map<std::string, std::string> env; //!< Environment overrides passed to Create().
        std::optional<std::string> userName;              //!< User to drop privileges to, if any.
        std::optional<int> dataChannelFd;                 //!< Legacy framed data-channel descriptor passed to Create().
        bool commandLineLoggingEnabled;                   //!< Command-line logging setting passed to Create().
        std::optional<DcgmNs::Common::Subprocess::ChildProcessFds> allowedFds; /*!< Descriptor allow-list passed to
                                                                                    Create(). */
    };

    // The following methods are used to set the state of the mock process
    // and are not part of the ChildProcessBase interface.

    /**
     * Set the pid that the next-constructed MockChildProcess will report from GetPid().
     * Sticky: applies to every subsequent construction until SetPid is called again or
     * Reset() clears it.
     *
     * @param pid Process ID to set
     */
    static void SetPid(pid_t pid);

    // The implicit-target helpers below (SimulateExit, WriteTo*, GetSpawnParams,
    // GetWaitTimeout) act on s_instances.back() — unambiguous only when exactly one
    // mock is alive. They assert that invariant in debug builds; release builds fall
    // back to the back() heuristic. For multi-mock tests, prefer adding a pid-targeted
    // variant rather than relying on construction order.

    /**
     * Type of a test-injection hook. Each ChildProcess method below has an associated hook that,
     * when set, is invoked on every call to the matching method *before* the method's own state
     * mutation. Hooks are stored as static process-wide state.
     *
     * Thread-safety contract: the Set*Hook / SetWaitBlocksUntilExit / GetKillCallCount helpers below mutate or read
     * process-wide test state guarded only by the mock's static mutex. They are safe to call from test-setup code that
     * runs single-threaded before kicking off concurrent test threads; they are *not* intended to be called from
     * multiple test threads concurrently. The hook callbacks themselves can be invoked from any thread that drives a
     * mock instance and must therefore be internally thread-safe.
     */
    using Hook = std::function<void()>;
    /** Install a hook invoked at the end of Create(); set {} to clear. */
    static void SetCreateHook(Hook hook);
    /** Install a hook invoked on every IsAlive(), before the m_isAlive read; set {} to clear. */
    static void SetIsAliveHook(Hook hook);
    /** Install a hook invoked at the start of Wait(), before any blocking; set {} to clear. */
    static void SetWaitHook(Hook hook);
    /** Install a hook invoked at the start of Stop(), before the m_isAlive read; set {} to clear. */
    static void SetStopHook(Hook hook);
    /** Install a hook invoked at the end of Kill(), after the m_isAlive write; set {} to clear. */
    static void SetKillHook(Hook hook);
    /** If true, an untimed Wait() polls the instance's m_isAlive until it turns false. Default false. */
    static void SetWaitBlocksUntilExit(bool enabled);
    /** Aggregate count of Kill() invocations across all live instances since the last Reset(). */
    static int GetKillCallCount();

    /**
     * Force the unique live mock instance to report as exited with the given exit code
     * and optional terminating signal. Asserts exactly one live MockChildProcess.
     *
     * @param exitCode Exit code to return
     * @param signal Signal that caused termination (or std::nullopt if none)
     */
    static void SimulateExit(int exitCode, std::optional<int> signal = std::nullopt);

    /**
     * Append a line to the stdout queue of the unique live mock instance. Asserts
     * exactly one live MockChildProcess.
     *
     * @param line Line to add to stdout
     */
    static void WriteToStdout(std::string const &line);

    /**
     * Append a line to the stderr queue of the unique live mock instance. Asserts
     * exactly one live MockChildProcess.
     *
     * @param line Line to add to stderr
     */
    static void WriteToStderr(std::string const &line);

    /**
     * Write a single framed record to the data channel of the unique live mock instance,
     * if it has one. Asserts exactly one live MockChildProcess.
     *
     * @param data String data to write to the channel
     */
    static void WriteToDataChannel(std::string const &data);

    /**
     * Return the timeout duration registered for a framed channel on the unique live mock instance.
     * Asserts exactly one live MockChildProcess.
     *
     * @param[in] fd Framed channel file descriptor
     *
     * @return Registered timeout duration, or std::nullopt if no timeout is registered for fd
     */
    static std::optional<std::chrono::milliseconds> GetChannelTimeoutDuration(int fd);

    /**
     * Trigger a registered channel timeout handler on the unique live mock instance.
     * Asserts exactly one live MockChildProcess.
     *
     * @param[in] fd Framed channel file descriptor
     *
     * @return True if a timeout handler was registered and invoked; false otherwise
     */
    static bool TriggerChannelTimeout(int fd);

    /**
     * Close the stdout/stderr/data-channel pipes of every live MockChildProcess instance.
     * Aggregate operation — used after Spawn(s) to release manager pipe-reading threads.
     */
    static void CloseAllPipes();

    /**
     * Return the SpawnParams captured by Create() on the unique live mock instance.
     * Asserts exactly one live MockChildProcess. Returns a default-constructed
     * SpawnParams if no instance is live in release builds.
     *
     * @return The SpawnParams snapshot from the most recent Create() call on the live instance.
     */
    static SpawnParams GetSpawnParams();

    /**
     * Return the wait timeout captured by Wait() on the unique live mock instance.
     * Asserts exactly one live MockChildProcess.
     *
     * @return Wait timeout or std::nullopt if none
     */
    static std::optional<std::chrono::milliseconds> GetWaitTimeout();

    /**
     * Address of the IoContext passed to the most recent Create() across all instances.
     *
     * @return nullptr if Create has not been called since Reset().
     */
    static IoContext *GetLastCreateIoContext();

    /**
     * Monotonically increasing token assigned at every Create() call. Unaffected by
     * allocator address reuse, so tests can detect distinct Create invocations without
     * relying on pointer identity.
     *
     * @return 0 if Create has not been called since Reset().
     */
    static std::uint64_t GetLastCreateIoContextToken();

    /**
     * Clear the static test-setup and cross-call observables (pending pid and the
     * last-Create observables). Does not touch live instances; they manage their own
     * state and unregister themselves on destruction.
     */
    static void Reset();

    /**
     * Constructor for MockChildProcess
     */
    MockChildProcess();

    /**
     * Destructor for MockChildProcess
     */
    ~MockChildProcess() override;

private:
    struct ChannelTimeoutRegistration
    {
        std::chrono::milliseconds duration {}; //!< Registered idle duration before timeout.
        std::function<void()> handler;         //!< Callback invoked by TriggerChannelTimeout().
    };

    // Per-instance state. Guarded by m_instanceMutex; references to m_stdOut/m_stdErr and
    // m_framedDataChannels content are stable for the instance's lifetime once set, so
    // returning a reference past the lock is safe.
    mutable std::mutex m_instanceMutex;
    bool m_isAlive = false;
    std::optional<int> m_exitCode;
    std::optional<int> m_receivedSignal;
    std::optional<pid_t> m_pid;
    std::optional<std::chrono::milliseconds> m_waitTimeout;
    SpawnParams m_spawnParams;
    std::unique_ptr<DcgmNs::Common::Subprocess::StdLines> m_stdOut;
    std::unique_ptr<DcgmNs::Common::Subprocess::StdLines> m_stdErr;
    std::unordered_map<int, std::unique_ptr<DcgmNs::Common::Subprocess::FramedChannel>> m_framedDataChannels;
    std::unordered_map<int, ChannelTimeoutRegistration> m_channelTimeouts;

    // Static test-setup state and cross-instance observables. s_mockMutex guards both these
    // statics and the s_instances registry. Lock order, when both are needed, is always
    // s_mockMutex first, then the per-instance m_instanceMutex.
    static std::mutex s_mockMutex;
    static std::optional<pid_t> s_pendingPid;
    static IoContext *s_lastCreateIoContext;
    static std::uint64_t s_lastCreateIoContextToken;
    // Live-instance registry in construction order. The back() entry is the "current"
    // instance used by static convenience methods that target the most recent mock.
    static std::vector<MockChildProcess *> s_instances;

    // Static test-injection hooks and counters. Hooks fire on every live instance regardless
    // of identity; tests that exercise these are single-mock today. m_waitBlocksUntilExit
    // toggles the behavior of an untimed Wait() to block until the instance's IsAlive turns
    // false. Counts are aggregate across all live instances since the last Reset().
    static Hook s_createHook;
    static Hook s_isAliveHook;
    static Hook s_waitHook;
    static Hook s_stopHook;
    static Hook s_killHook;
    static std::atomic_bool s_waitBlocksUntilExit;
    static std::atomic_int s_killCallCount;
};

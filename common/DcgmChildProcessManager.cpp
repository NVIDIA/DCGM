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

#include "DcgmChildProcessManager.hpp"
#include "DcgmStringHelpers.h"
#include "HangDetectMonitor.h"

#include <chrono>
#include <unistd.h>
#include <utility>

using namespace DcgmNs::Common::Subprocess;

dcgmReturn_t WriteToFd(std::byte const *data, size_t size, DcgmNs::Utils::FileHandle &fd, std::stop_token &stopToken)
{
    // Loop until all bytes are written
    ssize_t bytesWritten     = 0;
    size_t totalBytesWritten = 0;
    while (totalBytesWritten < size)
    {
        if (stopToken.stop_requested())
        {
            log_verbose("Stop requested, exiting write loop");
            return DCGM_ST_OK;
        }
        bytesWritten = fd.Write(data + totalBytesWritten, size - totalBytesWritten);
        if (bytesWritten == -1)
        {
            // If the pipe is full or interrupted, wait for it to be writable
            if (fd.GetErrno() == EAGAIN || fd.GetErrno() == EINTR)
            {
                continue;
            }
            else
            {
                log_error("Failed to write to pipe: {}", strerror(fd.GetErrno()));
                return DCGM_ST_FILE_IO_ERROR;
            }
        }
        totalBytesWritten += bytesWritten;
    }
    log_verbose("Wrote {} bytes to fd {}", totalBytesWritten, fd.Get());
    return DCGM_ST_OK;
}

static dcgmReturn_t WriteStdLinesToFd(StdLines &stdLines, int fd, std::stop_token &stop_token)
{
    DcgmNs::Utils::FileHandle dataFd(fd);
    for (auto &line : stdLines)
    {
        if (auto ret = WriteToFd(reinterpret_cast<std::byte const *>(line.data()), line.size(), dataFd, stop_token);
            ret != DCGM_ST_OK)
        {
            // Caller is responsible for closing the file descriptor
            fd = dataFd.Release();
            return ret;
        }
        // StdLines iterates over lines. Restore newline to the end of the current line.
        if (auto ret = WriteToFd(reinterpret_cast<std::byte const *>("\n"), 1, dataFd, stop_token); ret != DCGM_ST_OK)
        {
            // Caller is responsible for closing the file descriptor
            fd = dataFd.Release();
            return ret;
        }
    }
    // Caller is responsible for closing the file descriptor
    fd = dataFd.Release();
    return DCGM_ST_OK;
}

static dcgmReturn_t WriteFramedChannelToFd(FramedChannel &channel, int fd, std::stop_token &stop_token)
{
    DcgmNs::Utils::FileHandle dataFd(fd);
    for (auto &frame : channel)
    {
        if (auto ret = WriteToFd(reinterpret_cast<std::byte const *>(frame.data()), frame.size(), dataFd, stop_token);
            ret != DCGM_ST_OK)
        {
            // Caller is responsible for closing the file descriptor
            fd = dataFd.Release();
            return ret;
        }
    }
    // Caller is responsible for closing the file descriptor
    fd = dataFd.Release();
    return DCGM_ST_OK;
}

dcgmReturn_t DcgmChildProcessManager::CreateChannelPipe(auto &channelSource, auto writeFunction, PipeInfo &outPipe)
{
    int pipeFds[2];
    if (pipe(pipeFds) != 0)
    {
        log_error("Failed to create pipe: {}", strerror(errno));
        return DCGM_ST_FILE_IO_ERROR;
    }
    log_verbose("Created pipe with fds {} and {}", pipeFds[0], pipeFds[1]);
    DcgmNs::Utils::FileHandle readFd(pipeFds[0]);
    DcgmNs::Utils::FileHandle writeFd(pipeFds[1]);
    std::jthread channelThread(
        [writeFd = std::move(writeFd), &channelSource, writeFunction](std::stop_token stop_token) {
            writeFunction(channelSource, writeFd.Get(), stop_token);
        });

    outPipe = PipeInfo { std::move(readFd), std::move(channelThread) };
    return DCGM_ST_OK;
}

DcgmChildProcessManager::DcgmChildProcessManager(ChildProcessFactory processFactory, IoContextFactory ioContextFactory)
    : m_processFactory(std::move(processFactory))
    , m_ioContextFactory(std::move(ioContextFactory))
    , m_ioContext(m_ioContextFactory())
{}

DcgmChildProcessManager::ActiveOperationGuard::ActiveOperationGuard(DcgmChildProcessManager &manager,
                                                                    bool isSpawn) noexcept
    : m_manager(&manager)
    , m_isSpawn(isSpawn)
{}

DcgmChildProcessManager::ActiveOperationGuard::ActiveOperationGuard(ActiveOperationGuard &&other) noexcept
    : m_manager(std::exchange(other.m_manager, nullptr))
    , m_isSpawn(std::exchange(other.m_isSpawn, false))
{}

DcgmChildProcessManager::ActiveOperationGuard::~ActiveOperationGuard()
{
    Reset();
}

DcgmChildProcessManager::ActiveOperationGuard::operator bool() const noexcept
{
    return m_manager != nullptr;
}

void DcgmChildProcessManager::ActiveOperationGuard::Reset() noexcept
{
    if (m_manager)
    {
        m_manager->EndActiveOperation(m_isSpawn);
        m_manager = nullptr;
        m_isSpawn = false;
    }
}

DcgmChildProcessManager::ProcessInfoGuard::ProcessInfoGuard(ActiveOperationGuard guard,
                                                            ProcessInfoPtr processInfo) noexcept
    : m_guard(std::move(guard))
    , m_processInfo(std::move(processInfo))
{}

DcgmChildProcessManager::ProcessInfoGuard::operator bool() const noexcept
{
    return static_cast<bool>(m_processInfo);
}

DcgmChildProcessManager::ProcessInfo *DcgmChildProcessManager::ProcessInfoGuard::operator->() const noexcept
{
    return m_processInfo.get();
}

DcgmChildProcessManager::ActiveOperationGuard DcgmChildProcessManager::BeginSpawnOperation()
{
    std::unique_lock<std::mutex> lock(m_resetMutex);
    if (m_resetPendingOrRunning)
    {
        return {};
    }

    // From this point until spawnGuard destruction, Reset must not replace the IoContext used for process creation.
    ++m_activeOperations;
    ++m_activeSpawns;
    return ActiveOperationGuard(*this, true);
}

void DcgmChildProcessManager::EndActiveOperation(bool isSpawn) noexcept
{
    std::lock_guard<std::mutex> lock(m_resetMutex);
    if (isSpawn)
    {
        --m_activeSpawns;
    }
    --m_activeOperations;
    m_resetCv.notify_all();
}

dcgmReturn_t DcgmChildProcessManager::Spawn(dcgmChildProcessParams_t const &params,
                                            ChildProcessHandle_t &handle,
                                            int &pid)
{
    handle = INVALID_CHILD_PROCESS_HANDLE;
    pid    = 0;

    std::vector<std::string> args;
    std::unordered_map<std::string, std::string> envMap;
    std::optional<std::string> userName;
    std::optional<int> dataChannelFd;

    // Validate params version
    if (params.version != dcgmChildProcessParams_version1)
    {
        log_error("Invalid params version provided: {}, expected: {}", params.version, dcgmChildProcessParams_version1);
        return DCGM_ST_VER_MISMATCH;
    }

    // Validate executable
    if (!params.executable)
    {
        log_error("Invalid executable.");
        return DCGM_ST_BADPARAM;
    }

    // Validate arguments
    if (params.args && params.numArgs > 0)
    {
        args = std::move(std::vector<std::string>(params.args, params.args + params.numArgs));
    }

    // Validate environment variables
    if (params.env)
    {
        for (auto env : std::span<char const *const>(params.env, params.numEnv))
        {
            auto keyValue = DcgmNs::Split(env, '=');
            if (keyValue.size() != 2)
            {
                log_error("Invalid environment variable: {}", env);
                return DCGM_ST_BADPARAM;
            }
            envMap.insert(std::make_pair(keyValue[0], keyValue[1]));
        }
    }

    // Get user name if specified
    if (params.userName)
    {
        userName = params.userName;
    }

    // Get data channel file descriptor if specified
    if (params.dataChannelFd > 2)
    {
        dataChannelFd = params.dataChannelFd;
    }

    auto spawnGuard = BeginSpawnOperation();
    if (!spawnGuard)
    {
        log_debug("Spawn rejected because ChildProcessManager reset is pending or running");
        return DCGM_ST_PENDING;
    }

    auto *ioContext = m_ioContext.get();
    if (ioContext == nullptr)
    {
        log_warning("Spawn rejected because ChildProcessManager IoContext is not initialized");
        return DCGM_ST_UNINITIALIZED;
    }
    auto process = m_processFactory();
    process->Create(*ioContext,
                    params.executable,
                    std::move(args),
                    std::move(envMap),
                    std::move(userName),
                    std::move(dataChannelFd));
    process->Run();

    // If the process was launched successfully, a valid pid will be returned
    auto getPid = process->GetPid();
    if (getPid.has_value())
    {
        pid = getPid.value();
    }
    else
    {
        log_error("Failed to get pid for child process {}", params.executable);
        return DCGM_ST_CHILD_SPAWN_FAILED;
    }

    // Create pipes for stdout, stderr, and data channel
    PipeInfo stdErrPipe, stdOutPipe, dataChannelPipe;

    // Create stderr pipe
    dcgmReturn_t result = CreateChannelPipe(process->StdErr(), WriteStdLinesToFd, stdErrPipe);
    if (result != DCGM_ST_OK)
    {
        return result;
    }

    // Create stdout pipe
    result = CreateChannelPipe(process->StdOut(), WriteStdLinesToFd, stdOutPipe);
    if (result != DCGM_ST_OK)
    {
        return result;
    }

    // Handle data channel if needed
    auto dataChannel = process->GetFdChannel();
    if (params.dataChannelFd > 2)
    {
        if (!dataChannel.has_value())
        {
            log_error("Child process does not have a data channel");
            return DCGM_ST_UNINITIALIZED;
        }
        // dereference the reference_wrapper to get the FramedChannel, since CreateChannelPipe will create a thread to
        // access the FramedChannel. If we pass the reference_wrapper to CreateChannelPipe, the thread has a possibility
        // to access a stack variable (dataChannel) that is already destroyed.
        auto &channel = dataChannel.value().get();
        result        = CreateChannelPipe(channel, WriteFramedChannelToFd, dataChannelPipe);
        if (result != DCGM_ST_OK)
        {
            return result;
        }
    }

    handle = GetNextHandle();

    auto processInfo             = std::make_shared<ProcessInfo>();
    processInfo->process         = std::move(process);
    processInfo->stdErrPipe      = std::move(stdErrPipe);
    processInfo->stdOutPipe      = std::move(stdOutPipe);
    processInfo->dataChannelPipe = std::move(dataChannelPipe);
    processInfo->hangDetectPid   = pid;

    AddProcessInfo(handle, std::move(processInfo));

    // Note: A process that fails pipe creation could be created and unmonitored.
    StartHangDetection(pid);

    return DCGM_ST_OK;
}


void DcgmChildProcessManager::AddProcessInfo(ChildProcessHandle_t handle, ProcessInfoPtr processInfo)
{
    // The following creates a temporary map to allocate and extract a node that is used
    // to insert into m_processes. This ensures that the mutex is not held during map
    // node allocation.
    auto newNode = [&] {
        ProcessInfoMap temp;
        auto [it, success] = temp.emplace(std::move(handle), std::move(processInfo));
        static_cast<void>(success); // We know it was successful. Suppress unused variable warnings
        return temp.extract(it);
    }();
    {
        std::lock_guard<std::mutex> lg(m_processesMutex);
        m_processes.insert(std::move(newNode));
    }
}

dcgmReturn_t DcgmChildProcessManager::Stop(ChildProcessHandle_t handle, bool force)
{
    auto processInfo = GetProcessInfo(handle);
    if (!processInfo)
    {
        log_error("Invalid handle provided: {}", handle);
        return DCGM_ST_BADPARAM;
    }

    auto const pid = processInfo->hangDetectPid;
    processInfo->process->Stop(force);
    if (processInfo->process->IsAlive())
    {
        if (force)
        {
            log_error("Process {} has not terminated yet after SIGKILL.", pid);
        }
        else
        {
            log_info("Process {} has not terminated yet after SIGTERM.", pid);
        }
    }

    if (pid != 0)
    {
        StopHangDetection(pid);
    }
    return DCGM_ST_OK;
}


dcgmReturn_t DcgmChildProcessManager::GetStatus(ChildProcessHandle_t handle, dcgmChildProcessStatus_t &status)
{
    auto processInfo = GetProcessInfo(handle);
    if (!processInfo)
    {
        log_error("Invalid handle provided: {}", handle);
        return DCGM_ST_BADPARAM;
    }
    if (status.version != dcgmChildProcessStatus_version1)
    {
        log_error("Invalid status version provided: {}, expected: {}", status.version, dcgmChildProcessStatus_version1);
        return DCGM_ST_VER_MISMATCH;
    }
    memset(&status, 0, sizeof(dcgmChildProcessStatus_v1));
    status.version = dcgmChildProcessStatus_version1;

    if (processInfo->process->IsAlive())
    {
        status.running = true;
    }
    else
    {
        status.running = false;
        if (!processInfo->process->GetExitCode().has_value())
        {
            // This is unexpected. This value should be available once the process has exited
            log_error("Process {} exit code not available.", processInfo->process->GetPid().value());
            return DCGM_ST_GENERIC_ERROR;
        }
        status.exitCode = processInfo->process->GetExitCode().value();
        if (!processInfo->process->ReceivedSignal().has_value())
        {
            status.receivedSignal       = false;
            status.receivedSignalNumber = 0;
        }
        else
        {
            status.receivedSignal       = true;
            status.receivedSignalNumber = *processInfo->process->ReceivedSignal();
        }
    }
    return DCGM_ST_OK;
}


dcgmReturn_t DcgmChildProcessManager::Wait(ChildProcessHandle_t handle, int timeoutSec)
{
    auto processInfo = GetProcessInfo(handle);
    if (!processInfo)
    {
        log_error("Invalid handle provided: {}", handle);
        return DCGM_ST_BADPARAM;
    }

    if (timeoutSec == -1)
    {
        processInfo->process->Wait();
    }
    else
    {
        processInfo->process->Wait(std::chrono::seconds(timeoutSec));
    }
    return DCGM_ST_OK;
}


dcgmReturn_t DcgmChildProcessManager::Destroy(ChildProcessHandle_t handle, int sigTermTimeoutSec)
{
    auto processInfo = ExtractProcessInfo(handle);
    if (!processInfo)
    {
        return DCGM_ST_BADPARAM;
    }
    auto const pid = processInfo->hangDetectPid;
    processInfo->process->Kill(sigTermTimeoutSec);
    bool const isAlive = processInfo->process->IsAlive();
    if (isAlive)
    {
        log_error("Process {} did not terminate in time after SIGKILL. Destroying ChildProcess instance anyway.", pid);
        return DCGM_ST_CHILD_NOT_KILLED;
    }
    if (pid != 0)
    {
        StopHangDetection(pid);
    }
    return DCGM_ST_OK;
}


dcgmReturn_t DcgmChildProcessManager::GetStdErrHandle(ChildProcessHandle_t handle, int &fd)
{
    auto processInfo = GetProcessInfo(handle);
    if (!processInfo)
    {
        log_error("Invalid handle provided: {}", handle);
        return DCGM_ST_BADPARAM;
    }
    fd = dup(processInfo->stdErrPipe.readFd.Get());
    if (fd < 0)
    {
        log_error("Failed to duplicate stderr file descriptor: {}", strerror(errno));
        return DCGM_ST_FILE_IO_ERROR;
    }
    return DCGM_ST_OK;
}


dcgmReturn_t DcgmChildProcessManager::GetStdOutHandle(ChildProcessHandle_t handle, int &fd)
{
    auto processInfo = GetProcessInfo(handle);
    if (!processInfo)
    {
        log_error("Invalid handle provided: {}", handle);
        return DCGM_ST_BADPARAM;
    }
    fd = dup(processInfo->stdOutPipe.readFd.Get());
    if (fd < 0)
    {
        log_error("Failed to duplicate stdout file descriptor: {}", strerror(errno));
        return DCGM_ST_FILE_IO_ERROR;
    }
    return DCGM_ST_OK;
}


dcgmReturn_t DcgmChildProcessManager::GetDataChannelHandle(ChildProcessHandle_t handle, int &fd)
{
    auto processInfo = GetProcessInfo(handle);
    if (!processInfo)
    {
        log_error("Invalid handle provided: {}", handle);
        return DCGM_ST_BADPARAM;
    }

    // Check if the process has a data channel
    auto dataChannel = processInfo->process->GetFdChannel();
    if (!dataChannel.has_value())
    {
        log_error("Child process does not have a data channel");
        return DCGM_ST_BADPARAM;
    }
    fd = dup(processInfo->dataChannelPipe.readFd.Get());
    if (fd < 0)
    {
        log_error("Failed to duplicate data channel file descriptor: {}", strerror(errno));
        return DCGM_ST_FILE_IO_ERROR;
    }
    return DCGM_ST_OK;
}

ChildProcessHandle_t DcgmChildProcessManager::GetNextHandle()
{
    ChildProcessHandle_t invalidHandle = INVALID_CHILD_PROCESS_HANDLE;
    // This will happen in the unlikely event that 2^32 processes are spawned
    // at which point we will start over from 1
    m_nextHandle.compare_exchange_strong(invalidHandle, 1);

    return m_nextHandle.fetch_add(1);
}

DcgmChildProcessManager::ProcessInfoGuard DcgmChildProcessManager::GetProcessInfo(ChildProcessHandle_t handle)
{
    if (handle == INVALID_CHILD_PROCESS_HANDLE)
    {
        return {};
    }

    std::unique_lock<std::mutex> resetLock(m_resetMutex);
    if (m_resetPendingOrRunning)
    {
        return {};
    }

    /*
     * Keep m_resetMutex held through the active-count increment and map lookup. This makes "entered before reset"
     * atomic: Reset cannot mark pending and extract the map between the reset check and retaining ProcessInfo.
     * Lock order is m_resetMutex -> m_processesMutex, and this nested section must remain a short map lookup only.
     */
    ++m_activeOperations;
    {
        std::lock_guard<std::mutex> processMapLock(m_processesMutex);
        auto it = m_processes.find(handle);
        if (it != m_processes.end())
        {
            return ProcessInfoGuard(ActiveOperationGuard(*this, false), it->second);
        }
    }

    --m_activeOperations;
    m_resetCv.notify_all();
    return {};
}

DcgmChildProcessManager::ProcessInfoGuard DcgmChildProcessManager::ExtractProcessInfo(ChildProcessHandle_t handle)
{
    if (handle == INVALID_CHILD_PROCESS_HANDLE)
    {
        return {};
    }

    std::unique_lock<std::mutex> resetLock(m_resetMutex);
    if (m_resetPendingOrRunning)
    {
        return {};
    }

    /*
     * Same ordering as GetProcessInfo(): enter the reset gate first, then extract from the process map. Extraction
     * makes Destroy winner-takes-handle with Reset while still keeping teardown outside both manager-level locks.
     */
    ++m_activeOperations;
    {
        std::lock_guard<std::mutex> processMapLock(m_processesMutex);
        auto const it = m_processes.find(handle);
        if (it != m_processes.end())
        {
            auto node = m_processes.extract(handle);
            return ProcessInfoGuard(ActiveOperationGuard(*this, false), node.mapped());
        }
    }

    --m_activeOperations;
    m_resetCv.notify_all();
    return {};
}

/**
 * Helper class to stop hang detection on exit from scope (in case of exception).
 */
class StopHangDetectGuard
{
public:
    StopHangDetectGuard(DcgmChildProcessManager &manager, pid_t const pid)
        : m_manager(manager)
        , m_pid(pid)
    {
        if (m_pid == 0)
        {
            log_verbose("Specified process with unexpected pid 0");
        }
    }
    ~StopHangDetectGuard()
    {
        if (m_pid != 0)
        {
            m_manager.StopHangDetection(m_pid);
        }
    }

private:
    DcgmChildProcessManager &m_manager; // caller must ensure manager remains valid
    pid_t m_pid = 0;
};

dcgmReturn_t DcgmChildProcessManager::Reset()
{
    log_debug("Resetting ChildProcessManager - destroying all child processes");

    {
        std::unique_lock<std::mutex> resetLock(m_resetMutex);
        if (m_resetPendingOrRunning)
        {
            log_debug("Reset rejected because ChildProcessManager reset is already pending or running");
            return DCGM_ST_IN_USE;
        }
        m_resetPendingOrRunning = true;
    }

    auto const cleanupResult = CleanupProcesses(3);

    /*
     * IoContext owns a process-level SubreaperGuard that save/restores PR_SET_CHILD_SUBREAPER,
     * so only one IoContext may exist at a time. The old context must be destroyed before the
     * new one is constructed; we cannot pre-allocate to make reinit exception-safe. Instead,
     * always release the reset gate (clear m_resetPendingOrRunning and notify waiters) even if
     * IoContext construction throws, so Reset() cannot wedge the manager.
     */
    m_ioContext.reset();
    try
    {
        m_ioContext = m_ioContextFactory();
    }
    catch (std::exception const &e)
    {
        log_error("Failed to reinitialize IoContext during ChildProcessManager reset: {}", e.what());
        {
            std::lock_guard<std::mutex> resetLock(m_resetMutex);
            m_resetPendingOrRunning = false;
            m_resetCv.notify_all();
        }
        return DCGM_ST_GENERIC_ERROR;
    }
    catch (...)
    {
        log_error("Failed to reinitialize IoContext during ChildProcessManager reset: unknown exception");
        {
            std::lock_guard<std::mutex> resetLock(m_resetMutex);
            m_resetPendingOrRunning = false;
            m_resetCv.notify_all();
        }
        return DCGM_ST_GENERIC_ERROR;
    }

    {
        std::lock_guard<std::mutex> resetLock(m_resetMutex);
        m_resetPendingOrRunning = false;
        m_resetCv.notify_all();
    }

    log_debug("ChildProcessManager reset completed. Destroyed {} processes", cleanupResult.processCount);
    return cleanupResult.returnCode;
}

DcgmChildProcessManager::ProcessCleanupResult DcgmChildProcessManager::CleanupProcesses(int sigTermTimeoutSec)
{
    dcgmReturn_t worstResult = DCGM_ST_OK;

    /*
     * Do not wait for all active operations here. An active Wait(-1) may be blocked until cleanup kills the process.
     * Spawns are different: they are creating against the current IoContext, so they must finish before cleanup can
     * invalidate handles and Reset() can replace m_ioContext.
     */
    {
        std::unique_lock<std::mutex> resetLock(m_resetMutex);
        while (m_activeSpawns != 0)
        {
            m_resetCv.wait_for(resetLock, std::chrono::milliseconds(100), [this] { return m_activeSpawns == 0; });
        }
    }

    ProcessInfoMap processesToDestroy;
    {
        std::lock_guard<std::mutex> lock(m_processesMutex);
        std::swap(processesToDestroy, m_processes);
        m_nextHandle.store(INVALID_CHILD_PROCESS_HANDLE);
    }

    for (auto &[handle, processInfo] : processesToDestroy)
    {
        try
        {
            StopHangDetectGuard hangDetectionGuard(*this, processInfo->hangDetectPid);
            processInfo->process->Kill(sigTermTimeoutSec);
            if (processInfo->process->IsAlive())
            {
                worstResult = DCGM_ST_CHILD_NOT_KILLED;
            }
        }
        catch (std::exception const &e)
        {
            log_error("Exception while tearing down child process handle {}: {}", handle, e.what());
            worstResult = DCGM_ST_CHILD_NOT_KILLED;
        }
        catch (...)
        {
            log_error("Unknown exception while tearing down child process handle {}", handle);
            worstResult = DCGM_ST_CHILD_NOT_KILLED;
        }
    }

    {
        std::unique_lock<std::mutex> resetLock(m_resetMutex);
        while (m_activeOperations != 0)
        {
            m_resetCv.wait_for(resetLock, std::chrono::milliseconds(100), [this] { return m_activeOperations == 0; });
        }
    }

    for (auto &entry : processesToDestroy)
    {
        auto &processInfo = entry.second;
        processInfo->stdErrPipe.thread.request_stop();
        processInfo->stdOutPipe.thread.request_stop();
        processInfo->dataChannelPipe.thread.request_stop();
    }

    auto const processCount = processesToDestroy.size();
    processesToDestroy.clear();
    return { .processCount = processCount, .returnCode = worstResult };
}

DcgmChildProcessManager::~DcgmChildProcessManager()
{
    /*
     * Enter the reset gate so no new Spawn/accessor can start, then clean up processes while retaining
     * ProcessInfo state for any already-entered operations. Without the gate and retained state, a thread
     * holding a guard at shutdown could dereference state we are about to destroy.
     *
     * If a Reset() is currently in flight we must wait for it to finish before claiming the gate.
     * Reset() destroys and rebuilds m_ioContext, and reacquires m_resetMutex at the very end to
     * clear m_resetPendingOrRunning. If the destructor ran concurrently with that tail, the dtor
     * could destroy m_ioContext and m_resetMutex while Reset() was still using them.
     *
     * Then claim the gate ourselves. Cleanup waits for active spawns before invalidating handles,
     * kills the extracted processes so an active Wait(-1) can finish, and only then waits for all
     * active operations to release their ProcessInfoGuard before destroying process state.
     */
    {
        std::unique_lock<std::mutex> resetLock(m_resetMutex);
        while (m_resetPendingOrRunning)
        {
            m_resetCv.wait_for(resetLock, std::chrono::milliseconds(100), [this] { return !m_resetPendingOrRunning; });
        }
        m_resetPendingOrRunning = true;
    }

    static_cast<void>(CleanupProcesses(1));
}

/*************************************************************************/

void DcgmChildProcessManager::SetHangDetectMonitor(class HangDetectMonitor *monitor)
{
    if (m_monitor != monitor)
    {
        m_monitor = monitor;
        log_verbose("Hang detection monitor set");
    }
}

void DcgmChildProcessManager::StartHangDetection(pid_t const pid)
{
    if (!m_monitor)
    {
        log_debug("Not monitoring this process: hang detection is disabled");
        return;
    }

    m_monitor->AddMonitoredTask(pid);
    log_verbose("Started hang detection for process {}", pid);
}

void DcgmChildProcessManager::StopHangDetection(pid_t const pid)
{
    if (!m_monitor)
    {
        log_verbose("Unable to stop monitoring this process: no monitor set");
        return;
    }

    m_monitor->RemoveMonitoredTask(pid);
    log_verbose("Stopped hang detection for process {}", pid);
}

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

#include "MockChildProcess.hpp"

#include <DcgmLogging.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>

// The "implicit target" static helpers below (SimulateExit, WriteTo*, GetSpawnParams,
// GetWaitTimeout) act on s_instances.back(), i.e. the most recently constructed live
// MockChildProcess. That is unambiguous only when exactly one instance is alive — which
// is the invariant every current test follows (Spawn → set up that mock → exercise).
// The asserts below trip in debug builds if a future test violates that invariant, so
// the silent "targets the wrong mock" failure mode surfaces loudly instead. In release
// builds the calls fall back to the back() heuristic, preserving existing behavior.

// Static member variable definitions.
std::mutex MockChildProcess::s_mockMutex;
std::optional<pid_t> MockChildProcess::s_pendingPid;
IoContext *MockChildProcess::s_lastCreateIoContext         = nullptr;
std::uint64_t MockChildProcess::s_lastCreateIoContextToken = 0;
std::vector<MockChildProcess *> MockChildProcess::s_instances;
MockChildProcess::Hook MockChildProcess::s_createHook;
MockChildProcess::Hook MockChildProcess::s_isAliveHook;
MockChildProcess::Hook MockChildProcess::s_waitHook;
MockChildProcess::Hook MockChildProcess::s_stopHook;
MockChildProcess::Hook MockChildProcess::s_killHook;
std::atomic_bool MockChildProcess::s_waitBlocksUntilExit { false };
std::atomic_int MockChildProcess::s_killCallCount { 0 };

MockChildProcess::MockChildProcess()
    : m_stdOut(std::make_unique<DcgmNs::Common::Subprocess::StdLines>())
    , m_stdErr(std::make_unique<DcgmNs::Common::Subprocess::StdLines>())
{
    // Initialize instance state and register under s_mockMutex. The instance is invisible to
    // other threads until it is in s_instances, so writing m_pid before registration is safe
    // without holding m_instanceMutex; the s_mockMutex release on scope exit publishes the
    // write to any subsequent observer that re-acquires s_mockMutex to look up s_instances.
    std::lock_guard<std::mutex> lg(s_mockMutex);
    if (s_pendingPid.has_value())
    {
        m_pid = *s_pendingPid;
    }
    s_instances.push_back(this);
}

MockChildProcess::~MockChildProcess()
{
    log_info("MockChildProcess destructor called");
    // Hold s_mockMutex while unregistering so any in-flight static helper that is iterating
    // s_instances or holding a pointer to this instance has either completed before this
    // unregistration runs, or will not observe this pointer at all.
    std::lock_guard<std::mutex> lg(s_mockMutex);
    auto const it = std::find(s_instances.begin(), s_instances.end(), this);
    if (it != s_instances.end())
    {
        s_instances.erase(it);
    }
}

void MockChildProcess::Create(IoContext &ioContext,
                              boost::filesystem::path const &executable,
                              std::optional<std::vector<std::string>> const &args,
                              std::optional<std::unordered_map<std::string, std::string>> const &env,
                              std::optional<std::string> const &userName,
                              std::optional<int> dataChannelFd,
                              DcgmNs::Common::Subprocess::ChildProcessEnvironmentMode,
                              std::optional<DcgmNs::Common::Subprocess::ChildProcessFds> const &allowedFds,
                              bool commandLineLoggingEnabled)
{
    Hook createHook;
    {
        std::lock_guard<std::mutex> lg(s_mockMutex);
        s_lastCreateIoContext = &ioContext;
        ++s_lastCreateIoContextToken;
        createHook = s_createHook;
    }

    {
        std::lock_guard<std::mutex> ilg(m_instanceMutex);
        m_spawnParams.executable = executable;

        if (args)
        {
            m_spawnParams.args = *args;
        }

        if (env)
        {
            m_spawnParams.env = *env;
        }

        if (userName)
        {
            m_spawnParams.userName = userName;
        }

        if (dataChannelFd)
        {
            m_spawnParams.dataChannelFd = dataChannelFd;
            m_framedDataChannels.insert_or_assign(*dataChannelFd,
                                                  std::make_unique<DcgmNs::Common::Subprocess::FramedChannel>());
        }
        m_spawnParams.allowedFds                = allowedFds;
        m_spawnParams.commandLineLoggingEnabled = commandLineLoggingEnabled;
    }

    // Fire the create hook outside of any instance lock so the test can block here without
    // deadlocking other accessors that need m_instanceMutex.
    if (createHook)
    {
        createHook();
    }
}

void MockChildProcess::Run()
{
    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    m_isAlive = true;
}

void MockChildProcess::Stop(bool force)
{
    Hook stopHook;
    {
        std::lock_guard<std::mutex> lg(s_mockMutex);
        stopHook = s_stopHook;
    }
    if (stopHook)
    {
        stopHook();
    }

    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    if (m_isAlive)
    {
        m_isAlive        = false;
        m_exitCode       = 1;
        m_receivedSignal = force ? SIGKILL : SIGTERM;
    }
}

void MockChildProcess::Kill(int)
{
    ++s_killCallCount;

    {
        std::lock_guard<std::mutex> ilg(m_instanceMutex);
        if (m_isAlive)
        {
            m_isAlive        = false;
            m_exitCode       = 1;
            m_receivedSignal = SIGKILL;
        }
    }

    Hook killHook;
    {
        std::lock_guard<std::mutex> lg(s_mockMutex);
        killHook = s_killHook;
    }
    if (killHook)
    {
        killHook();
    }
}

void MockChildProcess::GetStdErrBuffer(fmt::memory_buffer &errorStrings, bool)
{
    // m_stdErr is set in the constructor and never reassigned; StdLines has its own
    // synchronization, so no instance lock is required here.
    while (!m_stdErr->IsEmpty())
    {
        auto line = m_stdErr->Read();
        if (line)
        {
            fmt::format_to(std::back_inserter(errorStrings), "{}\n", *line);
        }
        else
        {
            break;
        }
    }
}

void MockChildProcess::GetStdOutBuffer(fmt::memory_buffer &outStrings, bool)
{
    while (!m_stdOut->IsEmpty())
    {
        auto line = m_stdOut->Read();
        if (line)
        {
            fmt::format_to(std::back_inserter(outStrings), "{}\n", *line);
        }
        else
        {
            break;
        }
    }
}

DcgmNs::Common::Subprocess::StdLines &MockChildProcess::StdOut()
{
    return *m_stdOut;
}

DcgmNs::Common::Subprocess::StdLines &MockChildProcess::StdErr()
{
    return *m_stdErr;
}

std::optional<std::reference_wrapper<DcgmNs::Common::Subprocess::FramedChannel>> MockChildProcess::GetFdChannel()
{
    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    if (m_spawnParams.dataChannelFd.has_value())
    {
        return GetFdChannel(*m_spawnParams.dataChannelFd);
    }
    return std::nullopt;
}

void MockChildProcess::AddFramedChannel(int fd)
{
    m_framedDataChannels.insert_or_assign(fd, std::make_unique<DcgmNs::Common::Subprocess::FramedChannel>());
}

std::optional<std::reference_wrapper<DcgmNs::Common::Subprocess::FramedChannel>> MockChildProcess::GetFdChannel(int fd)
{
    auto it = m_framedDataChannels.find(fd);
    if (it == m_framedDataChannels.end())
    {
        return std::nullopt;
    }
    return std::reference_wrapper<DcgmNs::Common::Subprocess::FramedChannel>(*it->second);
}

std::expected<void, DcgmNs::Common::Subprocess::ChannelTimeoutError> MockChildProcess::OnChannelTimeout(
    int fd,
    std::chrono::milliseconds duration,
    std::function<void()> handler)
{
    if (duration <= std::chrono::milliseconds { 0 })
    {
        return std::unexpected(DcgmNs::Common::Subprocess::ChannelTimeoutError::InvalidDuration);
    }
    if (!m_framedDataChannels.contains(fd))
    {
        return std::unexpected(DcgmNs::Common::Subprocess::ChannelTimeoutError::NotRegistered);
    }
    m_channelTimeouts.insert_or_assign(fd,
                                       ChannelTimeoutRegistration {
                                           .duration = duration,
                                           .handler  = std::move(handler),
                                       });
    return {};
}

std::optional<pid_t> MockChildProcess::GetPid() const
{
    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    return m_pid;
}

bool MockChildProcess::IsAlive() const
{
    Hook isAliveHook;
    {
        std::lock_guard<std::mutex> lg(s_mockMutex);
        isAliveHook = s_isAliveHook;
    }
    // Fire the hook outside any instance lock; tests block here to coordinate with concurrent
    // Reset/Stop/Kill paths.
    if (isAliveHook)
    {
        isAliveHook();
    }
    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    return m_isAlive;
}

bool MockChildProcess::FailedToLaunch() const
{
    return false;
}

std::optional<int> MockChildProcess::GetExitCode() const
{
    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    return m_exitCode;
}

std::optional<int> MockChildProcess::ReceivedSignal() const
{
    std::lock_guard<std::mutex> ilg(m_instanceMutex);
    return m_receivedSignal;
}

void MockChildProcess::Wait(std::optional<std::chrono::milliseconds> timeout)
{
    Hook waitHook;
    {
        std::lock_guard<std::mutex> lg(s_mockMutex);
        waitHook = s_waitHook;
    }
    if (waitHook)
    {
        waitHook();
    }

    if (timeout.has_value())
    {
        std::lock_guard<std::mutex> ilg(m_instanceMutex);
        m_waitTimeout = *timeout;
    }
    else if (s_waitBlocksUntilExit.load(std::memory_order_relaxed))
    {
        // Poll under the instance lock so we observe the m_isAlive write that Stop()/Kill()
        // make under the same lock. Sleep without holding the lock to let exit happen.
        while (true)
        {
            {
                std::lock_guard<std::mutex> ilg(m_instanceMutex);
                if (!m_isAlive)
                {
                    return;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void MockChildProcess::SetPid(pid_t pid)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_pendingPid = pid;
}

void MockChildProcess::SimulateExit(int exitCode, std::optional<int> signal)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1 && "MockChildProcess::SimulateExit requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return;
    }
    auto *inst = s_instances.back();
    std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
    inst->m_isAlive  = false;
    inst->m_exitCode = exitCode;
    if (signal.has_value())
    {
        inst->m_receivedSignal = *signal;
    }
}

void MockChildProcess::WriteToStdout(std::string const &line)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1 && "MockChildProcess::WriteToStdout requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return;
    }
    auto *inst = s_instances.back();
    // m_stdOut is set in the constructor and not reassigned; StdLines is internally
    // synchronized, so no instance lock is required for the Write itself.
    inst->m_stdOut->Write(line);
}

void MockChildProcess::WriteToStderr(std::string const &line)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1 && "MockChildProcess::WriteToStderr requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return;
    }
    auto *inst = s_instances.back();
    inst->m_stdErr->Write(line);
}

void MockChildProcess::WriteToDataChannel(std::string const &data)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1 && "MockChildProcess::WriteToDataChannel requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return;
    }
    auto *inst = s_instances.back();
    std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
    if (inst->m_spawnParams.dataChannelFd.has_value())
    {
        auto const it = inst->m_framedDataChannels.find(*inst->m_spawnParams.dataChannelFd);
        if (it == inst->m_framedDataChannels.end())
        {
            return;
        }
        // Prefix the data with a 4 byte length to form a single frame.
        std::uint32_t length = data.length();
        it->second->Write({ reinterpret_cast<std::byte const *>(&length), sizeof(length) });
        it->second->Write({ reinterpret_cast<std::byte const *>(data.data()), data.length() });
    }
}

void MockChildProcess::CloseAllPipes()
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    for (auto *inst : s_instances)
    {
        std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
        if (inst->m_stdOut)
        {
            inst->m_stdOut->Close();
        }
        if (inst->m_stdErr)
        {
            inst->m_stdErr->Close();
        }
        for (auto &[_, channel] : inst->m_framedDataChannels)
        {
            channel->Close();
        }
    }
}

std::optional<std::chrono::milliseconds> MockChildProcess::GetChannelTimeoutDuration(int fd)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1
           && "MockChildProcess::GetChannelTimeoutDuration requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return std::nullopt;
    }
    auto *inst = s_instances.back();
    std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
    auto const it = inst->m_channelTimeouts.find(fd);
    if (it == inst->m_channelTimeouts.end())
    {
        return std::nullopt;
    }
    return it->second.duration;
}

bool MockChildProcess::TriggerChannelTimeout(int fd)
{
    std::function<void()> handler;
    {
        std::lock_guard<std::mutex> lg(s_mockMutex);
        assert(s_instances.size() == 1
               && "MockChildProcess::TriggerChannelTimeout requires exactly one live mock instance");
        if (s_instances.empty())
        {
            return false;
        }
        auto *inst = s_instances.back();
        std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
        auto const it = inst->m_channelTimeouts.find(fd);
        if (it == inst->m_channelTimeouts.end() || !it->second.handler)
        {
            return false;
        }
        handler = it->second.handler;
    }
    if (!handler)
    {
        return false;
    }
    handler();
    return true;
}

MockChildProcess::SpawnParams MockChildProcess::GetSpawnParams()
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1 && "MockChildProcess::GetSpawnParams requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return SpawnParams {};
    }
    auto *inst = s_instances.back();
    std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
    return inst->m_spawnParams;
}

std::optional<std::chrono::milliseconds> MockChildProcess::GetWaitTimeout()
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    assert(s_instances.size() == 1 && "MockChildProcess::GetWaitTimeout requires exactly one live mock instance");
    if (s_instances.empty())
    {
        return std::nullopt;
    }
    auto *inst = s_instances.back();
    std::lock_guard<std::mutex> ilg(inst->m_instanceMutex);
    return inst->m_waitTimeout;
}

IoContext *MockChildProcess::GetLastCreateIoContext()
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    return s_lastCreateIoContext;
}

std::uint64_t MockChildProcess::GetLastCreateIoContextToken()
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    return s_lastCreateIoContextToken;
}

void MockChildProcess::SetCreateHook(Hook hook)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_createHook = std::move(hook);
}

void MockChildProcess::SetIsAliveHook(Hook hook)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_isAliveHook = std::move(hook);
}

void MockChildProcess::SetWaitHook(Hook hook)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_waitHook = std::move(hook);
}

void MockChildProcess::SetStopHook(Hook hook)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_stopHook = std::move(hook);
}

void MockChildProcess::SetKillHook(Hook hook)
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_killHook = std::move(hook);
}

void MockChildProcess::SetWaitBlocksUntilExit(bool enabled)
{
    s_waitBlocksUntilExit.store(enabled, std::memory_order_relaxed);
}

int MockChildProcess::GetKillCallCount()
{
    return s_killCallCount.load(std::memory_order_relaxed);
}

void MockChildProcess::Reset()
{
    std::lock_guard<std::mutex> lg(s_mockMutex);
    s_pendingPid               = std::nullopt;
    s_lastCreateIoContext      = nullptr;
    s_lastCreateIoContextToken = 0;
    s_createHook               = nullptr;
    s_isAliveHook              = nullptr;
    s_waitHook                 = nullptr;
    s_stopHook                 = nullptr;
    s_killHook                 = nullptr;
    s_waitBlocksUntilExit.store(false, std::memory_order_relaxed);
    s_killCallCount.store(0, std::memory_order_relaxed);
}

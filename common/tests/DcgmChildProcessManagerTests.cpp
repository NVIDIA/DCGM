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

#include "MockChildProcess.hpp"
#include "MockFileSystemOperator.h"
#include <DcgmChildProcessManager.hpp>
#include <DcgmStringHelpers.h>
#include <Defer.hpp>
#include <HangDetect.h>
#include <HangDetectMonitor.h>
#include <MockFileHandle.h>
#include <TempFile.hpp>

#include <atomic>
#include <catch2/catch_all.hpp>
#include <chrono>
#include <fmt/format.h>
#include <functional>
#include <future>
#include <latch>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

static ChildProcessFactory ChildProcessManagerMockChildProcessFactory = []() {
    return std::make_unique<MockChildProcess>();
};

using namespace std::chrono_literals;

/*
 * RAII helper for sections that park a MockChildProcess hook on a release promise and launch the
 * blocked operation on std::async. std::async's future destructor blocks until the task finishes;
 * if a REQUIRE/CHECK fires between the hook setup and the manual release, the task stays parked in
 * the hook forever and the test binary hangs.
 *
 * Declare a PromiseReleaseGuard *after* the std::async future(s) so the guard is destroyed first
 * (LIFO). The destructor releases the promise — letting the parked hook return — and only then
 * does the future destructor join. Tests call Release() in the happy path; the destructor is the
 * backstop for early-exit paths and is idempotent.
 */
class PromiseReleaseGuard
{
public:
    explicit PromiseReleaseGuard(std::promise<void> &p) noexcept
        : m_promise(&p)
    {}
    PromiseReleaseGuard(PromiseReleaseGuard const &)            = delete;
    PromiseReleaseGuard &operator=(PromiseReleaseGuard const &) = delete;
    ~PromiseReleaseGuard()
    {
        if (!m_released)
        {
            try
            {
                m_promise->set_value();
            }
            catch (std::future_error const &)
            {
                // Already satisfied — nothing to do.
            }
        }
    }

    void Release()
    {
        m_promise->set_value();
        m_released = true;
    }

private:
    std::promise<void> *m_promise;
    bool m_released = false;
};

static bool ValidateParams(dcgmChildProcessParams_t const &params, MockChildProcess::SpawnParams const &spawnParams)
{
    if (params.executable == nullptr)
    {
        log_error("Executable is null");
        return false;
    }

    if (spawnParams.executable != params.executable)
    {
        log_error("Executable mismatch: {} != {}", spawnParams.executable.string(), params.executable);
        return false;
    }

    for (size_t i = 0; i < params.numArgs; i++)
    {
        if (spawnParams.args[i] != params.args[i])
        {
            log_error("Argument mismatch: {} != {}", spawnParams.args[i], params.args[i]);
            return false;
        }
    }

    for (size_t i = 0; i < params.numEnv; i++)
    {
        auto keyValue = DcgmNs::Split(params.env[i], '=');
        auto it       = spawnParams.env.find(std::string(keyValue[0]));
        if (it == spawnParams.env.end())
        {
            log_error("Environment variable mismatch: {} not found", params.env[i]);
            return false;
        }
        if (it->second != keyValue[1])
        {
            log_error("Environment variable mismatch: {} != {}", it->second, keyValue[1]);
            return false;
        }
    }

    if (params.userName)
    {
        if (spawnParams.userName.value_or("") != params.userName)
        {
            log_error("User name mismatch: {} != {}", spawnParams.userName.value_or(""), params.userName);
            return false;
        }
    }

    if (params.dataChannelFd > 2)
    {
        if (spawnParams.dataChannelFd.value_or(-1) != params.dataChannelFd)
        {
            log_error("Data channel file descriptor mismatch: {} != {}",
                      spawnParams.dataChannelFd.value_or(-1),
                      params.dataChannelFd);
            return false;
        }
    }

    return true;
}

SCENARIO("DcgmChildProcessManager: Spawn accepts an immediately exiting process")
{
    GIVEN("the real child-process implementation and an immediately exiting executable")
    {
        DcgmChildProcessManager manager;
        dcgmChildProcessParams_t params {};
        params.version              = dcgmChildProcessParams_version1;
        params.executable           = "/bin/true";
        params.dataChannelFd        = -1;
        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;

        WHEN("the process is spawned and reaped")
        {
            REQUIRE(manager.Spawn(params, handle, pid) == DCGM_ST_OK);
            REQUIRE(manager.Wait(handle) == DCGM_ST_OK);

            dcgmChildProcessStatus_t status {};
            status.version = dcgmChildProcessStatus_version;
            REQUIRE(manager.GetStatus(handle, status) == DCGM_ST_OK);

            THEN("spawn identity and successful exit are reported")
            {
                CHECK(handle != INVALID_CHILD_PROCESS_HANDLE);
                CHECK(pid > 0);
                CHECK_FALSE(status.running);
                CHECK(status.exitCode == 0);
                CHECK(manager.Destroy(handle) == DCGM_ST_OK);
            }
        }
    }
}

TEST_CASE("ChildProcessManager")
{
    // Create manager with our mock factory
    DcgmChildProcessManager manager(ChildProcessManagerMockChildProcessFactory);

    dcgmChildProcessParams_t params;
    params.version       = dcgmChildProcessParams_version1;
    params.executable    = "/random/executable/that/does/not/exist";
    char const *args[]   = { "0.01" };
    params.args          = args;
    params.numArgs       = 1;
    params.env           = nullptr;
    params.numEnv        = 0;
    params.dataChannelFd = -1;
    params.userName      = nullptr;
    MockChildProcess::Reset();

    auto logFile = TempFile::Random("", "dcgm-child-process-log-");
    auto logPath = logFile.Path().string();
    DcgmLoggingInit(logPath.c_str(), DcgmLoggingSeverityVerbose, DcgmLoggingSeverityVerbose);
    RouteLogToBaseLogger(SYSLOG_LOGGER);

    SECTION("Invalid handle")
    {
        log_info("Invalid handle");
        // Use a random handle that is not valid
        ChildProcessHandle_t handle = 342;
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        REQUIRE(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
        REQUIRE(DCGM_ST_BADPARAM == manager.Wait(handle));
        REQUIRE(DCGM_ST_BADPARAM == manager.Destroy(handle));
        REQUIRE(DCGM_ST_BADPARAM == manager.Stop(handle));
        int fd = -1;
        REQUIRE(DCGM_ST_BADPARAM == manager.GetStdErrHandle(handle, fd));
        REQUIRE(DCGM_ST_BADPARAM == manager.GetStdOutHandle(handle, fd));
        REQUIRE(DCGM_ST_BADPARAM == manager.GetDataChannelHandle(handle, fd));
    }

    SECTION("Spawn")
    {
        SECTION("Spawn with only executable")
        {
            log_info("Spawn with only executable");
            int expectedPid = 1234;
            MockChildProcess::SetPid(expectedPid);
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            params.numArgs              = 0;
            params.args                 = nullptr;
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();
            CHECK(handle != INVALID_CHILD_PROCESS_HANDLE);
            CHECK(pid == expectedPid);
            auto spawnParams = MockChildProcess::GetSpawnParams();
            CHECK(ValidateParams(params, spawnParams));
        }
        SECTION("Spawn with all params")
        {
            log_info("Spawn with all params");
            int expectedPid      = 1234;
            char const *env[]    = { "TEST_ENV=test", "testenv2=test2" };
            params.env           = env;
            params.numEnv        = 2;
            char const *args[]   = { "arg1", "arg2", "arg3" };
            params.args          = args;
            params.numArgs       = 3;
            params.userName      = "testuser";
            params.dataChannelFd = 3;
            MockChildProcess::SetPid(expectedPid);
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();
            CHECK(handle != INVALID_CHILD_PROCESS_HANDLE);
            CHECK(pid == expectedPid);
            auto spawnParams = MockChildProcess::GetSpawnParams();
            CHECK(ValidateParams(params, spawnParams));
        }
        SECTION("Spawn generates new handle for each call")
        {
            log_info("Spawn generates new handle for each call");
            ChildProcessHandle_t handle[10] = { INVALID_CHILD_PROCESS_HANDLE },
                                 lastHandle = INVALID_CHILD_PROCESS_HANDLE;
            int expectedPid = 1234, pid = 0;
            for (int i = 0; i < 10; i++)
            {
                MockChildProcess::SetPid(expectedPid++);
                REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle[i], pid));
                CHECK(handle[i] == lastHandle + 1);
                lastHandle = handle[i];
                MockChildProcess::CloseAllPipes();
            }
        }
        SECTION("Spawn returns error when a PID is not available(Run failed)")
        {
            log_info("Spawn returns error when a PID is not available(Run failed)");
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            REQUIRE(DCGM_ST_CHILD_SPAWN_FAILED == manager.Spawn(params, handle, pid));
            CHECK(handle == INVALID_CHILD_PROCESS_HANDLE);
            CHECK(pid == 0);
        }
        SECTION("Spawn returns error when env variable format does not follow key=value format")
        {
            log_info("Spawn returns error when env variable format does not follow key=value format");
            char const *env[]           = { "INVALID_ENV" };
            params.env                  = env;
            params.numEnv               = 1;
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            int expectedPid             = 1234;
            MockChildProcess::SetPid(expectedPid);
            REQUIRE(DCGM_ST_BADPARAM == manager.Spawn(params, handle, pid));
            CHECK(handle == INVALID_CHILD_PROCESS_HANDLE);
            CHECK(pid == 0);
        }
    }

    SECTION("GetStatus")
    {
        log_info("GetStatus");
        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int expectedPid             = 1234;
        MockChildProcess::SetPid(expectedPid);
        int pid = 0;
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
        REQUIRE(pid == expectedPid);

        dcgmChildProcessStatus_t status1;
        status1.version = dcgmChildProcessStatus_version;
        REQUIRE(DCGM_ST_OK == manager.GetStatus(handle, status1));
        CHECK(status1.running == 1);
        // The remaining fields are not set until the process exits
        CHECK(status1.exitCode == 0);
        CHECK(status1.receivedSignal == 0);
        CHECK(status1.receivedSignalNumber == 0);

        SECTION("Simulate normal process exit with exit code 0")
        {
            // Simulate the process exiting
            MockChildProcess::SimulateExit(0);

            // Get the status of the process
            dcgmChildProcessStatus_t status2;
            status2.version = dcgmChildProcessStatus_version;
            REQUIRE(DCGM_ST_OK == manager.GetStatus(handle, status2));
            CHECK(status2.running == 0);
            CHECK(status2.exitCode == 0);
            CHECK(status2.receivedSignal == 0);
            CHECK(status2.receivedSignalNumber == 0);
        }
        SECTION("Simulate process exit with a signal")
        {
            // Simulate the process exiting with a signal
            MockChildProcess::SimulateExit(2, SIGKILL);

            // Get the status of the process
            dcgmChildProcessStatus_t status3;
            status3.version = dcgmChildProcessStatus_version;
            REQUIRE(DCGM_ST_OK == manager.GetStatus(handle, status3));
            CHECK(status3.running == 0);
            CHECK(status3.exitCode == 2);
            CHECK(status3.receivedSignal == 1);
            CHECK(status3.receivedSignalNumber == SIGKILL);
        }
    }
    SECTION("Wait forwards timeout to child process")
    {
        log_info("Wait forwards timeout to child process");
        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        int expectedPid             = 1234;
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
        REQUIRE(pid == expectedPid);

        SECTION("Wait with timeout = 0")
        {
            // Wait should just forward the timeout to the child process.
            REQUIRE(DCGM_ST_OK == manager.Wait(handle, 0));
            auto waitTimeout = MockChildProcess::GetWaitTimeout();
            CHECK(waitTimeout.has_value());
            CHECK(waitTimeout.value() == std::chrono::milliseconds(0));
        }
        SECTION("Wait with timeout > 0")
        {
            // Wait should just forward the timeout to the child process.
            std::chrono::seconds timeout(10);
            REQUIRE(DCGM_ST_OK == manager.Wait(handle, timeout.count()));
            auto waitTimeout = MockChildProcess::GetWaitTimeout();
            CHECK(waitTimeout.has_value());
            CHECK(waitTimeout.value() == timeout); // Timeout will be in milliseconds
        }
        SECTION("Wait with no timeout")
        {
            // Wait should just forward the timeout to the child process.
            REQUIRE(DCGM_ST_OK == manager.Wait(handle, -1));
            auto waitTimeout = MockChildProcess::GetWaitTimeout();
            CHECK(!waitTimeout.has_value());
        }
    }

    SECTION("Stop forwards force to child process")
    {
        SECTION("Force = false")
        {
            log_info("Stop, force = false");
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            int expectedPid             = 1234;
            MockChildProcess::SetPid(expectedPid);
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();
            REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
            REQUIRE(pid == expectedPid);
            REQUIRE(DCGM_ST_OK == manager.Stop(handle, false));

            // The mock process will exit with a SIGTERM when force is false
            dcgmChildProcessStatus_t status;
            status.version = dcgmChildProcessStatus_version;
            REQUIRE(DCGM_ST_OK == manager.GetStatus(handle, status));
            CHECK(!status.running);
            CHECK(status.receivedSignal == 1);
            CHECK(status.receivedSignalNumber == SIGTERM);
        }
        SECTION("Force = true")
        {
            log_info("Stop, force = true");
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            int expectedPid             = 1234;
            MockChildProcess::SetPid(expectedPid);
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();
            REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
            REQUIRE(pid == expectedPid);
            REQUIRE(DCGM_ST_OK == manager.Stop(handle, true));

            // The mock process will exit with a SIGKILL when force is true
            dcgmChildProcessStatus_t status;
            status.version = dcgmChildProcessStatus_version;
            REQUIRE(DCGM_ST_OK == manager.GetStatus(handle, status));
            CHECK(!status.running);
            CHECK(status.receivedSignal == 1);
            CHECK(status.receivedSignalNumber == SIGKILL);
        }
    }

    SECTION("Destroy")
    {
        log_info("Destroy");
        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        int expectedPid             = 1234;
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
        REQUIRE(pid == expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Destroy(handle));
        // Handle should no longer be valid
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version1;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
        CHECK(DCGM_ST_BADPARAM == manager.Wait(handle));
        CHECK(DCGM_ST_BADPARAM == manager.Stop(handle));
        int fd = -1;
        CHECK(DCGM_ST_BADPARAM == manager.GetStdErrHandle(handle, fd));
        CHECK(DCGM_ST_BADPARAM == manager.GetStdOutHandle(handle, fd));
        CHECK(DCGM_ST_BADPARAM == manager.GetDataChannelHandle(handle, fd));
        // coverity[leaked_handle] BADPARAM returns before dup, so fd remains invalid.
    }

    SECTION("GetDataChannelHandle returns error when child process does not have a data channel")
    {
        log_info("GetDataChannelHandle returns error when child process does not have a data channel");
        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        int expectedPid             = 1234;
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
        REQUIRE(pid == expectedPid);
        int fd = -1;
        REQUIRE(DCGM_ST_BADPARAM == manager.GetDataChannelHandle(handle, fd));
        // coverity[leaked_handle] An absent data channel returns before dup.
    }

    SECTION("Pipe Handles")
    {
        struct PipeTestParams
        {
            std::string name;
            dcgmReturn_t (DcgmChildProcessManager::*getHandleFunc)(ChildProcessHandle_t, int &);
            void (*writeFunc)(std::string const &);
        };

        auto pipeTestParams = GENERATE(
            PipeTestParams {
                "GetStdErrHandle", &DcgmChildProcessManager::GetStdErrHandle, &MockChildProcess::WriteToStderr },
            PipeTestParams {
                "GetStdOutHandle", &DcgmChildProcessManager::GetStdOutHandle, &MockChildProcess::WriteToStdout },
            PipeTestParams { "GetDataChannelHandle",
                             &DcgmChildProcessManager::GetDataChannelHandle,
                             &MockChildProcess::WriteToDataChannel });

        SECTION(pipeTestParams.name)
        {
            log_info("{}", pipeTestParams.name);
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            int expectedPid             = 1234;

            // For data channel, we need to specify a data channel fd in params
            if (pipeTestParams.name == "GetDataChannelHandle")
            {
                params.dataChannelFd = 3; // Use a valid fd > 2
            }

            MockChildProcess::SetPid(expectedPid);
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
            REQUIRE(pid == expectedPid);
            int pipeFd = -1;
            REQUIRE(DCGM_ST_OK == (manager.*pipeTestParams.getHandleFunc)(handle, pipeFd));
            CHECK(pipeFd >= 0);

            // The manager retains its own descriptor, so closing a client copy does not prevent another client from
            // retrieving a usable descriptor for the same pipe.
            close(pipeFd);
            pipeFd = -1;
            REQUIRE(DCGM_ST_OK == (manager.*pipeTestParams.getHandleFunc)(handle, pipeFd));
            CHECK(pipeFd >= 0);

            // Generate a buffer with 1kb of random data
            std::minstd_rand gen(std::random_device {}());
            std::uniform_int_distribution<char> dist(-128, 127);
            std::vector<char> writeBuffer(1024);
            std::vector<char> readBuffer;
            for (int i = 0; i < 1024; i++)
            {
                writeBuffer[i] = dist(gen);
            }

            SECTION("Write data all at once")
            {
                // Create a thread to write the buffer to the pipe
                std::thread writer([&]() {
                    (*pipeTestParams.writeFunc)(std::string(writeBuffer.begin(), writeBuffer.end()));
                    MockChildProcess::CloseAllPipes();
                });
                // Create another thread to read the buffer from the file descriptor
                std::thread reader([&]() {
                    char buffer[1024];
                    ssize_t bytesRead = 0;
                    while ((bytesRead = read(pipeFd, buffer, sizeof(buffer))) > 0)
                    {
                        readBuffer.insert(readBuffer.end(), buffer, buffer + bytesRead);
                    }
                });
                writer.join();
                reader.join();
                close(pipeFd);
                // Account for the new line added at the end of the writeBuffer
                if (pipeTestParams.name != "GetDataChannelHandle")
                {
                    writeBuffer.push_back('\n');
                }
                CHECK(readBuffer.size() == writeBuffer.size());
                CHECK(readBuffer == writeBuffer);
            }
            SECTION("Write data in chunks")
            {
                // Write buffer with newlines added after each chunk
                std::vector<char> writeBufferWithNewlines;
                // Create a thread to write the buffer to the pipe
                std::thread writer([&]() {
                    size_t dataChunkSize = 128;
                    for (size_t i = 0; i < writeBuffer.size(); i += dataChunkSize)
                    {
                        // Calculate proper chunk size for last chunk
                        size_t remainingBytes = writeBuffer.size() - i;
                        size_t chunkSize      = std::min(dataChunkSize, remainingBytes);

                        // Add a newline after each chunk for stdout and stderr
                        writeBufferWithNewlines.insert(writeBufferWithNewlines.end(),
                                                       writeBuffer.begin() + i,
                                                       writeBuffer.begin() + i + chunkSize);
                        if (pipeTestParams.name != "GetDataChannelHandle")
                        {
                            writeBufferWithNewlines.push_back('\n');
                        }
                        (*pipeTestParams.writeFunc)(
                            std::string(writeBuffer.begin() + i, writeBuffer.begin() + i + chunkSize));
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    MockChildProcess::CloseAllPipes();
                });
                // Create another thread to read the buffer from the file descriptor
                std::thread reader([&]() {
                    char buffer[1024];
                    ssize_t bytesRead = 0;
                    while ((bytesRead = read(pipeFd, buffer, sizeof(buffer))) > 0)
                    {
                        readBuffer.insert(readBuffer.end(), buffer, buffer + bytesRead);
                    }
                });
                writer.join();
                reader.join();
                close(pipeFd);
                CHECK(readBuffer.size() == writeBufferWithNewlines.size());
                CHECK(readBuffer == writeBufferWithNewlines);
            }

            // Reset dataChannelFd for other tests
            if (pipeTestParams.name == "GetDataChannelHandle")
            {
                params.dataChannelFd = -1;
            }
        }
    }
}

TEST_CASE("WriteToFd")
{
    std::vector<std::byte> buffer(255);
    for (int i = 0; i < 255; i++)
    {
        buffer[i] = static_cast<std::byte>(i);
    }

    SECTION("normal case")
    {
        MockFileHandle fileHandleMock;

        auto stopToken = std::stop_token();
        auto ret       = WriteToFd(buffer.data(), buffer.size(), fileHandleMock, stopToken);
        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(fileHandleMock.GetWriteBuffer() == buffer);
    }

    SECTION("EINTR")
    {
        MockFileHandle fileHandleMock;
        fileHandleMock.AddSizeToTriggerEINTR(8);
        fileHandleMock.AddSizeToTriggerEINTR(64);

        auto stopToken = std::stop_token();
        auto ret       = WriteToFd(buffer.data(), buffer.size(), fileHandleMock, stopToken);
        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(fileHandleMock.GetWriteBuffer() == buffer);
    }
}

TEST_CASE("DcgmChildProcessManager Reset")
{
    // Create manager with our mock factory
    DcgmChildProcessManager manager(ChildProcessManagerMockChildProcessFactory);

    dcgmChildProcessParams_t params;
    params.version       = dcgmChildProcessParams_version1;
    params.executable    = "/random/executable/that/does/not/exist";
    char const *args[]   = { "0.01" };
    params.args          = args;
    params.numArgs       = 1;
    params.env           = nullptr;
    params.numEnv        = 0;
    params.dataChannelFd = -1;
    params.userName      = nullptr;

    auto logFile = TempFile::Random("", "dcgm-child-process-reset-log-");
    auto logPath = logFile.Path().string();
    DcgmLoggingInit(logPath.c_str(), DcgmLoggingSeverityVerbose, DcgmLoggingSeverityVerbose);
    RouteLogToBaseLogger(SYSLOG_LOGGER);

    SECTION("Reset with no processes")
    {
        log_info("Reset with no processes");
        MockChildProcess::Reset();
        // Reset should succeed even with no processes
        REQUIRE(DCGM_ST_OK == manager.Reset());
    }

    SECTION("Reset with single process")
    {
        log_info("Reset with single process");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        int expectedPid             = 1234;
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
        REQUIRE(pid == expectedPid);

        // Reset should kill the process and clear all processes
        REQUIRE(DCGM_ST_OK == manager.Reset());

        // Process handle should no longer be valid after reset
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
        CHECK(DCGM_ST_BADPARAM == manager.Wait(handle));
        CHECK(DCGM_ST_BADPARAM == manager.Stop(handle));
        int fd = -1;
        CHECK(DCGM_ST_BADPARAM == manager.GetStdErrHandle(handle, fd));
        CHECK(DCGM_ST_BADPARAM == manager.GetStdOutHandle(handle, fd));
        CHECK(DCGM_ST_BADPARAM == manager.GetDataChannelHandle(handle, fd));
    }

    SECTION("Reset with multiple processes")
    {
        log_info("Reset with multiple processes");
        MockChildProcess::Reset();

        std::vector<ChildProcessHandle_t> handles(5);
        int expectedPid = 1000;

        // Spawn multiple processes
        for (size_t i = 0; i < handles.size(); i++)
        {
            int pid = 0;
            MockChildProcess::SetPid(expectedPid + static_cast<int>(i));
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handles[i], pid));
            MockChildProcess::CloseAllPipes();
            REQUIRE(handles[i] != INVALID_CHILD_PROCESS_HANDLE);
            REQUIRE(pid == expectedPid + static_cast<int>(i));
        }

        // Reset should kill all processes and return OK
        REQUIRE(DCGM_ST_OK == manager.Reset());

        // All process handles should no longer be valid
        for (auto handle : handles)
        {
            dcgmChildProcessStatus_t status;
            status.version = dcgmChildProcessStatus_version;
            CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
            CHECK(DCGM_ST_BADPARAM == manager.Wait(handle));
            CHECK(DCGM_ST_BADPARAM == manager.Stop(handle));
            int fd = -1;
            CHECK(DCGM_ST_BADPARAM == manager.GetStdErrHandle(handle, fd));
            CHECK(DCGM_ST_BADPARAM == manager.GetStdOutHandle(handle, fd));
            CHECK(DCGM_ST_BADPARAM == manager.GetDataChannelHandle(handle, fd));
        }
    }

    SECTION("Reset resets handle counter")
    {
        log_info("Reset resets handle counter");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle1 = INVALID_CHILD_PROCESS_HANDLE;
        int pid                      = 0;
        int expectedPid              = 1234;

        // Spawn a process - should get handle 1
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle1, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle1 != INVALID_CHILD_PROCESS_HANDLE);
        CHECK(handle1 == 1); // Should be 1 for fresh manager

        // Reset the manager - this invalidates handle1
        REQUIRE(DCGM_ST_OK == manager.Reset());

        // After reset, the old handle should be invalid (no processes exist)
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle1, status));

        // Spawn another process - should get handle 1 again (counter was reset)
        ChildProcessHandle_t handle2 = INVALID_CHILD_PROCESS_HANDLE;
        MockChildProcess::SetPid(expectedPid + 1);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle2, pid));
        MockChildProcess::CloseAllPipes();

        // The new handle should be 1 (counter was reset)
        CHECK(handle2 == 1);

        // Now handle2 (which is 1) should be valid, confirming the counter reset worked
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_OK == manager.GetStatus(handle2, status));
    }

    SECTION("Reset with processes having data channels")
    {
        log_info("Reset with processes having data channels");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        int expectedPid             = 1234;

        // Set up params with data channel
        params.dataChannelFd = 3;
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();
        REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
        REQUIRE(pid == expectedPid);

        // Verify data channel is accessible before reset
        int dataFd = -1;
        REQUIRE(DCGM_ST_OK == manager.GetDataChannelHandle(handle, dataFd));
        CHECK(dataFd >= 0);
        close(dataFd);

        // Reset should succeed
        REQUIRE(DCGM_ST_OK == manager.Reset());

        // Process should no longer be accessible
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));

        // Reset dataChannelFd for other tests
        params.dataChannelFd = -1;
    }

    SECTION("Multiple resets should work")
    {
        log_info("Multiple resets should work");
        MockChildProcess::Reset();

        // First reset on empty manager
        REQUIRE(DCGM_ST_OK == manager.Reset());

        // Add a process
        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        int expectedPid             = 1234;
        MockChildProcess::SetPid(expectedPid);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        // Second reset
        REQUIRE(DCGM_ST_OK == manager.Reset());

        // Third reset on empty manager again
        REQUIRE(DCGM_ST_OK == manager.Reset());
    }

    SECTION("Reset swaps manager IoContext; Spawn after Reset performs a distinct Create call")
    {
        log_info("Reset swaps manager IoContext; Spawn after Reset performs a distinct Create call");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle1 = INVALID_CHILD_PROCESS_HANDLE;
        int pid                      = 0;
        MockChildProcess::SetPid(1234);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle1, pid));
        MockChildProcess::CloseAllPipes();
        std::uint64_t const tokenFirst = MockChildProcess::GetLastCreateIoContextToken();
        REQUIRE(tokenFirst != 0);

        REQUIRE(DCGM_ST_OK == manager.Reset());

        ChildProcessHandle_t handle2 = INVALID_CHILD_PROCESS_HANDLE;
        MockChildProcess::SetPid(1235);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle2, pid));
        MockChildProcess::CloseAllPipes();
        std::uint64_t const tokenAfterReset = MockChildProcess::GetLastCreateIoContextToken();
        REQUIRE(tokenAfterReset != 0);
        CHECK(tokenAfterReset != tokenFirst);
    }

    SECTION("Sequential Spawns without Reset use the same manager IoContext")
    {
        log_info("Sequential Spawns without Reset use the same manager IoContext");
        MockChildProcess::Reset();

        ChildProcessHandle_t h1 = INVALID_CHILD_PROCESS_HANDLE;
        int pid                 = 0;
        MockChildProcess::SetPid(3001);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, h1, pid));
        MockChildProcess::CloseAllPipes();
        IoContext *const ctx1 = MockChildProcess::GetLastCreateIoContext();
        REQUIRE(ctx1 != nullptr);

        ChildProcessHandle_t h2 = INVALID_CHILD_PROCESS_HANDLE;
        MockChildProcess::SetPid(3002);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, h2, pid));
        MockChildProcess::CloseAllPipes();
        IoContext *const ctx2 = MockChildProcess::GetLastCreateIoContext();
        REQUIRE(ctx2 != nullptr);
        CHECK(ctx1 == ctx2);

        REQUIRE(DCGM_ST_OK == manager.Destroy(h1, 1));
        REQUIRE(DCGM_ST_OK == manager.Destroy(h2, 1));
    }

    SECTION("Accessor already entered before Reset completes safely")
    {
        log_info("Accessor already entered before Reset completes safely");
        // TSAN: accessor parked inside ChildProcess::IsAlive() while Reset races to invalidate
        // handles and rebuild m_ioContext
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(4001);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        std::promise<void> isAliveEnteredPromise;
        auto isAliveEnteredFuture = isAliveEnteredPromise.get_future();
        std::promise<void> releaseIsAlivePromise;
        auto releaseIsAliveFuture = releaseIsAlivePromise.get_future().share();
        std::atomic_bool firstIsAlive { true };
        MockChildProcess::SetIsAliveHook([&] {
            if (firstIsAlive.exchange(false))
            {
                isAliveEnteredPromise.set_value();
                releaseIsAliveFuture.wait();
            }
        });

        dcgmChildProcessStatus_t status;
        status.version    = dcgmChildProcessStatus_version;
        auto statusFuture = std::async(std::launch::async, [&] { return manager.GetStatus(handle, status); });
        REQUIRE(isAliveEnteredFuture.wait_for(1s) == std::future_status::ready);

        auto resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        PromiseReleaseGuard releaseGuard(releaseIsAlivePromise);
        CHECK(resetFuture.wait_for(50ms) == std::future_status::timeout);

        releaseGuard.Release();
        REQUIRE(statusFuture.wait_for(1s) == std::future_status::ready);
        CHECK(statusFuture.get() == DCGM_ST_OK);
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
    }

    SECTION("Accessor after Reset begins returns invalid handle")
    {
        log_info("Accessor after Reset begins returns invalid handle");
        // TSAN: accessor entering GetProcessInfo() after the reset gate is marked, racing with
        // Reset()'s kill loop
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(4002);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        std::promise<void> killEnteredPromise;
        auto killEnteredFuture = killEnteredPromise.get_future();
        std::promise<void> releaseKillPromise;
        auto releaseKillFuture = releaseKillPromise.get_future().share();
        std::atomic_bool firstKill { true };
        MockChildProcess::SetKillHook([&] {
            if (firstKill.exchange(false))
            {
                killEnteredPromise.set_value();
                releaseKillFuture.wait();
            }
        });

        auto resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        PromiseReleaseGuard releaseGuard(releaseKillPromise);
        REQUIRE(killEnteredFuture.wait_for(1s) == std::future_status::ready);

        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));

        releaseGuard.Release();
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
    }

    SECTION("Spawn in progress prevents Reset from replacing the active IoContext")
    {
        log_info("Spawn in progress prevents Reset from replacing the active IoContext");
        // TSAN: Spawn parked inside ChildProcess::Create() against the live IoContext while Reset
        // waits on m_activeSpawns to drain before touching m_ioContext
        MockChildProcess::Reset();

        std::promise<void> createEnteredPromise;
        auto createEnteredFuture = createEnteredPromise.get_future();
        std::promise<void> releaseCreatePromise;
        auto releaseCreateFuture = releaseCreatePromise.get_future().share();
        MockChildProcess::SetCreateHook([&] {
            createEnteredPromise.set_value();
            releaseCreateFuture.wait();
        });

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(5001);
        auto spawnFuture = std::async(std::launch::async, [&] { return manager.Spawn(params, handle, pid); });
        REQUIRE(createEnteredFuture.wait_for(1s) == std::future_status::ready);

        // The token uniquely identifies a Create() invocation. Raw pointer comparison is unsafe
        // here because Reset() destroys the old IoContext before allocating the new one, so the
        // allocator can hand back the same address.
        std::uint64_t const tokenInProgress = MockChildProcess::GetLastCreateIoContextToken();
        REQUIRE(tokenInProgress != 0);

        auto resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        PromiseReleaseGuard releaseGuard(releaseCreatePromise);
        CHECK(resetFuture.wait_for(50ms) == std::future_status::timeout);

        releaseGuard.Release();
        REQUIRE(spawnFuture.wait_for(1s) == std::future_status::ready);
        CHECK(spawnFuture.get() == DCGM_ST_OK);
        MockChildProcess::CloseAllPipes();
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);

        MockChildProcess::SetCreateHook({});
        ChildProcessHandle_t handleAfterReset = INVALID_CHILD_PROCESS_HANDLE;
        MockChildProcess::SetPid(5002);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handleAfterReset, pid));
        MockChildProcess::CloseAllPipes();
        std::uint64_t const tokenAfterReset = MockChildProcess::GetLastCreateIoContextToken();
        REQUIRE(tokenAfterReset != 0);
        CHECK(tokenAfterReset != tokenInProgress);
    }

    SECTION("Spawn after Reset begins returns pending")
    {
        log_info("Spawn after Reset begins returns pending");
        // TSAN: Spawn entering BeginSpawnOperation() after the reset gate is marked, racing with
        // Reset()'s kill loop
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(5003);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        std::promise<void> killEnteredPromise;
        auto killEnteredFuture = killEnteredPromise.get_future();
        std::promise<void> releaseKillPromise;
        auto releaseKillFuture = releaseKillPromise.get_future().share();
        std::atomic_bool firstKill { true };
        MockChildProcess::SetKillHook([&] {
            if (firstKill.exchange(false))
            {
                killEnteredPromise.set_value();
                releaseKillFuture.wait();
            }
        });

        auto resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        PromiseReleaseGuard releaseGuard(releaseKillPromise);
        REQUIRE(killEnteredFuture.wait_for(1s) == std::future_status::ready);

        ChildProcessHandle_t handleDuringReset = INVALID_CHILD_PROCESS_HANDLE;
        int pidDuringReset                     = 0;
        MockChildProcess::SetPid(5004);
        CHECK(DCGM_ST_PENDING == manager.Spawn(params, handleDuringReset, pidDuringReset));
        CHECK(handleDuringReset == INVALID_CHILD_PROCESS_HANDLE);
        CHECK(pidDuringReset == 0);

        releaseGuard.Release();
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
    }

    SECTION("Wait in progress unblocks when Reset kills the process")
    {
        log_info("Wait in progress unblocks when Reset kills the process");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(6001);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        MockChildProcess::SetWaitBlocksUntilExit(true);
        std::promise<void> waitEnteredPromise;
        auto waitEnteredFuture = waitEnteredPromise.get_future();
        MockChildProcess::SetWaitHook([&] { waitEnteredPromise.set_value(); });

        auto waitFuture = std::async(std::launch::async, [&] { return manager.Wait(handle, -1); });
        REQUIRE(waitEnteredFuture.wait_for(1s) == std::future_status::ready);

        auto resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        REQUIRE(waitFuture.wait_for(1s) == std::future_status::ready);
        CHECK(waitFuture.get() == DCGM_ST_OK);
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
    }

    SECTION("Reset can kill a process while Stop is in progress and waits before teardown")
    {
        log_info("Reset can kill a process while Stop is in progress and waits before teardown");
        constexpr std::chrono::seconds kCompletionTimeout { 1 };
        constexpr std::chrono::milliseconds kPendingObservation { 50 };
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(7001);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        std::promise<void> stopEnteredPromise;
        auto stopEnteredFuture = stopEnteredPromise.get_future();
        std::promise<void> releaseStopPromise;
        auto releaseStopFuture = releaseStopPromise.get_future().share();
        std::promise<void> killEnteredPromise;
        auto killEnteredFuture = killEnteredPromise.get_future();
        auto clearHooks        = DcgmNs::Defer([] {
            MockChildProcess::SetStopHook({});
            MockChildProcess::SetKillHook({});
        });
        std::future<dcgmReturn_t> stopFuture;
        std::future<dcgmReturn_t> resetFuture;
        PromiseReleaseGuard releaseGuard(releaseStopPromise);
        MockChildProcess::SetStopHook([&] {
            stopEnteredPromise.set_value();
            releaseStopFuture.wait();
        });
        MockChildProcess::SetKillHook([&] { killEnteredPromise.set_value(); });

        stopFuture = std::async(std::launch::async, [&] { return manager.Stop(handle, false); });
        REQUIRE(stopEnteredFuture.wait_for(kCompletionTimeout) == std::future_status::ready);

        resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        CHECK(killEnteredFuture.wait_for(kCompletionTimeout) == std::future_status::ready);
        CHECK(MockChildProcess::GetKillCallCount() == 1);
        CHECK(resetFuture.wait_for(kPendingObservation) == std::future_status::timeout);

        releaseGuard.Release();
        REQUIRE(stopFuture.wait_for(kCompletionTimeout) == std::future_status::ready);
        CHECK(stopFuture.get() == DCGM_ST_OK);
        REQUIRE(resetFuture.wait_for(kCompletionTimeout) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
    }

    SECTION("Destroy before Reset removes the handle and Reset skips it")
    {
        log_info("Destroy before Reset removes the handle and Reset skips it");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(8001);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        REQUIRE(DCGM_ST_OK == manager.Destroy(handle, 1));
        CHECK(MockChildProcess::GetKillCallCount() == 1);
        REQUIRE(DCGM_ST_OK == manager.Reset());
        CHECK(MockChildProcess::GetKillCallCount() == 1);
        CHECK(DCGM_ST_BADPARAM == manager.Destroy(handle, 1));
    }

    SECTION("Reset before Destroy invalidates the handle")
    {
        log_info("Reset before Destroy invalidates the handle");
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(8002);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        REQUIRE(DCGM_ST_OK == manager.Reset());
        CHECK(DCGM_ST_BADPARAM == manager.Destroy(handle, 1));
    }

    SECTION("Concurrent Reset returns in-use while reset is already running")
    {
        log_info("Concurrent Reset returns in-use while reset is already running");
        // TSAN: second Reset entering while the first is mid-kill, contending on m_resetMutex
        MockChildProcess::Reset();

        ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
        int pid                     = 0;
        MockChildProcess::SetPid(8003);
        REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
        MockChildProcess::CloseAllPipes();

        std::promise<void> killEnteredPromise;
        auto killEnteredFuture = killEnteredPromise.get_future();
        std::promise<void> releaseKillPromise;
        auto releaseKillFuture = releaseKillPromise.get_future().share();
        std::atomic_bool firstKill { true };
        MockChildProcess::SetKillHook([&] {
            if (firstKill.exchange(false))
            {
                killEnteredPromise.set_value();
                releaseKillFuture.wait();
            }
        });

        auto resetFuture = std::async(std::launch::async, [&] { return manager.Reset(); });
        PromiseReleaseGuard releaseGuard(releaseKillPromise);
        REQUIRE(killEnteredFuture.wait_for(1s) == std::future_status::ready);

        CHECK(DCGM_ST_IN_USE == manager.Reset());

        releaseGuard.Release();
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
    }

    SECTION("Destructor waits for in-flight Reset to finish before tearing down state")
    {
        log_info("Destructor waits for in-flight Reset to finish before tearing down state");
        // TSAN: ~DcgmChildProcessManager entering the reset gate while Reset() is mid-kill,
        // contending on m_resetMutex and racing on m_ioContext rebuild
        MockChildProcess::Reset();

        std::promise<void> killEnteredPromise;
        auto killEnteredFuture = killEnteredPromise.get_future();
        std::promise<void> releaseKillPromise;
        auto releaseKillFuture = releaseKillPromise.get_future().share();
        std::atomic_bool firstKill { true };

        std::future<dcgmReturn_t> resetFuture;
        std::future<void> destructorFuture;
        // Guard declared after the futures so its destructor runs first (LIFO) and unblocks the
        // parked kill hook before either std::async future destructor joins.
        PromiseReleaseGuard releaseGuard(releaseKillPromise);
        {
            // Manager owned in this scope so we can drop it while Reset() is mid-flight on
            // another thread. Without the dtor's wait on !m_resetPendingOrRunning, dropping the
            // manager would race Reset()'s tail (m_ioContext rebuild + m_resetMutex re-lock).
            auto innerManager = std::make_unique<DcgmChildProcessManager>(ChildProcessManagerMockChildProcessFactory);

            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            MockChildProcess::SetPid(9002);
            REQUIRE(DCGM_ST_OK == innerManager->Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();

            MockChildProcess::SetKillHook([&] {
                if (firstKill.exchange(false))
                {
                    killEnteredPromise.set_value();
                    releaseKillFuture.wait();
                }
            });

            resetFuture = std::async(std::launch::async, [&] { return innerManager->Reset(); });
            REQUIRE(killEnteredFuture.wait_for(1s) == std::future_status::ready);

            destructorFuture = std::async(std::launch::async, [m = std::move(innerManager)]() mutable { m.reset(); });
            CHECK(destructorFuture.wait_for(50ms) == std::future_status::timeout);
        }

        releaseGuard.Release();
        REQUIRE(resetFuture.wait_for(1s) == std::future_status::ready);
        CHECK(resetFuture.get() == DCGM_ST_OK);
        REQUIRE(destructorFuture.wait_for(1s) == std::future_status::ready);
    }

    SECTION("Destructor waits for in-flight accessor before tearing down state")
    {
        log_info("Destructor waits for in-flight accessor before tearing down state");
        // TSAN: accessor parked inside ChildProcess::IsAlive() while ~DcgmChildProcessManager
        // waits for m_activeOperations to drain
        MockChildProcess::Reset();

        std::promise<void> isAliveEnteredPromise;
        auto isAliveEnteredFuture = isAliveEnteredPromise.get_future();
        std::promise<void> releaseIsAlivePromise;
        auto releaseIsAliveFuture = releaseIsAlivePromise.get_future().share();
        std::atomic_bool firstIsAlive { true };

        std::future<dcgmReturn_t> statusFuture;
        std::future<void> destructorFuture;
        // Guard declared after the futures so its destructor runs first (LIFO) and unblocks the
        // parked IsAlive hook before either std::async future destructor joins.
        PromiseReleaseGuard releaseGuard(releaseIsAlivePromise);
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        {
            // Construct a manager inside this scope so it is destroyed mid-section. An accessor
            // is parked inside IsAlive while we drop the manager; the destructor must wait for
            // it to return before tearing down state.
            auto innerManager = std::make_unique<DcgmChildProcessManager>(ChildProcessManagerMockChildProcessFactory);

            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            MockChildProcess::SetPid(9001);
            REQUIRE(DCGM_ST_OK == innerManager->Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();

            MockChildProcess::SetIsAliveHook([&] {
                if (firstIsAlive.exchange(false))
                {
                    isAliveEnteredPromise.set_value();
                    releaseIsAliveFuture.wait();
                }
            });

            statusFuture
                = std::async(std::launch::async, [&, h = handle] { return innerManager->GetStatus(h, status); });
            REQUIRE(isAliveEnteredFuture.wait_for(1s) == std::future_status::ready);

            // Run destruction on a separate thread so we can observe that it blocks on the
            // active accessor rather than tearing state down underneath it.
            destructorFuture = std::async(std::launch::async, [m = std::move(innerManager)]() mutable { m.reset(); });
            CHECK(destructorFuture.wait_for(50ms) == std::future_status::timeout);
        }

        releaseGuard.Release();
        REQUIRE(statusFuture.wait_for(1s) == std::future_status::ready);
        CHECK(statusFuture.get() == DCGM_ST_OK);
        REQUIRE(destructorFuture.wait_for(1s) == std::future_status::ready);
    }

    SECTION("Destructor kills processes before waiting for an active Wait")
    {
        log_info("Destructor kills processes before waiting for an active Wait");
        MockChildProcess::Reset();

        std::promise<void> waitEnteredPromise;
        auto waitEnteredFuture = waitEnteredPromise.get_future();
        std::promise<void> releaseWaitPromise;
        auto releaseWaitFuture = releaseWaitPromise.get_future().share();
        std::promise<void> killEnteredPromise;
        auto killEnteredFuture = killEnteredPromise.get_future();

        std::future<dcgmReturn_t> waitFuture;
        std::future<void> destructorFuture;
        // This guard unblocks Wait() before either async future is destroyed on every failure path.
        PromiseReleaseGuard releaseGuard(releaseWaitPromise);
        {
            auto innerManager = std::make_unique<DcgmChildProcessManager>(ChildProcessManagerMockChildProcessFactory);

            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            MockChildProcess::SetPid(9003);
            REQUIRE(DCGM_ST_OK == innerManager->Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();

            MockChildProcess::SetWaitHook([&] {
                waitEnteredPromise.set_value();
                releaseWaitFuture.wait();
            });
            MockChildProcess::SetKillHook([&] { killEnteredPromise.set_value(); });

            waitFuture = std::async(std::launch::async, [&, h = handle] { return innerManager->Wait(h, -1); });
            REQUIRE(waitEnteredFuture.wait_for(1s) == std::future_status::ready);

            destructorFuture = std::async(std::launch::async, [m = std::move(innerManager)]() mutable { m.reset(); });
        }

        auto const killStatus = killEnteredFuture.wait_for(100ms);
        CHECK(killStatus == std::future_status::ready);
        CHECK(destructorFuture.wait_for(50ms) == std::future_status::timeout);

        releaseGuard.Release();
        REQUIRE(waitFuture.wait_for(1s) == std::future_status::ready);
        CHECK(waitFuture.get() == DCGM_ST_OK);
        REQUIRE(destructorFuture.wait_for(1s) == std::future_status::ready);
        CHECK(MockChildProcess::GetKillCallCount() == 1);
    }
}

TEST_CASE("DcgmChildProcessManager Reset reports IoContext construction failure")
{
    /*
     * IoContext construction can fail in production (e.g. allocation, prctl, thread start). When that happens during
     * Reset(), the public contract (see DcgmChildProcessManager.hpp) is:
     *   - Reset() returns DCGM_ST_GENERIC_ERROR.
     *   - The reset gate is released, so subsequent Reset() calls are admitted (not rejected as in-use).
     *   - All handle-based operations return DCGM_ST_BADPARAM (the failed Reset still invalidated handles).
     *   - Spawn returns DCGM_ST_UNINITIALIZED.
     *   - A subsequent successful Reset() returns DCGM_ST_OK and restores Spawn capability.
     * The factory is injected so the failing branch can be driven through the public API rather than through any
     * test-only access to private state.
     */
    std::atomic_int callCount { 0 };
    std::atomic_bool shouldThrow { false };
    std::atomic_bool shouldThrowNonStd { false };
    IoContextFactory throwingFactory = [&] {
        callCount.fetch_add(1);
        if (shouldThrowNonStd.load())
        {
            // Non-std::exception throw exercises Reset()'s catch(...) handler. Anything that doesn't derive from
            // std::exception works; an int is the cheapest such value.
            throw 42;
        }
        if (shouldThrow.load())
        {
            throw std::runtime_error("simulated IoContext construction failure");
        }
        return std::make_unique<IoContext>();
    };

    DcgmChildProcessManager manager(ChildProcessManagerMockChildProcessFactory, std::move(throwingFactory));
    REQUIRE(callCount.load() == 1);

    dcgmChildProcessParams_t params;
    params.version       = dcgmChildProcessParams_version1;
    params.executable    = "/random/executable/that/does/not/exist";
    char const *args[]   = { "0.01" };
    params.args          = args;
    params.numArgs       = 1;
    params.env           = nullptr;
    params.numEnv        = 0;
    params.dataChannelFd = -1;
    params.userName      = nullptr;

    DcgmLoggingInit("test_log.txt", DcgmLoggingSeverityVerbose, DcgmLoggingSeverityVerbose);
    RouteLogToBaseLogger(SYSLOG_LOGGER);

    MockChildProcess::Reset();
    int const initialPid        = 5500;
    ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
    int pid                     = 0;
    MockChildProcess::SetPid(initialPid);
    REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
    MockChildProcess::CloseAllPipes();
    REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
    REQUIRE(pid == initialPid);

    SECTION("Reset returns DCGM_ST_GENERIC_ERROR and releases the gate when the factory throws")
    {
        log_info("Reset returns DCGM_ST_GENERIC_ERROR and releases the gate when the factory throws");
        shouldThrow.store(true);
        CHECK(DCGM_ST_GENERIC_ERROR == manager.Reset());
        CHECK(callCount.load() == 2);

        /*
         * Gate-release verification: a second Reset() must be admitted (not rejected with DCGM_ST_IN_USE). It will
         * itself fail because shouldThrow is still true, but the verdict here is whether Reset() entered the work
         * (factory invoked, returns DCGM_ST_GENERIC_ERROR) versus rejecting up front.
         */
        CHECK(DCGM_ST_GENERIC_ERROR == manager.Reset());
        CHECK(callCount.load() == 3);

        shouldThrow.store(false);
        CHECK(DCGM_ST_OK == manager.Reset());
        CHECK(callCount.load() == 4);

        ChildProcessHandle_t recoveredHandle = INVALID_CHILD_PROCESS_HANDLE;
        int recoveredPid                     = 0;
        int const expectedPid                = 5501;
        MockChildProcess::SetPid(expectedPid);
        CHECK(DCGM_ST_OK == manager.Spawn(params, recoveredHandle, recoveredPid));
        MockChildProcess::CloseAllPipes();
        CHECK(recoveredHandle != INVALID_CHILD_PROCESS_HANDLE);
        CHECK(recoveredPid == expectedPid);
    }

    SECTION("Reset returns DCGM_ST_GENERIC_ERROR and releases the gate when the factory throws a non-std exception")
    {
        log_info("Reset returns DCGM_ST_GENERIC_ERROR and releases the gate when the factory throws a non-std "
                 "exception");
        shouldThrowNonStd.store(true);
        CHECK(DCGM_ST_GENERIC_ERROR == manager.Reset());
        CHECK(callCount.load() == 2);

        // Gate must be released even on a non-std throw; second Reset() is admitted and fails the same way.
        CHECK(DCGM_ST_GENERIC_ERROR == manager.Reset());
        CHECK(callCount.load() == 3);

        // Handle-based operations and Spawn observe the degraded state until a Reset succeeds.
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
        ChildProcessHandle_t blockedHandle = INVALID_CHILD_PROCESS_HANDLE;
        int blockedPid                     = 0;
        MockChildProcess::SetPid(5510);
        CHECK(DCGM_ST_UNINITIALIZED == manager.Spawn(params, blockedHandle, blockedPid));

        shouldThrowNonStd.store(false);
        CHECK(DCGM_ST_OK == manager.Reset());
        CHECK(callCount.load() == 4);

        ChildProcessHandle_t recoveredHandle = INVALID_CHILD_PROCESS_HANDLE;
        int recoveredPid                     = 0;
        int const expectedPid                = 5511;
        MockChildProcess::SetPid(expectedPid);
        CHECK(DCGM_ST_OK == manager.Spawn(params, recoveredHandle, recoveredPid));
        MockChildProcess::CloseAllPipes();
        CHECK(recoveredHandle != INVALID_CHILD_PROCESS_HANDLE);
        CHECK(recoveredPid == expectedPid);
    }

    SECTION("Spawn returns DCGM_ST_UNINITIALIZED after Reset() failure")
    {
        log_info("Spawn returns DCGM_ST_UNINITIALIZED after Reset() failure");
        shouldThrow.store(true);
        REQUIRE(DCGM_ST_GENERIC_ERROR == manager.Reset());

        ChildProcessHandle_t newHandle = INVALID_CHILD_PROCESS_HANDLE;
        int newPid                     = 7;
        MockChildProcess::SetPid(5502);
        CHECK(DCGM_ST_UNINITIALIZED == manager.Spawn(params, newHandle, newPid));
        CHECK(newHandle == INVALID_CHILD_PROCESS_HANDLE);
        CHECK(newPid == 0);
    }

    SECTION("Handle-based operations return DCGM_ST_BADPARAM after Reset() failure")
    {
        log_info("Handle-based operations return DCGM_ST_BADPARAM after Reset() failure");
        shouldThrow.store(true);
        REQUIRE(DCGM_ST_GENERIC_ERROR == manager.Reset());

        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
        CHECK(DCGM_ST_BADPARAM == manager.Wait(handle));
        CHECK(DCGM_ST_BADPARAM == manager.Stop(handle));
        CHECK(DCGM_ST_BADPARAM == manager.Destroy(handle, 1));
        int fd = -1;
        CHECK(DCGM_ST_BADPARAM == manager.GetStdErrHandle(handle, fd));
        CHECK(DCGM_ST_BADPARAM == manager.GetStdOutHandle(handle, fd));
        CHECK(DCGM_ST_BADPARAM == manager.GetDataChannelHandle(handle, fd));
        // coverity[leaked_handle] Reset invalidated the handle; all getters return before dup.
    }
}

TEST_CASE("DcgmChildProcessManager Concurrency")
{
    DcgmChildProcessManager manager(ChildProcessManagerMockChildProcessFactory);

    dcgmChildProcessParams_t params;
    params.version       = dcgmChildProcessParams_version1;
    params.executable    = "/random/executable/that/does/not/exist";
    char const *args[]   = { "0.01" };
    params.args          = args;
    params.numArgs       = 1;
    params.env           = nullptr;
    params.numEnv        = 0;
    params.dataChannelFd = -1;
    params.userName      = nullptr;

    DcgmLoggingInit("test_log.txt", DcgmLoggingSeverityVerbose, DcgmLoggingSeverityVerbose);
    RouteLogToBaseLogger(SYSLOG_LOGGER);

    SECTION("Concurrent Stop and Destroy on the same handle")
    {
        log_info("Concurrent Stop and Destroy on the same handle");
        constexpr int kIterations = 100;

        for (int i = 0; i < kIterations; ++i)
        {
            CAPTURE(i);
            MockChildProcess::Reset();
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            MockChildProcess::SetPid(20000 + i);
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();

            std::latch start(2);
            std::atomic<dcgmReturn_t> stopResult { DCGM_ST_GENERIC_ERROR };
            std::atomic<dcgmReturn_t> destroyResult { DCGM_ST_GENERIC_ERROR };

            {
                std::jthread stopper([&] {
                    start.arrive_and_wait();
                    stopResult.store(manager.Stop(handle));
                });
                std::jthread destroyer([&] {
                    start.arrive_and_wait();
                    destroyResult.store(manager.Destroy(handle, 1));
                });
            }

            CHECK(destroyResult.load() == DCGM_ST_OK);
            auto const sr = stopResult.load();
            CHECK((sr == DCGM_ST_OK || sr == DCGM_ST_BADPARAM));

            dcgmChildProcessStatus_t status;
            status.version = dcgmChildProcessStatus_version;
            CHECK(DCGM_ST_BADPARAM == manager.GetStatus(handle, status));
        }
    }

    SECTION("Concurrent accessor and Destroy on the same handle")
    {
        log_info("Concurrent accessor and Destroy on the same handle");
        // TSAN: accessor dereferences ProcessInfo from map lookup while Destroy extracts
        // the node and destroys it — use-after-free on the returned reference pre-fix.
        constexpr int kIterations   = 100;
        constexpr int kReadsPerIter = 200;

        for (int i = 0; i < kIterations; ++i)
        {
            CAPTURE(i);
            MockChildProcess::Reset();
            ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
            int pid                     = 0;
            MockChildProcess::SetPid(30000 + i);
            REQUIRE(DCGM_ST_OK == manager.Spawn(params, handle, pid));
            MockChildProcess::CloseAllPipes();

            std::latch start(2);
            std::atomic<dcgmReturn_t> destroyResult { DCGM_ST_GENERIC_ERROR };
            std::atomic<bool> sawUnexpected { false };
            std::atomic<int> invalidFdCount { 0 };

            {
                std::jthread reader([&] {
                    start.arrive_and_wait();
                    for (int j = 0; j < kReadsPerIter; ++j)
                    {
                        int fd  = -1;
                        auto rc = manager.GetStdErrHandle(handle, fd);
                        if (rc == DCGM_ST_OK)
                        {
                            if (fd < 0)
                            {
                                invalidFdCount.fetch_add(1, std::memory_order_relaxed);
                            }
                            else
                            {
                                close(fd);
                            }
                        }
                        else if (rc != DCGM_ST_BADPARAM)
                        {
                            sawUnexpected.store(true, std::memory_order_relaxed);
                        }
                    }
                });
                std::jthread destroyer([&] {
                    start.arrive_and_wait();
                    destroyResult.store(manager.Destroy(handle, 1));
                });
            }

            CHECK(destroyResult.load() == DCGM_ST_OK);
            CHECK(invalidFdCount.load() == 0);
            CHECK_FALSE(sawUnexpected.load());

            int fdAfter = -1;
            CHECK(DCGM_ST_BADPARAM == manager.GetStdErrHandle(handle, fdAfter));
            // coverity[leaked_handle] Destroy removed the handle, so the getter returns before dup.
        }
    }

    SECTION("Concurrent Stop across handles and Reset")
    {
        log_info("Concurrent Stop across handles and Reset");
        // TSAN: Stop resolving ProcessInfo via handle while Reset swaps m_processes and
        // destroys extracted entries — dangling reference / map mutation race pre-fix.
        constexpr int kProcesses       = 8;
        constexpr int kResetIterations = 30;

        GIVEN("multiple spawned processes with pipes closed")
        {
            MockChildProcess::Reset();
            std::vector<ChildProcessHandle_t> handles(kProcesses);
            for (int i = 0; i < kProcesses; ++i)
            {
                CAPTURE(i);
                int pid = 0;
                MockChildProcess::SetPid(40000 + i);
                REQUIRE(DCGM_ST_OK == manager.Spawn(params, handles[i], pid));
            }
            MockChildProcess::CloseAllPipes();

            WHEN("Stop loops on all handles while Reset runs concurrently")
            {
                std::latch start(2);
                std::atomic<bool> stopperSawUnexpected { false };
                std::atomic<int> resetFailures { 0 };

                {
                    std::jthread stopper([&](std::stop_token st) {
                        start.arrive_and_wait();
                        while (!st.stop_requested())
                        {
                            for (auto h : handles)
                            {
                                auto rc = manager.Stop(h);
                                if (rc != DCGM_ST_OK && rc != DCGM_ST_BADPARAM)
                                {
                                    stopperSawUnexpected.store(true, std::memory_order_relaxed);
                                }
                            }
                        }
                    });
                    std::jthread resetter([&] {
                        start.arrive_and_wait();
                        for (int resetIdx = 0; resetIdx < kResetIterations; ++resetIdx)
                        {
                            if (manager.Reset() != DCGM_ST_OK)
                            {
                                resetFailures.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    });
                }

                THEN("no unexpected return codes occur and all handles are invalid afterward")
                {
                    CHECK_FALSE(stopperSawUnexpected.load());
                    CHECK(resetFailures.load() == 0);

                    for (auto h : handles)
                    {
                        dcgmChildProcessStatus_t status;
                        status.version = dcgmChildProcessStatus_version;
                        CHECK(DCGM_ST_BADPARAM == manager.GetStatus(h, status));
                    }
                }
            }
        }
    }
}

/**
 * Friend class to access private members of HangDetect for testing.
 */
class ChildProcessManagerHangDetectTest : public HangDetect
{
public:
    explicit ChildProcessManagerHangDetectTest(std::unique_ptr<FileSystemOperator> fsop)
        : HangDetect(std::move(fsop))
    {}

    bool IsProcRegistered(pid_t pid)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_monitoredTasks.contains(pid);
    }

    std::unordered_map<pid_t, std::unordered_set<int>> GetMonitoredTasks() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_monitoredTasks;
    }
};

class CountingHangDetectMonitor final : public HangDetectMonitor
{
public:
    using HangDetectMonitor::HangDetectMonitor;

    void SetFirstRemovalHook(std::function<void()> hook)
    {
        m_firstRemovalHook = std::move(hook);
    }

    dcgmReturn_t RemoveMonitoredTask(pid_t pid, std::optional<pid_t> tid = std::nullopt) override
    {
        if (m_removeCalls.fetch_add(1, std::memory_order_relaxed) == 0 && m_firstRemovalHook)
        {
            m_firstRemovalHook();
        }
        return HangDetectMonitor::RemoveMonitoredTask(pid, tid);
    }

private:
    std::atomic<int> m_removeCalls { 0 };
    std::function<void()> m_firstRemovalHook;
};

/**
 * Fixture for DcgmChildProcessManager hang detection tests.
 */
class Fixture
{
public:
    Fixture()
        : m_mfsop(std::make_unique<MockFileSystemOperator>())
        , m_mfsopRef(*m_mfsop)
        , m_detector(std::make_unique<ChildProcessManagerHangDetectTest>(std::move(m_mfsop)))
        , m_monitor(std::make_unique<CountingHangDetectMonitor>(*m_detector))
        , m_manager(ChildProcessManagerMockChildProcessFactory)
    {
        m_manager.SetHangDetectMonitor(m_monitor.get());

        m_params.version       = dcgmChildProcessParams_version1;
        m_params.executable    = "/test/executable";
        m_params.args          = nullptr;
        m_params.numArgs       = 0;
        m_params.env           = nullptr;
        m_params.numEnv        = 0;
        m_params.dataChannelFd = -1;
        m_params.userName      = nullptr;
    }

    dcgmChildProcessParams_t &GetParams()
    {
        return m_params;
    }
    MockFileSystemOperator &GetMockFs()
    {
        return m_mfsopRef;
    }
    ChildProcessManagerHangDetectTest &GetDetector()
    {
        return *m_detector;
    }
    CountingHangDetectMonitor &GetMonitor()
    {
        return *m_monitor;
    }
    DcgmChildProcessManager &GetManager()
    {
        return m_manager;
    }

private:
    std::unique_ptr<MockFileSystemOperator> m_mfsop;
    MockFileSystemOperator &m_mfsopRef;
    std::unique_ptr<ChildProcessManagerHangDetectTest> m_detector;
    std::unique_ptr<CountingHangDetectMonitor> m_monitor;
    DcgmChildProcessManager m_manager;
    dcgmChildProcessParams_t m_params;
};

TEST_CASE_METHOD(Fixture, "DcgmChildProcessManager Hang Detection")
{
    constexpr std::chrono::seconds kCompletionTimeout { 1 };
    constexpr auto kStopCompletionTimeout = 2 * kCompletionTimeout;
    constexpr std::chrono::seconds kSigTermTimeout { 1 };
    MockChildProcess::Reset();

    // Common setup for all sections
    int expectedPid = 1234;
    std::string const TASK_STATE
        = "1234 (test) S 1 1 1 0 -1 4194304 123 0 0 0 0 0 0 0 20 0 1 0 123456 1234567 123 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0 0 0 0 0 0 0 0 0";
    GetMockFs().MockFileContent("/proc/1234/stat", TASK_STATE);

    MockChildProcess::SetPid(expectedPid);
    ChildProcessHandle_t handle = INVALID_CHILD_PROCESS_HANDLE;
    int pid                     = 0;

    // Common process setup for all sections
    auto &params   = GetParams();
    params.numArgs = 0;
    params.args    = nullptr;
    REQUIRE(DCGM_ST_OK == GetManager().Spawn(params, handle, pid));
    MockChildProcess::CloseAllPipes();
    REQUIRE(handle != INVALID_CHILD_PROCESS_HANDLE);
    REQUIRE(pid == expectedPid);
    REQUIRE(GetDetector().IsProcRegistered(pid));

    // Successful registration is implicitly tested in each section below.

    SECTION("Process unregistration during stop")
    {
        // Stop the process - should unregister from hang detection
        REQUIRE(DCGM_ST_OK == GetManager().Stop(handle, false));

        // Process should be unregistered from hang detection
        CHECK_FALSE(GetDetector().IsProcRegistered(pid));
    }

    SECTION("Destroy completes during Stop callback and unregisters the process")
    {
        bool destroyCompletedDuringStop = false;
        auto clearStopHook              = DcgmNs::Defer([] { MockChildProcess::SetStopHook({}); });
        std::future<dcgmReturn_t> destroyFuture;
        MockChildProcess::SetStopHook([&] {
            destroyFuture
                = std::async(std::launch::async, [&] { return GetManager().Destroy(handle, kSigTermTimeout.count()); });
            destroyCompletedDuringStop = destroyFuture.wait_for(kCompletionTimeout) == std::future_status::ready;
        });

        auto stopFuture = std::async(std::launch::async, [&] { return GetManager().Stop(handle); });
        REQUIRE(stopFuture.wait_for(kStopCompletionTimeout) == std::future_status::ready);
        CHECK(stopFuture.get() == DCGM_ST_OK);
        REQUIRE(destroyFuture.valid());
        CHECK(destroyFuture.get() == DCGM_ST_OK);
        CHECK(destroyCompletedDuringStop);
        CHECK_FALSE(GetDetector().IsProcRegistered(pid));
        CHECK(MockChildProcess::GetKillCallCount() == 1);
        CHECK(DCGM_ST_BADPARAM == GetManager().Destroy(handle, kSigTermTimeout.count()));
    }

    SECTION("Destroy returns with hang detection unregistered while Stop removal is pending")
    {
        std::promise<void> removalEnteredPromise;
        auto removalEnteredFuture = removalEnteredPromise.get_future();
        std::promise<void> releaseRemovalPromise;
        auto releaseRemovalFuture = releaseRemovalPromise.get_future().share();
        auto clearRemovalHook     = DcgmNs::Defer([&] { GetMonitor().SetFirstRemovalHook({}); });
        std::future<dcgmReturn_t> destroyFuture;
        std::future<dcgmReturn_t> stopFuture;
        PromiseReleaseGuard releaseGuard(releaseRemovalPromise);
        GetMonitor().SetFirstRemovalHook([&] {
            removalEnteredPromise.set_value();
            releaseRemovalFuture.wait();
        });

        stopFuture = std::async(std::launch::async, [&] { return GetManager().Stop(handle); });
        REQUIRE(removalEnteredFuture.wait_for(kCompletionTimeout) == std::future_status::ready);

        destroyFuture
            = std::async(std::launch::async, [&] { return GetManager().Destroy(handle, kSigTermTimeout.count()); });
        bool const destroyReady = destroyFuture.wait_for(kCompletionTimeout) == std::future_status::ready;
        CHECK(destroyReady);
        if (destroyReady)
        {
            CHECK(destroyFuture.get() == DCGM_ST_OK);
            CHECK_FALSE(GetDetector().IsProcRegistered(pid));
        }

        releaseGuard.Release();
        if (!destroyReady)
        {
            CHECK(destroyFuture.get() == DCGM_ST_OK);
        }
        REQUIRE(stopFuture.wait_for(kCompletionTimeout) == std::future_status::ready);
        CHECK(stopFuture.get() == DCGM_ST_OK);
    }

    SECTION("Process unregistration during destroy")
    {
        // Destroy the process - should unregister from hang detection
        REQUIRE(DCGM_ST_OK == GetManager().Destroy(handle));

        // Process should be unregistered from hang detection
        CHECK_FALSE(GetDetector().IsProcRegistered(pid));
    }

    SECTION("Process unregistered during reset")
    {
        // Reset should unregister the process from hang detection
        REQUIRE(DCGM_ST_OK == GetManager().Reset());

        // Process should be unregistered from hang detection
        CHECK_FALSE(GetDetector().IsProcRegistered(pid));

        // Handle should no longer be valid
        dcgmChildProcessStatus_t status;
        status.version = dcgmChildProcessStatus_version;
        CHECK(DCGM_ST_BADPARAM == GetManager().GetStatus(handle, status));
    }
}

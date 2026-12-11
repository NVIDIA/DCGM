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

#include <MpiRunner.h>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cstring>
#include <dcgm_structs.h>
#include <errno.h>
#include <fmt/format.h>
#include <iostream>
#include <mutex>
#include <signal.h>
#include <stdio.h>
#include <thread>
#include <unistd.h>

#include "MockDcgmCoreProxy.h"

// Use the current user's UID so the child process can change to it without EPERM.
// Hardcoding 0 (root) causes ChangeUser("root") to fail with EPERM in non-root test environments.
static const uid_t MPI_RUNNER_EFFECTIVE_UID = geteuid();

// Configuration for the sleep process
struct SleepConfig
{
    std::chrono::milliseconds sleepDuration;
};

class TestMpiRunner : public MpiRunner
{
public:
    TestMpiRunner(DcgmCoreProxyBase &coreProxy)
        : MpiRunner(coreProxy, MPI_RUNNER_EFFECTIVE_UID)
    {}

    std::expected<void, dcgmReturn_t> ConstructMpiCommand(void const *params) override
    {
        // Implement the pure virtual method
        if (params)
        {
            auto const *config = static_cast<SleepConfig const *>(params);
            m_lastCommand.clear();
            std::string cmd = fmt::format("sleep {:.3f}; echo \"Output from sleep process: return code 0\"",
                                          config->sleepDuration.count() / 1000.0);
            m_lastCommand.push_back("-c");
            m_lastCommand.push_back(std::move(cmd));
            return {};
        }

        m_lastCommand.clear();
        return std::unexpected(DCGM_ST_BADPARAM);
    }

    std::string GetMpiBinPath() const override
    {
        return "/bin/bash";
    }

    void ConfigureFakeCommand()
    {
        m_lastCommand = { "fake-command" };
    }

private:
    friend class MpiRunnerTests;
};

class FakeChildProcessCoreProxy : public MockDcgmCoreProxy
{
public:
    explicit FakeChildProcessCoreProxy(dcgmReturn_t stopResult = DCGM_ST_OK, dcgmReturn_t destroyResult = DCGM_ST_OK)
        : m_stopResult(stopResult)
        , m_destroyResult(destroyResult)
    {}

    dcgmReturn_t ChildProcessSpawn(dcgmChildProcessParams_t const &params,
                                   ChildProcessHandle_t &handle,
                                   int &pid) override
    {
        (void)params;
        m_spawnCount.fetch_add(1, std::memory_order_relaxed);
        handle = 1;
        pid    = 1234;
        return DCGM_ST_OK;
    }

    dcgmReturn_t ChildProcessWait(ChildProcessHandle_t /* handle */, int timeoutSec = -1) override
    {
        m_lastWaitTimeout.store(timeoutSec, std::memory_order_relaxed);
        return DCGM_ST_OK;
    }

    dcgmReturn_t ChildProcessGetStatus(ChildProcessHandle_t /* handle */, dcgmChildProcessStatus_t &status) override
    {
        bool const stopped          = m_stopped.load(std::memory_order_acquire);
        status.running              = stopped ? 0 : 1;
        status.receivedSignal       = stopped ? 1 : 0;
        status.receivedSignalNumber = stopped ? SIGTERM : 0;
        return DCGM_ST_OK;
    }

    dcgmReturn_t ChildProcessStop(ChildProcessHandle_t /* handle */, bool /* force */) override
    {
        m_stopCount.fetch_add(1, std::memory_order_relaxed);
        if (m_stopResult == DCGM_ST_OK)
        {
            m_stopped.store(true, std::memory_order_release);
        }
        return m_stopResult;
    }

    dcgmReturn_t ChildProcessDestroy(ChildProcessHandle_t /* handle */, int /* sigTermTimeoutSec */ = 10) override
    {
        m_destroyCount.fetch_add(1, std::memory_order_relaxed);
        return m_destroyResult;
    }

    dcgmReturn_t ChildProcessGetStdErrHandle(ChildProcessHandle_t /* handle */, int &fd) override
    {
        m_stdErrHandleRequestCount.fetch_add(1, std::memory_order_relaxed);
        return MakeClosedPipe(fd);
    }

    dcgmReturn_t ChildProcessGetStdOutHandle(ChildProcessHandle_t /* handle */, int &fd) override
    {
        m_stdOutHandleRequestCount.fetch_add(1, std::memory_order_relaxed);
        if (m_onStdOutHandleRequest)
        {
            m_onStdOutHandleRequest();
        }
        return MakeClosedPipe(fd);
    }

    void SetOnStdOutHandleRequest(std::function<void()> callback)
    {
        m_onStdOutHandleRequest = std::move(callback);
    }

    int GetStopCount() const
    {
        return m_stopCount.load(std::memory_order_relaxed);
    }

    int GetSpawnCount() const
    {
        return m_spawnCount.load(std::memory_order_relaxed);
    }

    int GetDestroyCount() const
    {
        return m_destroyCount.load(std::memory_order_relaxed);
    }

    int GetLastWaitTimeout() const
    {
        return m_lastWaitTimeout.load(std::memory_order_relaxed);
    }

    int GetOutputHandleRequestCount() const
    {
        return m_stdOutHandleRequestCount.load(std::memory_order_relaxed)
               + m_stdErrHandleRequestCount.load(std::memory_order_relaxed);
    }

private:
    static dcgmReturn_t MakeClosedPipe(int &readFd)
    {
        int pipeFds[2];
        if (pipe(pipeFds) != 0)
        {
            return DCGM_ST_FILE_IO_ERROR;
        }

        close(pipeFds[1]);
        readFd = pipeFds[0];
        return DCGM_ST_OK;
    }

    dcgmReturn_t m_stopResult;
    dcgmReturn_t m_destroyResult;
    std::atomic<int> m_spawnCount { 0 };
    std::atomic<int> m_stopCount { 0 };
    std::atomic<int> m_destroyCount { 0 };
    std::atomic<int> m_lastWaitTimeout { -1 };
    std::atomic<int> m_stdOutHandleRequestCount { 0 };
    std::atomic<int> m_stdErrHandleRequestCount { 0 };
    std::atomic_bool m_stopped { false };
    std::function<void()> m_onStdOutHandleRequest;
};

class OutputRedirectFailureCoreProxy : public FakeChildProcessCoreProxy
{
public:
    explicit OutputRedirectFailureCoreProxy(dcgmReturn_t destroyResult)
        : FakeChildProcessCoreProxy(DCGM_ST_OK, destroyResult)
    {}

    dcgmReturn_t ChildProcessGetStdOutHandle(ChildProcessHandle_t /* handle */, int & /* fd */) override
    {
        return DCGM_ST_FILE_IO_ERROR;
    }
};

class MpiRunnerTests
{
public:
    MpiRunnerTests()
        : m_mockCoreProxy(std::make_unique<MockDcgmCoreProxy>())
        , m_runner(*m_mockCoreProxy)
    {}

    // Expose or wrap public methods that tests call
    void SetOutputCallback(std::function<dcgmReturn_t(int, void *, nodeInfoMap_t const &)> callback)
    {
        m_runner.SetOutputCallback(std::move(callback));
    }

    void ConstructMpiCommand(void const *params)
    {
        m_runner.ConstructMpiCommand(params);
    }

    dcgmReturn_t LaunchMpiProcess()
    {
        return m_runner.LaunchMpiProcess();
    }

    std::string GetLastCommand() const
    {
        return m_runner.GetLastCommand();
    }

    std::optional<pid_t> GetMpiProcessPid() const
    {
        return m_runner.GetMpiProcessPid();
    }

    std::optional<int> GetMpiProcessExitCode()
    {
        return m_runner.GetMpiProcessExitCode();
    }

    dcgmReturn_t Wait(int timeoutSec = -1)
    {
        return m_runner.Wait(timeoutSec);
    }

    dcgmReturn_t RequestStopMpiProcess()
    {
        return m_runner.RequestStopMpiProcess();
    }

    dcgmReturn_t PopulateResponse(void *responseStruct, nodeInfoMap_t const &nodeInfo)
    {
        return m_runner.PopulateResponse(responseStruct, nodeInfo);
    }

    std::string GetMpiBinPath() const
    {
        return m_runner.GetMpiBinPath();
    }

private:
    std::unique_ptr<MockDcgmCoreProxy> m_mockCoreProxy;
    TestMpiRunner m_runner;
};

TEST_CASE("MpiRunner process lifecycle with Wait")
{
    SECTION("LaunchMpiProcess and Wait functionality")
    {
        // Create runner and configuration
        MpiRunnerTests runner;
        SleepConfig config { std::chrono::milliseconds(200) };

        // Configure the command
        runner.ConstructMpiCommand(&config);

        // Verify command construction
        REQUIRE(runner.GetMpiBinPath() == "/bin/bash");
        std::string fullCommand = runner.GetLastCommand();
        REQUIRE(fullCommand.find("/bin/bash -c") != std::string::npos);
        REQUIRE(fullCommand.find("sleep 0.200") != std::string::npos);
        REQUIRE(fullCommand.find("Output from sleep process") != std::string::npos);

        // Launch the process
        REQUIRE(runner.LaunchMpiProcess() == DCGM_ST_OK);

        // Verify process is running
        // Store the PID for verification
        std::optional<pid_t> processId = runner.GetMpiProcessPid();
        REQUIRE(processId.has_value());

        // Verify process exists in the system
        int killResult = kill(*processId, 0);
        REQUIRE(killResult == 0); // Process exists if kill returns 0 with signal 0

        // Record start time to verify Wait blocks
        auto startTime = std::chrono::steady_clock::now();

        // Wait for process to complete
        REQUIRE(runner.Wait() == DCGM_ST_OK);

        // Verify Wait blocked for at least close to the sleep duration
        auto endTime    = std::chrono::steady_clock::now();
        auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();

        // We expect the wait to block for at least close to the configured sleep duration.
        REQUIRE(durationMs >= 80);

        // Verify process has exited
        killResult = kill(*processId, 0);
        REQUIRE(killResult == -1); // Process should no longer exist
        REQUIRE(errno == ESRCH);   // No such process error

        // Check exit code
        auto exitCode = runner.GetMpiProcessExitCode();
        REQUIRE(exitCode.has_value());
        REQUIRE(*exitCode == 0); // Sleep should exit successfully
    }

    SECTION("PopulateResponse and SetOutputCallback functionality")
    {
        // Define a simple response structure to store extracted values
        struct TestResponse
        {
            int returnCode = -1;
        };

        // Create runner and configuration
        MpiRunnerTests runner;
        SleepConfig config { std::chrono::milliseconds(200) };

        // Set a custom output callback that extracts the return code from output
        runner.SetOutputCallback([](int fd, void *responseStruct, nodeInfoMap_t const &) {
            if (!responseStruct)
            {
                return DCGM_ST_BADPARAM;
            }

            auto *response = static_cast<TestResponse *>(responseStruct);

            int dupFd = dup(fd);
            if (dupFd < 0)
            {
                return DCGM_ST_FILE_IO_ERROR;
            }
            FILE *fp = fdopen(dupFd, "r");
            if (!fp)
            {
                close(dupFd);
                return DCGM_ST_FILE_IO_ERROR;
            }

            char *linePtr  = nullptr;
            size_t lineCap = 0;
            while (::getline(&linePtr, &lineCap, fp) != -1)
            {
                std::string outputString(linePtr);
                if (!outputString.empty() && outputString.back() == '\n')
                {
                    outputString.pop_back();
                }

                size_t pos = outputString.find("return code ");
                if (pos != std::string::npos)
                {
                    pos += strlen("return code ");
                    std::string valueStr = outputString.substr(pos);
                    try
                    {
                        response->returnCode = std::stoi(valueStr);
                    }
                    catch (std::exception const &e)
                    {
                        WARN("Failed to parse return code: {}" << e.what());
                    }
                }
            }
            free(linePtr);
            fclose(fp);
            return DCGM_ST_OK;
        });

        // Configure the command
        runner.ConstructMpiCommand(&config);

        // Launch the process
        REQUIRE(runner.LaunchMpiProcess() == DCGM_ST_OK);

        // Wait for the process to complete
        REQUIRE(runner.Wait() == DCGM_ST_OK);

        // Create response structure to receive parsed data
        TestResponse response;

        // Populate the response struct with output
        REQUIRE(runner.PopulateResponse(&response, nodeInfoMap_t()) == DCGM_ST_OK);

        // Verify callback properly extracted the return code
        REQUIRE(response.returnCode == 0);

        // Test with invalid parameter (null pointer)
        REQUIRE(runner.PopulateResponse(nullptr, nodeInfoMap_t()) == DCGM_ST_BADPARAM);
    }
}

SCENARIO("MpiRunner cancellation retains the child-process handle", "[DCGM-8160]")
{
    GIVEN("a runner with a fake child process")
    {
        FakeChildProcessCoreProxy coreProxy;
        TestMpiRunner runner(coreProxy);
        runner.ConfigureFakeCommand();

        REQUIRE(runner.LaunchMpiProcess() == DCGM_ST_OK);
        auto const processId = runner.GetMpiProcessPid();
        REQUIRE(processId.has_value());

        WHEN("cancellation is requested and the owning thread waits with a bound")
        {
            auto const stopResult = runner.RequestStopMpiProcess();
            auto const pidAtWait  = runner.GetMpiProcessPid();
            auto const waitResult = runner.Wait(3);

            THEN("the child is signaled without discarding its owned handle")
            {
                CHECK(stopResult == DCGM_ST_OK);
                CHECK(coreProxy.GetSpawnCount() == 1);
                CHECK(coreProxy.GetStopCount() == 1);
                CHECK(coreProxy.GetDestroyCount() == 0);
                CHECK(coreProxy.GetLastWaitTimeout() == 3);
                CHECK(pidAtWait == processId);
                CHECK(waitResult == DCGM_ST_CHILD_SIGNAL_RECEIVED);
                CHECK(runner.GetMpiProcessPid() == processId);
            }
        }
    }
}

SCENARIO("MpiRunner returns child-destruction failure after output redirection failure", "[DCGM-8160]")
{
    GIVEN("a spawned child whose output redirection and destruction both fail")
    {
        OutputRedirectFailureCoreProxy coreProxy { DCGM_ST_CHILD_NOT_KILLED };
        TestMpiRunner runner(coreProxy);
        runner.ConfigureFakeCommand();

        WHEN("launch fails while cleaning up the child")
        {
            auto const result = runner.LaunchMpiProcess();

            THEN("the destruction failure is returned after exactly one destruction attempt")
            {
                CHECK(result == DCGM_ST_CHILD_NOT_KILLED);
                CHECK(coreProxy.GetSpawnCount() == 1);
                CHECK(coreProxy.GetDestroyCount() == 1);
                CHECK_FALSE(runner.GetMpiProcessPid().has_value());
            }
        }
    }
}

SCENARIO("MpiRunner cancellation prevents a later child launch", "[DCGM-8160]")
{
    GIVEN("a runner canceled before command construction")
    {
        FakeChildProcessCoreProxy coreProxy;
        TestMpiRunner runner(coreProxy);

        WHEN("cancellation wins the race with child publication")
        {
            auto const stopResult   = runner.RequestStopMpiProcess();
            auto const launchResult = runner.LaunchMpiProcess();

            THEN("launch is rejected without publishing a child process")
            {
                CHECK(stopResult == DCGM_ST_OK);
                CHECK(launchResult == DCGM_ST_CHILD_SIGNAL_RECEIVED);
                CHECK(coreProxy.GetSpawnCount() == 0);
                CHECK_FALSE(runner.GetMpiProcessPid().has_value());
            }
        }
    }
}

SCENARIO("MpiRunner reports cancellation requested during output redirection", "[DCGM-8160]")
{
    GIVEN("a child whose output setup receives a failed cancellation request")
    {
        FakeChildProcessCoreProxy coreProxy(DCGM_ST_CHILD_NOT_KILLED);
        TestMpiRunner runner(coreProxy);
        runner.ConfigureFakeCommand();
        dcgmReturn_t requestResult { DCGM_ST_PENDING };
        coreProxy.SetOnStdOutHandleRequest([&] { requestResult = runner.RequestStopMpiProcess(); });

        WHEN("the launch owner reaches its success commit")
        {
            auto const launchResult = runner.LaunchMpiProcess();

            THEN("the failed cancellation result takes precedence over launch success")
            {
                CHECK(requestResult == DCGM_ST_CHILD_NOT_KILLED);
                CHECK(launchResult == DCGM_ST_CHILD_NOT_KILLED);
                CHECK(coreProxy.GetSpawnCount() == 1);
                CHECK(coreProxy.GetStopCount() == 1);
            }
        }
    }
}

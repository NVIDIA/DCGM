/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include <CommandLineArgUtils.hpp>
#include <DcgmStringHelpers.h>
#include <MnDiagMpiMnubergemmRunner.h>
#include <MnDiagMpiNvbandwidthRunner.h>
#include <MnDiagMpiNvloomRunner.h>
#include <MnDiagMpiRunner.h>
#include <MnDiagMpiRunnerAdapter.h>
#include <MnDiagMpiUbergemm2Runner.h>
#include <MnDiagStateMachine.h>
#include <MnDiagUbergemm2WorkloadBuilder.h>
#include <MnDiagWorkloadFile.h>
#include <ScopedEnvVars.hpp>
#include <ScopedFd.hpp>
#include <TempDir.hpp>
#include <TempFile.hpp>
#include <UniquePtrUtil.h>

#include <catch2/catch_test_macros.hpp>

#include <dcgm_errors.h>
#include <dcgm_structs.h>
#include <fmt/format.h>
#include <sys/mman.h>
#include <unistd.h>

#include "MockDcgmCoreProxy.h"

static constexpr uid_t UBERGEMM2_EFFECTIVE_UID = 0;

namespace
{

ScopedFd CreateMemFdFromString(std::string const &data)
{
    ScopedFd fd(memfd_create("test_data", 0));
    REQUIRE(write(fd.Get(), data.data(), data.size()) == static_cast<ssize_t>(data.size()));
    REQUIRE(lseek(fd.Get(), 0, SEEK_SET) != -1);
    return fd;
}

dcgmRunMnDiag_v2 CreateTestDiagStruct()
{
    dcgmRunMnDiag_v2 diagStruct = {};
    diagStruct.version          = dcgmRunMnDiag_version2;

    SafeCopyTo(diagStruct.hostList[0], "host1");
    SafeCopyTo(diagStruct.hostList[1], "host2");
    SafeCopyTo(diagStruct.hostList[2], "host3");

    SafeCopyTo(diagStruct.testParms[0], "mnubergemm.workload=GN");
    SafeCopyTo(diagStruct.testParms[1], "mnubergemm.time_to_run=300");
    SafeCopyTo(diagStruct.testParms[2], "mnubergemm.dynamic_adj");

    return diagStruct;
}

std::unique_ptr<dcgmMnDiagResponse_v2> CreateTestResponseStruct()
{
    auto responseUptr     = MakeUniqueZero<dcgmMnDiagResponse_v2>();
    responseUptr->version = dcgmMnDiagResponse_version2;
    return responseUptr;
}

} // namespace

class MnDiagMpiUbergemm2RunnerTestFixture
{
protected:
    explicit MnDiagMpiUbergemm2RunnerTestFixture(uid_t uid = UBERGEMM2_EFFECTIVE_UID)
        : m_mockCoreProxy(std::make_unique<MockDcgmCoreProxy>())
        , m_runner(*m_mockCoreProxy, uid)
    {
        m_runner.m_testBinaryPath.emplace("/fake/test/ubergemm2");
    }

    dcgmReturn_t MnDiagOutputCallback(int fd, void *responseStruct, nodeInfoMap_t const &nodeInfo)
    {
        return m_runner.MnDiagOutputCallback(fd, responseStruct, nodeInfo);
    }

    std::expected<void, dcgmReturn_t> ConstructMpiCommand(void const *params)
    {
        return m_runner.ConstructMpiCommand(params);
    }

    std::expected<std::optional<MnDiagWorkload>, dcgmReturn_t> PrepareWorkload(dcgmRunMnDiag_v2 const &params)
    {
        return m_runner.PrepareWorkload(params);
    }

    /** Prepare the workload, then construct the command, as the manager does. */
    std::expected<void, dcgmReturn_t> PrepareAndConstruct(dcgmRunMnDiag_v2 const &params)
    {
        if (auto workload = m_runner.PrepareWorkload(params); !workload.has_value())
        {
            return std::unexpected(workload.error());
        }
        return m_runner.ConstructMpiCommand(&params);
    }

    std::string GetLastCommand() const
    {
        return m_runner.GetLastCommand();
    }

    std::vector<std::string> GetLastCommandArgs() const
    {
        return m_runner.m_lastCommand;
    }

    void SetTestBinaryPath(std::string const &path)
    {
        m_runner.m_testBinaryPath.emplace(path);
    }

    void SetRoutingInterfaceResolver(MnDiagMpiRunner::RoutingInterfaceResolver resolver)
    {
        m_runner.SetRoutingInterfaceResolver(std::move(resolver));
    }

    std::unordered_map<std::string, std::string> const &GetSavedParamsMap() const
    {
        return m_runner.m_savedParamsMap;
    }

    std::unordered_map<std::string, std::string> GetDefaultParametersMap() const
    {
        return m_runner.GetDefaultParametersMap();
    }

    std::string_view GetTestPrefix() const
    {
        return m_runner.GetTestPrefix();
    }

    std::string_view GetLogFilePrefix() const
    {
        return m_runner.GetLogFilePrefix();
    }

    std::chrono::seconds GetStartupAllowance() const
    {
        return m_runner.GetStartupAllowance();
    }

private:
    std::unique_ptr<MockDcgmCoreProxy> m_mockCoreProxy;
    MnDiagMpiUbergemm2Runner m_runner;
};

/** Fixture variant for tests that need a non-default effective UID. */
class MnDiagMpiUbergemm2RunnerNonRootFixture : public MnDiagMpiUbergemm2RunnerTestFixture
{
protected:
    MnDiagMpiUbergemm2RunnerNonRootFixture()
        : MnDiagMpiUbergemm2RunnerTestFixture(1000)
    {}
};

/** Fixture for binary-path tests that need to control the CUDA version
 *  before runner construction.
 */
class MnDiagMpiUbergemm2RunnerBinaryPathFixture
{
protected:
    void Init(int cudaVersion, uid_t uid = UBERGEMM2_EFFECTIVE_UID)
    {
        m_mockCoreProxy = std::make_unique<MockDcgmCoreProxy>();
        m_mockCoreProxy->SetMockCudaVersion(cudaVersion);
        m_runner = std::make_unique<MnDiagMpiUbergemm2Runner>(*m_mockCoreProxy, uid);
    }

    dcgmReturn_t GetTestBinaryPath(std::string &path) const
    {
        return m_runner->GetTestBinaryPath(path);
    }

private:
    std::unique_ptr<MockDcgmCoreProxy> m_mockCoreProxy;
    std::unique_ptr<MnDiagMpiUbergemm2Runner> m_runner;
};

// ---------------------------------------------------------------------------
// Command construction
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: command contains json_input and CLI-only args")
{
    GIVEN("a diag struct with GN workload and 3 hosts")
    {
        auto diagStruct = CreateTestDiagStruct();
        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            PrepareAndConstruct(diagStruct);
            auto cmdArgs = GetLastCommandArgs();

            THEN("MPI arguments are present")
            {
                REQUIRE_FALSE(cmdArgs.empty());
                CHECK(CommandLineArgUtils::ContainsArg(cmdArgs, "--hostfile"));
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "-np") == "9");
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "--map-by") == "ppr:3:node");
            }

            THEN("the workload is not distributed by mpirun")
            {
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--preload-files"));
            }

            // relingo_ignore: MASTER_ADDR is a PyTorch/NCCL ecosystem env-var name.
            THEN("MASTER_ADDR is exported for TCP NCCL-ID transport")
            {
                REQUIRE(CommandLineArgUtils::ContainsArg(cmdArgs, "-x"));
                auto xArg = CommandLineArgUtils::ArgAfter(cmdArgs, "-x");
                CHECK(xArg == "MASTER_ADDR=host1"); // relingo_ignore
            }

            THEN("CLI-only params appear on the command line")
            {
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "--time_to_run") == "300");
            }

            THEN("flat workload params are NOT on the command line")
            {
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--workload"));
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--freq"));
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--duty"));
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--MM_sm_count"));
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--CE_type"));
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: --json_input is the absolute path of the prepared workload")
{
    GIVEN("a root-uid runner and a diag struct with GN workload")
    {
        auto diagStruct = CreateTestDiagStruct();
        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the workload is prepared and the MPI command is constructed")
        {
            auto workload = PrepareWorkload(diagStruct);
            auto result   = ConstructMpiCommand(&diagStruct);
            auto cmdArgs  = GetLastCommandArgs();

            THEN("the workload name matches the pattern and --json_input is /tmp/<name>")
            {
                REQUIRE(workload.has_value());
                REQUIRE(workload->has_value());
                REQUIRE(result.has_value());
                auto const &fileName = (*workload)->fileName;
                CHECK(MnDiagDetail::IsValidUbergemm2WorkloadFileName(fileName));
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "--json_input") == "/tmp/" + fileName);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerNonRootFixture,
                "MnDiagMpiUbergemm2Runner: --json_input does not depend on the session user")
{
    GIVEN("a runner for session UID 1000")
    {
        auto diagStruct = CreateTestDiagStruct();
        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the workload is prepared and the MPI command is constructed")
        {
            auto workload = PrepareWorkload(diagStruct);
            auto result   = ConstructMpiCommand(&diagStruct);
            auto cmdArgs  = GetLastCommandArgs();

            THEN("--json_input is /tmp/<name>")
            {
                REQUIRE(workload.has_value());
                REQUIRE(workload->has_value());
                REQUIRE(result.has_value());
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "--json_input") == "/tmp/" + (*workload)->fileName);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: workload content is the builder output for the merged params")
{
    GIVEN("a diag struct with GN workload, time_to_run, and dynamic_adj on 3 hosts with 3 GPUs each")
    {
        auto diagStruct = CreateTestDiagStruct();

        WHEN("the workload is prepared")
        {
            auto workload = PrepareWorkload(diagStruct);

            THEN("the content equals the JSON built from the defaults, user overrides, and snake link order")
            {
                std::unordered_map<std::string, std::string> const mergedJsonParams {
                    { "workload", "GN" },          { "CE_type", "H" },         { "MM_N", "0" },
                    { "CE_size", "200000" },       { "MM_type", "ST_ST_SSS" }, { "MM_M_per_sm", "32" },
                    { "freq", "10000" },           { "duty", "0.5" },          { "dynamic_adj", "" },
                    { "NET_link_order", "snake" },
                };
                auto config = DcgmNs::MnDiag::ParseFlatParamsToConfig(mergedJsonParams);
                REQUIRE(config.has_value());
                auto expected = DcgmNs::MnDiag::BuildUbergemm2WorkloadJson(*config);
                REQUIRE(expected.has_value());

                REQUIRE(workload.has_value());
                REQUIRE(workload->has_value());
                CHECK((*workload)->content == *expected);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: command construction requires a prepared workload")
{
    GIVEN("a valid diag struct and no prior PrepareWorkload call")
    {
        auto diagStruct = CreateTestDiagStruct();
        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            auto result = ConstructMpiCommand(&diagStruct);

            THEN("the result is DCGM_ST_BADPARAM and no command is produced")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK(result.error() == DCGM_ST_BADPARAM);
                CHECK(GetLastCommand().empty());
            }
        }
    }
}

TEST_CASE("Non-ubergemm2 runners need no workload file", "[mndiag]")
{
    MockDcgmCoreProxy coreProxy;
    auto const diagStruct = CreateTestDiagStruct();

    SECTION("mnubergemm")
    {
        MnDiagMpiMnubergemmRunner runner(coreProxy, UBERGEMM2_EFFECTIVE_UID);

        auto workload = runner.PrepareWorkload(diagStruct);

        REQUIRE(workload.has_value());
        CHECK_FALSE(workload->has_value());
    }

    SECTION("nvloom")
    {
        MnDiagMpiNvloomRunner runner(coreProxy, UBERGEMM2_EFFECTIVE_UID);

        auto workload = runner.PrepareWorkload(diagStruct);

        REQUIRE(workload.has_value());
        CHECK_FALSE(workload->has_value());
    }

    SECTION("nvbandwidth")
    {
        MnDiagMpiNvbandwidthRunner runner(coreProxy, UBERGEMM2_EFFECTIVE_UID);

        auto workload = runner.PrepareWorkload(diagStruct);

        REQUIRE(workload.has_value());
        CHECK_FALSE(workload->has_value());
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: JSON file contains valid workload definition")
{
    GIVEN("a diag struct with GN workload")
    {
        auto diagStruct = CreateTestDiagStruct();
        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the workload is prepared")
        {
            auto workload = PrepareWorkload(diagStruct);

            THEN("the workload contains GEMM and NCCL but not COPY")
            {
                REQUIRE(workload.has_value());
                REQUIRE(workload->has_value());
                auto const &jsonContent = (*workload)->content;
                CHECK(jsonContent.find("\"GEMM\"") != std::string::npos);
                CHECK(jsonContent.find("\"NCCL\"") != std::string::npos);
                CHECK(jsonContent.find("\"COPY\"") == std::string::npos);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: user param overrides are reflected in JSON")
{
    GIVEN("a diag struct with GC workload and custom freq")
    {
        auto diagStruct = CreateTestDiagStruct();
        SafeCopyTo(diagStruct.testParms[0], "mnubergemm.workload=GC");
        SafeCopyTo(diagStruct.testParms[1], "mnubergemm.time_to_run=600");
        SafeCopyTo(diagStruct.testParms[2], "mnubergemm.freq=20000");

        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            PrepareAndConstruct(diagStruct);
            auto cmdArgs = GetLastCommandArgs();
            REQUIRE_FALSE(cmdArgs.empty());

            THEN("time_to_run is on the command line")
            {
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "--time_to_run") == "600");
            }

            THEN("freq is in the JSON, not on the command line")
            {
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(cmdArgs, "--freq"));

                auto const &savedParams = GetSavedParamsMap();
                auto freqIt             = savedParams.find("freq");
                REQUIRE(freqIt != savedParams.end());
                CHECK(freqIt->second == "20000");
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: null parameters produce no command")
{
    GIVEN("no parameters")
    {
        WHEN("ConstructMpiCommand is called with nullptr")
        {
            ConstructMpiCommand(nullptr);

            THEN("the last command is empty")
            {
                CHECK(GetLastCommand().empty());
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: invalid version produces no command")
{
    GIVEN("a diag struct with an unsupported version")
    {
        auto diagStruct    = CreateTestDiagStruct();
        diagStruct.version = 9999;

        WHEN("the workload is prepared and the MPI command is constructed")
        {
            auto workload = PrepareWorkload(diagStruct);
            auto result   = ConstructMpiCommand(&diagStruct);

            THEN("both return DCGM_ST_BADPARAM and the last command is empty")
            {
                REQUIRE_FALSE(workload.has_value());
                CHECK(workload.error() == DCGM_ST_BADPARAM);
                REQUIRE_FALSE(result.has_value());
                CHECK(result.error() == DCGM_ST_BADPARAM);
                CHECK(GetLastCommand().empty());
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: invalid parameter prefix returns BADPARAM")
{
    GIVEN("a diag struct whose params use the wrong prefix")
    {
        auto diagStruct = CreateTestDiagStruct();
        SafeCopyTo(diagStruct.testParms[0], "nvloom.time_to_run=300");

        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the workload is prepared and the MPI command is constructed")
        {
            auto workload = PrepareWorkload(diagStruct);
            auto result   = ConstructMpiCommand(&diagStruct);

            THEN("both return DCGM_ST_BADPARAM and no command is produced")
            {
                REQUIRE_FALSE(workload.has_value());
                CHECK(workload.error() == DCGM_ST_BADPARAM);
                REQUIRE_FALSE(result.has_value());
                CHECK(result.error() == DCGM_ST_BADPARAM);
                CHECK(GetLastCommand().empty());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Default parameters
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: defaults produce valid GC JSON workload")
{
    GIVEN("a minimal diag struct with a single host and no explicit params")
    {
        dcgmRunMnDiag_v2 diagStruct = {};
        diagStruct.version          = dcgmRunMnDiag_version2;
        SafeCopyTo(diagStruct.hostList[0], "host1");

        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            auto result  = PrepareAndConstruct(diagStruct);
            auto cmdArgs = GetLastCommandArgs();
            REQUIRE(result.has_value());
            REQUIRE_FALSE(cmdArgs.empty());

            THEN("the merged parameters do not include the unsupported MM_sm_count")
            {
                CHECK_FALSE(GetSavedParamsMap().contains("MM_sm_count"));
            }

            THEN("default time_to_run is 3600")
            {
                CHECK(CommandLineArgUtils::ArgAfter(cmdArgs, "--time_to_run") == "3600");
            }

            THEN("JSON has GEMM and COPY streams but not NCCL")
            {
                auto workload = PrepareWorkload(diagStruct);
                REQUIRE(workload.has_value());
                REQUIRE(workload->has_value());
                auto const &jsonContent = (*workload)->content;
                CHECK(jsonContent.find("GEMM") != std::string::npos);
                CHECK(jsonContent.find("COPY") != std::string::npos);
                CHECK(jsonContent.find("NCCL") == std::string::npos);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: default parameters omit the unsupported MM_sm_count")
{
    GIVEN("the runner's default parameter map")
    {
        auto defaults = GetDefaultParametersMap();

        THEN("MM_sm_count is absent while the other GEMM defaults remain")
        {
            CHECK_FALSE(defaults.contains("MM_sm_count"));
            CHECK(defaults.at("workload") == "GC");
            CHECK(defaults.at("MM_type") == "ST_ST_SSS");
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: user-supplied MM_sm_count returns BADPARAM")
{
    GIVEN("a diag struct that sets mnubergemm.MM_sm_count")
    {
        auto diagStruct = CreateTestDiagStruct();
        SafeCopyTo(diagStruct.testParms[3], "mnubergemm.MM_sm_count=144");

        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            auto result = ConstructMpiCommand(&diagStruct);

            THEN("it returns DCGM_ST_BADPARAM and no command is produced")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK(result.error() == DCGM_ST_BADPARAM);
                CHECK(GetLastCommand().empty());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AdjustParamsMap
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: odd process count injects NET_link_order=snake")
{
    GIVEN("a single-host diag struct with N in the workload")
    {
        auto diagStruct = CreateTestDiagStruct();
        for (int i = 0; i < DCGM_MNDIAG_MAX_NUM_HOSTS; i++)
        {
            diagStruct.hostList[i][0] = '\0';
        }
        SafeCopyTo(diagStruct.hostList[0], "single-host");

        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            PrepareAndConstruct(diagStruct);

            THEN("NET_link_order is set to snake")
            {
                auto const &savedParams = GetSavedParamsMap();
                auto it                 = savedParams.find("NET_link_order");
                REQUIRE(it != savedParams.end());
                CHECK(it->second == "snake");
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: even process count keeps user NET_link_order")
{
    GIVEN("a two-host diag struct with user-specified NET_link_order=pair")
    {
        auto diagStruct = CreateTestDiagStruct();
        for (int i = 0; i < DCGM_MNDIAG_MAX_NUM_HOSTS; i++)
        {
            diagStruct.hostList[i][0] = '\0';
        }
        SafeCopyTo(diagStruct.hostList[0], "host1");
        SafeCopyTo(diagStruct.hostList[1], "host2");
        SafeCopyTo(diagStruct.testParms[0], "mnubergemm.NET_link_order=pair");
        SafeCopyTo(diagStruct.testParms[1], "");

        ScopedEnvVars envVars("DCGM_MNDIAG_MPIRUN_PATH", "/usr/bin/test_mpirun");

        WHEN("the MPI command is constructed")
        {
            PrepareAndConstruct(diagStruct);

            THEN("NET_link_order remains pair")
            {
                auto const &savedParams = GetSavedParamsMap();
                auto it                 = savedParams.find("NET_link_order");
                REQUIRE(it != savedParams.end());
                CHECK(it->second == "pair");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Output parsing
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: parses info and error messages per entity")
{
    GIVEN("output with info and error messages from two hosts")
    {
        auto responseStruct = CreateTestResponseStruct();

        std::string output = "MNUB 0 node1 0 [I] some info message\n"
                             "MNUB 1 node1 1 [I] another info message\n"
                             "MNUB 2 node2 0 [I] third info message\n"
                             "MNUB 3 node2 1 [E] CUDA Error: illegal memory access\n";

        auto dataFd = CreateMemFdFromString(output);

        nodeInfoMap_t nodeInfo;
        nodeInfo["node1"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };
        nodeInfo["node2"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfo);

            THEN("overall result is FAIL with correct host/entity/error counts")
            {
                REQUIRE(result == DCGM_ST_OK);
                REQUIRE(responseStruct->numTests == 1);
                CHECK(std::string(responseStruct->tests[0].name) == "MNUBERGEMM");
                CHECK(responseStruct->tests[0].result == DCGM_DIAG_RESULT_FAIL);
                CHECK(responseStruct->numHosts == 2);
                CHECK(responseStruct->numResults == 4);
                CHECK(responseStruct->numErrors == 1);
            }

            THEN("the error is attributed to node2 GPU 1")
            {
                REQUIRE(responseStruct->numErrors == 1);
                std::string hostname = responseStruct->hosts[responseStruct->errors[0].hostId].hostname;
                CHECK(hostname == "node2");
                CHECK(responseStruct->errors[0].entity.entityId == 1);
                CHECK(std::string_view(responseStruct->errors[0].msg).find("CUDA Error") != std::string_view::npos);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: empty output with no expected hosts passes")
{
    GIVEN("empty output and no expected hosts")
    {
        auto responseStruct = CreateTestResponseStruct();
        auto dataFd         = CreateMemFdFromString("");

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfoMap_t());

            THEN("result is PASS with zero entities")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(responseStruct->tests[0].result == DCGM_DIAG_RESULT_PASS);
                CHECK(responseStruct->numHosts == 0);
                CHECK(responseStruct->numResults == 0);
                CHECK(responseStruct->numErrors == 0);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: empty output with expected hosts fails")
{
    GIVEN("empty output but expected hosts in node info")
    {
        auto responseStruct = CreateTestResponseStruct();
        auto dataFd         = CreateMemFdFromString("");

        nodeInfoMap_t nodeInfo;
        nodeInfo["expected-host"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfo);

            THEN("result is FAIL with a 'No hosts detected' error")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(responseStruct->tests[0].result == DCGM_DIAG_RESULT_FAIL);
                REQUIRE(responseStruct->numErrors == 1);
                CHECK(std::string_view(responseStruct->errors[0].msg).find("No hosts detected")
                      != std::string_view::npos);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: info-only output passes")
{
    GIVEN("output with only info messages")
    {
        auto responseStruct = CreateTestResponseStruct();

        std::string output = "MNUB 0 test-host 0 [I] startup complete\n"
                             "MNUB 1 test-host 1 [I] running workload\n";

        auto dataFd = CreateMemFdFromString(output);

        nodeInfoMap_t nodeInfo;
        nodeInfo["test-host"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfo);

            THEN("result is PASS with no errors")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(responseStruct->tests[0].result == DCGM_DIAG_RESULT_PASS);
                CHECK(responseStruct->numHosts == 1);
                CHECK(responseStruct->numResults == 2);
                CHECK(responseStruct->numErrors == 0);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: multiple errors on different hosts")
{
    GIVEN("output with errors from two different hosts")
    {
        auto responseStruct = CreateTestResponseStruct();

        std::string output = "MNUB 0 host-a 0 [I] info msg\n"
                             "MNUB 1 host-a 1 [E] NCCL Error: not initialized\n"
                             "MNUB 2 host-b 0 [E] CUDA Error: device not found\n"
                             "MNUB 3 host-b 1 [I] info msg\n";

        auto dataFd = CreateMemFdFromString(output);

        nodeInfoMap_t nodeInfo;
        nodeInfo["host-a"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };
        nodeInfo["host-b"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfo);

            THEN("result is FAIL with 2 errors and correct pass/fail counts")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(responseStruct->tests[0].result == DCGM_DIAG_RESULT_FAIL);
                CHECK(responseStruct->numHosts == 2);
                CHECK(responseStruct->numResults == 4);
                CHECK(responseStruct->numErrors == 2);

                unsigned int passCount = 0;
                unsigned int failCount = 0;
                for (unsigned int i = 0; i < responseStruct->numResults; i++)
                {
                    if (responseStruct->results[i].result == DCGM_DIAG_RESULT_PASS)
                    {
                        passCount++;
                    }
                    else
                    {
                        failCount++;
                    }
                }
                CHECK(passCount == 2);
                CHECK(failCount == 2);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: interleaved MPI timestamps are handled")
{
    GIVEN("output with various MPI timestamp prefixes")
    {
        auto responseStruct = CreateTestResponseStruct();

        std::string output = "Wed Sep 17 12:00:00 2026<stdout>:MNUB 0 node1 0 [I] timestamped info\n"
                             "MNUB 1 node1 1 [E] plain error\n"
                             "[2026-09-17 12:00:01.123] MNUB 2 node2 0 [I] bracket timestamp\n";

        auto dataFd = CreateMemFdFromString(output);

        nodeInfoMap_t nodeInfo;
        nodeInfo["node1"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };
        nodeInfo["node2"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfo);

            THEN("all messages are parsed correctly")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(responseStruct->numHosts == 2);
                CHECK(responseStruct->numResults == 3);
                CHECK(responseStruct->numErrors == 1);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: ANSI escape codes are stripped")
{
    GIVEN("output with ANSI color codes")
    {
        auto responseStruct = CreateTestResponseStruct();

        std::string output = "\x1B[31mMNUB 0 node1 0 [E] colored error\x1B[0m\n"
                             "MNUB 1 node1 1 [I] normal info\n";

        auto dataFd = CreateMemFdFromString(output);

        nodeInfoMap_t nodeInfo;
        nodeInfo["node1"] = { .dcgmVersion = "4.0.0", .driverVersion = "590.0" };

        WHEN("the output is parsed")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), responseStruct.get(), nodeInfo);

            THEN("messages are parsed and the error text is preserved")
            {
                REQUIRE(result == DCGM_ST_OK);
                CHECK(responseStruct->numResults == 2);
                CHECK(responseStruct->numErrors == 1);
                CHECK(std::string_view(responseStruct->errors[0].msg).find("colored error") != std::string_view::npos);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture, "MnDiagMpiUbergemm2Runner: null response struct returns BADPARAM")
{
    GIVEN("a null response struct pointer")
    {
        auto dataFd = CreateMemFdFromString("test output");

        WHEN("the output callback is invoked")
        {
            dcgmReturn_t result = MnDiagOutputCallback(dataFd.Get(), nullptr, nodeInfoMap_t());

            THEN("the result is DCGM_ST_BADPARAM")
            {
                CHECK(result == DCGM_ST_BADPARAM);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Binary paths
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerBinaryPathFixture,
                "MnDiagMpiUbergemm2Runner: custom binary path via environment variable")
{
    GIVEN("DCGM_MNDIAG_UBERGEMM2_PATH set to /bin/true")
    {
        std::string customPath = "/bin/true";
        ScopedEnvVars envVars(MnDiagConstants::ENV_UBERGEMM2_PATH.data(), customPath);
        Init(13000);

        WHEN("the binary path is resolved")
        {
            std::string path;
            dcgmReturn_t result = GetTestBinaryPath(path);

            THEN("the custom path is used")
            {
                CHECK(result == DCGM_ST_OK);
                CHECK(path == customPath);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerBinaryPathFixture,
                "MnDiagMpiUbergemm2Runner: default path resolves to cuda13/bin/ubergemm2")
{
    GIVEN("no environment override and CUDA version 13")
    {
        ScopedEnvVars envVars(MnDiagConstants::ENV_UBERGEMM2_PATH.data(), std::nullopt);
        Init(13000);

        WHEN("the binary path is resolved")
        {
            std::string path;
            dcgmReturn_t result = GetTestBinaryPath(path);

            THEN("the path uses the bin/ layout, not the plugins/ layout")
            {
                CHECK(result == DCGM_ST_OK);
                CHECK(path.find("cuda13/bin/ubergemm2") != std::string::npos);
                CHECK(path.find("/plugins/") == std::string::npos);
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerBinaryPathFixture,
                "MnDiagMpiUbergemm2Runner: CUDA version 0 with no env override fails")
{
    GIVEN("no environment override and CUDA version 0")
    {
        ScopedEnvVars envVars(MnDiagConstants::ENV_UBERGEMM2_PATH.data(), std::nullopt);
        Init(0);

        WHEN("the binary path is resolved")
        {
            std::string path;
            dcgmReturn_t result = GetTestBinaryPath(path);

            THEN("the result is NO_DATA and path is empty")
            {
                CHECK(result == DCGM_ST_NO_DATA);
                CHECK(path.empty());
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerBinaryPathFixture,
                "MnDiagMpiUbergemm2Runner: non-existent custom path falls back to default")
{
    GIVEN("a non-existent custom path in the environment")
    {
        ScopedEnvVars envVars(MnDiagConstants::ENV_UBERGEMM2_PATH.data(), "/nonexistent/path/ubergemm2");
        Init(13000);

        WHEN("the binary path is resolved")
        {
            std::string path;
            dcgmReturn_t result = GetTestBinaryPath(path);

            THEN("it falls back to the default bin/ubergemm2 path")
            {
                CHECK(result == DCGM_ST_OK);
                CHECK(path.find("cuda13/bin/ubergemm2") != std::string::npos);
                CHECK(path.find("/plugins/") == std::string::npos);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test prefix and log prefix
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: test prefix is mnubergemm for backward compatibility")
{
    GIVEN("a default runner")
    {
        THEN("GetTestPrefix returns mnubergemm.")
        {
            CHECK(GetTestPrefix() == "mnubergemm.");
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: log prefix distinguishes from mnubergemm")
{
    GIVEN("a default runner")
    {
        THEN("GetLogFilePrefix returns mndiag_ubergemm2")
        {
            CHECK(GetLogFilePrefix() == "mndiag_ubergemm2");
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: startup allowance covers a cold CUDA JIT cache")
{
    GIVEN("a default runner")
    {
        THEN("GetStartupAllowance returns 180 seconds")
        {
            CHECK(GetStartupAllowance() == std::chrono::seconds(180));
        }
    }
}

TEST_CASE("Non-ubergemm2 runners use the default startup allowance", "[mndiag]")
{
    MockDcgmCoreProxy coreProxy;
    constexpr auto defaultAllowance = MnDiagStateMachine::TimeoutValues::DEFAULT_STARTUP_ALLOWANCE_SEC;
    STATIC_REQUIRE(defaultAllowance == std::chrono::seconds(60));

    SECTION("mnubergemm")
    {
        MnDiagMpiMnubergemmRunner runner(coreProxy, UBERGEMM2_EFFECTIVE_UID);

        CHECK(runner.GetStartupAllowance() == defaultAllowance);
    }

    SECTION("nvloom")
    {
        MnDiagMpiNvloomRunner runner(coreProxy, UBERGEMM2_EFFECTIVE_UID);

        CHECK(runner.GetStartupAllowance() == defaultAllowance);
    }

    SECTION("nvbandwidth")
    {
        MnDiagMpiNvbandwidthRunner runner(coreProxy, UBERGEMM2_EFFECTIVE_UID);

        CHECK(runner.GetStartupAllowance() == defaultAllowance);
    }
}

SCENARIO("MnDiagMpiRunnerAdapter: forwards the adapted runner's startup allowance", "[mndiag]")
{
    MockDcgmCoreProxy coreProxy;

    GIVEN("an adapter wrapping an ubergemm2 runner")
    {
        MnDiagMpiRunnerAdapter adapter(std::make_unique<MnDiagMpiUbergemm2Runner>(coreProxy, UBERGEMM2_EFFECTIVE_UID));

        THEN("the adapter reports the ubergemm2 allowance")
        {
            CHECK(adapter.GetStartupAllowance() == std::chrono::seconds(180));
        }
    }

    GIVEN("an adapter wrapping an mnubergemm runner")
    {
        MnDiagMpiRunnerAdapter adapter(std::make_unique<MnDiagMpiMnubergemmRunner>(coreProxy, UBERGEMM2_EFFECTIVE_UID));

        THEN("the adapter reports the default allowance")
        {
            CHECK(adapter.GetStartupAllowance() == MnDiagStateMachine::TimeoutValues::DEFAULT_STARTUP_ALLOWANCE_SEC);
        }
    }
}

// ---------------------------------------------------------------------------
// User info / run-as-root
// ---------------------------------------------------------------------------

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerTestFixture,
                "MnDiagMpiUbergemm2Runner: root uid with env var adds --allow-run-as-root")
{
    GIVEN("a root-uid runner with ALLOW_RUN_AS_ROOT set")
    {
        auto diagStruct = CreateTestDiagStruct();

        ScopedEnvVars envVars({
            { MnDiagConstants::ENV_ALLOW_RUN_AS_ROOT.data(), "1" },
            { MnDiagConstants::ENV_MPIRUN_PATH.data(), "/usr/bin/test_mpirun" },
        });

        WHEN("the MPI command is constructed")
        {
            PrepareAndConstruct(diagStruct);
            auto args = GetLastCommandArgs();

            THEN("--allow-run-as-root is present")
            {
                REQUIRE_FALSE(args.empty());
                CHECK(CommandLineArgUtils::ContainsArg(args, "--allow-run-as-root"));
            }
        }
    }
}

SCENARIO_METHOD(MnDiagMpiUbergemm2RunnerNonRootFixture,
                "MnDiagMpiUbergemm2Runner: non-root uid does not add --allow-run-as-root")
{
    GIVEN("a non-root-uid runner")
    {
        auto diagStruct = CreateTestDiagStruct();

        ScopedEnvVars envVars({
            { MnDiagConstants::ENV_ALLOW_RUN_AS_ROOT.data(), "1" },
            { MnDiagConstants::ENV_MPIRUN_PATH.data(), "/usr/bin/test_mpirun" },
        });

        WHEN("the MPI command is constructed")
        {
            PrepareAndConstruct(diagStruct);
            auto args = GetLastCommandArgs();

            THEN("--allow-run-as-root is NOT present")
            {
                REQUIRE_FALSE(args.empty());
                CHECK_FALSE(CommandLineArgUtils::ContainsArg(args, "--allow-run-as-root"));
            }
        }
    }
}

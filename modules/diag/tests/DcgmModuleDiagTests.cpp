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

#include <DcgmDiagResponseWrapper.h>
#include <DcgmModuleDiag.h>
#include <DcgmStringHelpers.h>
#include <ScopedEnvVars.hpp>
#include <TempDir.hpp>
#include <dcgm_core_communication.h>
#include <dcgm_core_structs.h>

#include "DiagResourceReservationTestHelpers.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstring>
#include <memory>

extern "C" DCGM_PUBLIC_API DcgmModule *dcgm_alloc_module_instance(dcgmCoreCallbacks_t *dcc);
extern "C" DCGM_PUBLIC_API void dcgm_free_module_instance(DcgmModule *freeMe);
extern "C" DCGM_PUBLIC_API dcgmReturn_t dcgm_module_process_message(DcgmModule *module,
                                                                    dcgm_module_command_header_t *moduleCommand);

namespace
{
dcgmCoreCallbacks_t MakeCallbacks()
{
    return { .version  = dcgmCoreCallbacks_version,
             .postfunc = [](dcgm_module_command_header_t *, void *) -> dcgmReturn_t { return DCGM_ST_OK; },
             .poster     = nullptr,
             .loggerfunc = [](void const *) { /* do nothing */ } };
}

void PopulateDiagHeader(dcgm_module_command_header_t &header, unsigned int subCommand, unsigned int version)
{
    header.moduleId   = DcgmModuleIdDiag;
    header.subCommand = subCommand;
    header.version    = version;
}

void PopulateCoreHeader(dcgm_module_command_header_t &header, unsigned int subCommand, unsigned int version)
{
    header.moduleId   = DcgmModuleIdCore;
    header.subCommand = subCommand;
    header.version    = version;
}

template <typename T>
struct RunDiagVersion;

template <>
struct RunDiagVersion<dcgmRunDiag_v12>
{
    static constexpr unsigned int value = dcgmRunDiag_version12;
};

template <>
struct RunDiagVersion<dcgmRunDiag_v10>
{
    static constexpr unsigned int value = dcgmRunDiag_version10;
};

template <>
struct RunDiagVersion<dcgmRunDiag_v9>
{
    static constexpr unsigned int value = dcgmRunDiag_version9;
};

template <>
struct RunDiagVersion<dcgmRunDiag_v8>
{
    static constexpr unsigned int value = dcgmRunDiag_version8;
};

template <>
struct RunDiagVersion<dcgmRunDiag_v7>
{
    static constexpr unsigned int value = dcgmRunDiag_version7;
};

template <typename T>
void PopulateNoOpRunDiag(T &runDiag)
{
    runDiag.version  = RunDiagVersion<T>::value;
    runDiag.groupId  = DCGM_GROUP_NULL;
    runDiag.validate = DCGM_POLICY_VALID_NONE;
}

template <typename Msg>
void PopulateNoOpRunMessage(Msg &msg, unsigned int msgVersion)
{
    PopulateDiagHeader(msg.header, DCGM_DIAG_SR_RUN, msgVersion);
    msg.action = DCGM_POLICY_ACTION_NONE;
    PopulateNoOpRunDiag(msg.runDiag);
}

template <typename Msg>
dcgmReturn_t ProcessNoOpRunMessage(DcgmModuleDiag &diagModule, unsigned int msgVersion)
{
    auto msg = std::make_unique<Msg>();
    PopulateNoOpRunMessage(*msg, msgVersion);
    return diagModule.ProcessMessage(&msg->header);
}

} //namespace

class DcgmModuleDiagStaleResponseTestFixture
{
protected:
    TempDir tempDir                 = TempDir::Random("diag-stale-");
    unsigned int profileLookupCalls = 0;
    dcgmReturn_t reservationStatus  = DCGM_ST_OK;
    dcgmCoreCallbacks_t callbacks {
        .version  = dcgmCoreCallbacks_version,
        .postfunc = [](dcgm_module_command_header_t *header, void *poster) -> dcgmReturn_t {
            auto &fixture = *static_cast<DcgmModuleDiagStaleResponseTestFixture *>(poster);
            if (header->subCommand == DcgmCoreReqIdGetConfiguredLogFilePath)
            {
                auto &query = *std::bit_cast<dcgmCoreGetConfiguredLogFilePath_v1 *>(header);
                SafeCopyTo(query.logFile, (fixture.tempDir.Path() / "hostengine.log").c_str());
                return DCGM_ST_OK;
            }
            if (header->subCommand == DcgmCoreReqGetServiceAccount)
            {
                return DCGM_ST_OK;
            }
            if (header->subCommand == DcgmCoreReqIdResourceReserve)
            {
                auto &request          = *reinterpret_cast<dcgmCoreResourceReserve_t *>(header);
                request.response.ret   = fixture.reservationStatus;
                request.response.token = 4242;
                return DCGM_ST_OK;
            }
            if (header->subCommand == DcgmCoreReqIdResourceFree)
            {
                reinterpret_cast<dcgmCoreResourceFree_t *>(header)->ret = DCGM_ST_OK;
                return DCGM_ST_OK;
            }
            if (header->subCommand == DcgmCoreReqPopulateMigHierarchy)
            {
                auto &query                     = *reinterpret_cast<dcgmCoreGetGpuInstanceHierarchy_t *>(header);
                query.response.count            = 1;
                auto &instance                  = query.response.entityList[0];
                instance.entity.entityGroupId   = DCGM_FE_GPU_I;
                instance.entity.entityId        = 100;
                instance.parent.entityGroupId   = DCGM_FE_GPU;
                instance.parent.entityId        = 0;
                instance.info.nvmlProfileSlices = 1;
                return DCGM_ST_OK;
            }
            if (header->subCommand == DcgmCoreReqIdSendModuleCommand)
            {
                ++fixture.profileLookupCalls;
                auto &request  = *reinterpret_cast<dcgmCoreSendModuleCommand_t *>(header);
                auto &message  = *reinterpret_cast<dcgm_core_msg_get_full_gpu_mig_profile_names_v1 *>(request.command);
                message.cmdRet = DCGM_ST_OK;
                message.profiles.count             = 1;
                message.profiles.fullGpuSliceCount = 7;
                SafeCopyTo(message.profiles.names[0], "MIG 7g.80gb");
                request.response = DCGM_ST_OK;
                return DCGM_ST_OK;
            }
            return DCGM_ST_NOT_SUPPORTED;
        },
        .poster     = this,
        .loggerfunc = [](void const *) {}
    };
    DcgmModuleDiag module { callbacks };
    std::unique_ptr<dcgm_diag_msg_run_v12> message = std::make_unique<dcgm_diag_msg_run_v12>();
    DcgmDiagResponseWrapper response;
    std::string const original = "GPU 0's MIG configuration is incompatible with the diagnostic because it prevents "
                                 "access to the entire GPU.";

    DcgmModuleDiagStaleResponseTestFixture()
    {
        PopulateNoOpRunMessage(*message, dcgm_diag_msg_run_version12);
        REQUIRE(response.SetVersion(&message->diagResponse) == DCGM_ST_OK);
        response.RecordSystemError(original);
    }
};

SCENARIO_METHOD(DcgmModuleDiagStaleResponseTestFixture,
                "DcgmModuleDiag: preserves seeded errors when the current request produces no response")
{
    dcgmReturn_t expected = DCGM_ST_OK;
    SECTION("a no-op request")
    {}
    SECTION("resource reservation fails")
    {
        reservationStatus = DCGM_ST_IN_USE;
        expected          = DCGM_ST_IN_USE;
    }
    SECTION("entity parsing fails before NVVS runs")
    {
        message->runDiag.validate = DCGM_POLICY_VALID_SV_SHORT;
        SafeCopyTo(message->runDiag.entityIds, "invalid");
        expected = DCGM_ST_BADPARAM;
    }
    auto const result = module.ProcessMessage(&message->header);
    CHECK(result == expected);
    CHECK(response.GetSystemErr() == original);
    CHECK(profileLookupCalls == 0);
}

TEST_CASE("DcgmModuleDiag::ProcessMessage rejects null moduleCommand")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    WHEN("a null command is processed")
    {
        auto const result = diagModule.ProcessMessage(nullptr);

        THEN("bad parameter is returned")
        {
            CHECK(result == DCGM_ST_BADPARAM);
        }
    }
}

TEST_CASE("DcgmModuleDiag::ProcessMessage rejects mismatched moduleId")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    dcgm_module_command_header_t header {};
    header.moduleId = DcgmModuleIdNvSwitch;

    WHEN("a command for another module is processed")
    {
        auto const result = diagModule.ProcessMessage(&header);

        THEN("bad parameter is returned")
        {
            CHECK(result == DCGM_ST_BADPARAM);
        }
    }
}

TEST_CASE("DcgmModuleDiag::ProcessMessage handles routing and pause branches")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    WHEN("a diag command with an unknown subcommand is processed")
    {
        dcgm_module_command_header_t header {};
        PopulateDiagHeader(header, DCGM_DIAG_SR_COUNT + 10, 1);
        auto const result = diagModule.ProcessMessage(&header);

        THEN("function not found is returned")
        {
            CHECK(result == DCGM_ST_FUNCTION_NOT_FOUND);
        }
    }

    WHEN("a core command with an unknown subcommand is processed")
    {
        dcgm_module_command_header_t header {};
        PopulateCoreHeader(header, DCGM_CORE_SR_MARK_MODULES_RELOADABLE + 10, 1);
        auto const result = diagModule.ProcessMessage(&header);

        THEN("function not found is returned")
        {
            CHECK(result == DCGM_ST_FUNCTION_NOT_FOUND);
        }
    }

    WHEN("the module is paused before a run command is processed")
    {
        dcgm_core_msg_pause_resume_t pauseMsg {};
        PopulateCoreHeader(pauseMsg.header, DCGM_CORE_SR_PAUSE_RESUME, dcgm_core_msg_pause_resume_version);
        pauseMsg.pause = true;

        REQUIRE(diagModule.ProcessMessage(&pauseMsg.header) == DCGM_ST_OK);

        dcgm_module_command_header_t runHeader {};
        PopulateDiagHeader(runHeader, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version);

        auto const result = diagModule.ProcessMessage(&runHeader);

        THEN("paused is returned")
        {
            CHECK(result == DCGM_ST_PAUSED);
        }
    }


    SECTION("pause resume can re-enable run routing")
    {
        dcgm_core_msg_pause_resume_t pauseMsg {};
        PopulateCoreHeader(pauseMsg.header, DCGM_CORE_SR_PAUSE_RESUME, dcgm_core_msg_pause_resume_version);
        pauseMsg.pause = true;

        dcgm_core_msg_pause_resume_t resumeMsg {};
        PopulateCoreHeader(resumeMsg.header, DCGM_CORE_SR_PAUSE_RESUME, dcgm_core_msg_pause_resume_version);
        resumeMsg.pause = false;

        REQUIRE(diagModule.ProcessMessage(&pauseMsg.header) == DCGM_ST_OK);
        REQUIRE(diagModule.ProcessMessage(&resumeMsg.header) == DCGM_ST_OK);

        dcgm_module_command_header_t runHeader {};
        PopulateDiagHeader(runHeader, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version - 1);

        CHECK(diagModule.ProcessMessage(&runHeader) == DCGM_ST_VER_MISMATCH);
    }

    SECTION("core lifecycle messages are accepted without a running diagnostic")
    {
        dcgm_core_msg_client_disconnect_t disconnect {};
        PopulateCoreHeader(disconnect.header, DCGM_CORE_SR_CLIENT_DISCONNECT, dcgm_core_msg_client_disconnect_version);
        disconnect.connectionId = 7;

        dcgm_core_msg_attach_gpus_t attach {};
        PopulateCoreHeader(attach.header, DCGM_CORE_SR_ATTACH_GPUS, dcgm_core_msg_attach_gpus_version);

        dcgm_core_msg_detach_gpus_t detach {};
        PopulateCoreHeader(detach.header, DCGM_CORE_SR_DETACH_GPUS, dcgm_core_msg_detach_gpus_version);

        CHECK(diagModule.ProcessMessage(&disconnect.header) == DCGM_ST_OK);
        CHECK(diagModule.ProcessMessage(&attach.header) == DCGM_ST_OK);
        CHECK(diagModule.ProcessMessage(&detach.header) == DCGM_ST_OK);
    }

    SECTION("heartbeat and stop messages are no-ops when no diagnostic is registered")
    {
        dcgm_core_msg_diag_send_heartbeat_t heartbeat {};
        PopulateDiagHeader(heartbeat.header, DCGM_DIAG_SR_SEND_HEARTBEAT, dcgm_core_msg_diag_send_heartbeat_version);
        heartbeat.header.connectionId = 9;

        dcgm_diag_msg_stop_t stop {};
        PopulateDiagHeader(stop.header, DCGM_DIAG_SR_STOP, dcgm_diag_msg_stop_version);

        CHECK(diagModule.ProcessMessage(&heartbeat.header) == DCGM_ST_OK);
        CHECK(diagModule.ProcessMessage(&stop.header) == DCGM_ST_OK);
    }

    SECTION("logging severity notifications are routed as accepted core messages")
    {
        dcgm_core_msg_logging_changed_t logging {};
        PopulateCoreHeader(logging.header, DCGM_CORE_SR_LOGGING_CHANGED, dcgm_core_msg_logging_changed_version);

        CHECK(diagModule.ProcessMessage(&logging.header) == DCGM_ST_OK);
    }
}

TEST_CASE("DcgmModuleDiag::ProcessMessage rejects unsupported run version")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    dcgm_module_command_header_t header {};
    PopulateDiagHeader(header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version - 1);

    WHEN("a run command has an unsupported version")
    {
        auto const result = diagModule.ProcessMessage(&header);

        THEN("version mismatch is returned")
        {
            CHECK(result == DCGM_ST_VER_MISMATCH);
        }
    }
}

TEST_CASE("DcgmModuleDiag::ProcessMessage routes no-op run requests for supported versions")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    // This covers supported-version routing through ProcessRun(). Conversion correctness needs an
    // interceptable DcgmDiagManager path because ProcessRun() passes upgraded requests internally.
    WHEN("a version 14 no-op run command is processed")
    {
        CHECK(ProcessNoOpRunMessage<dcgm_diag_msg_run_v14>(diagModule, dcgm_diag_msg_run_version14) == DCGM_ST_OK);
    }

    WHEN("a version 12 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v12>(diagModule, dcgm_diag_msg_run_version12);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 11 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v11>(diagModule, dcgm_diag_msg_run_version11);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 10 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v10>(diagModule, dcgm_diag_msg_run_version10);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 9 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v9>(diagModule, dcgm_diag_msg_run_version9);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 8 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v8>(diagModule, dcgm_diag_msg_run_version8);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 7 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v7>(diagModule, dcgm_diag_msg_run_version7);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 6 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v6>(diagModule, dcgm_diag_msg_run_version6);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a version 5 no-op run command is processed")
    {
        auto const result = ProcessNoOpRunMessage<dcgm_diag_msg_run_v5>(diagModule, dcgm_diag_msg_run_version5);

        THEN("the no-op request succeeds")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }
}

TEST_CASE("DcgmModuleDiag allocation guard")
{
    WHEN("the allocation export receives null callbacks")
    {
        auto *module = dcgm_alloc_module_instance(nullptr);

        THEN("no module is allocated")
        {
            CHECK(module == nullptr);
        }
    }
}

TEST_CASE("DcgmModuleDiag allocation export creates module instances")
{
    auto dcc = MakeCallbacks();

    WHEN("the allocation export receives valid callbacks")
    {
        DcgmModule *module = dcgm_alloc_module_instance(&dcc);

        THEN("a module is allocated")
        {
            REQUIRE(module != nullptr);
        }

        dcgm_free_module_instance(module);
    }
}

TEST_CASE("DcgmModuleDiag::ProcessMessage handles lifecycle dispatch")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    WHEN("a stop command is processed while no diagnostic is running")
    {
        dcgm_module_command_header_t header {};
        PopulateDiagHeader(header, DCGM_DIAG_SR_STOP, dcgm_diag_msg_stop_version);
        auto const result = diagModule.ProcessMessage(&header);

        THEN("success is returned")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a heartbeat is processed for an unknown connection")
    {
        dcgm_module_command_header_t header {};
        PopulateDiagHeader(header, DCGM_DIAG_SR_SEND_HEARTBEAT, dcgm_core_msg_diag_send_heartbeat_version);
        header.connectionId = 1234;

        auto const result = diagModule.ProcessMessage(&header);

        THEN("success is returned")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a client disconnect is processed for an unknown connection")
    {
        dcgm_core_msg_client_disconnect_t msg {};
        PopulateCoreHeader(msg.header, DCGM_CORE_SR_CLIENT_DISCONNECT, dcgm_core_msg_client_disconnect_version);
        msg.connectionId = 1234;

        auto const result = diagModule.ProcessMessage(&msg.header);

        THEN("success is returned")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("a logging-changed message with a matching version is processed")
    {
        // Mismatched logging-change versions are not asserted here: the handler is void and
        // ProcessCoreMessage() has no result channel for its internal CheckVersion() outcome.
        dcgm_core_msg_logging_changed_t msg {};
        PopulateCoreHeader(msg.header, DCGM_CORE_SR_LOGGING_CHANGED, dcgm_core_msg_logging_changed_version);
        auto const result = diagModule.ProcessMessage(&msg.header);

        THEN("success is returned")
        {
            CHECK(result == DCGM_ST_OK);
        }
    }

    WHEN("attach and detach GPU notifications are processed")
    {
        dcgm_module_command_header_t attachHeader {};
        PopulateCoreHeader(attachHeader, DCGM_CORE_SR_ATTACH_GPUS, dcgm_core_msg_attach_gpus_version);
        auto const attachResult = diagModule.ProcessMessage(&attachHeader);

        dcgm_module_command_header_t detachHeader {};
        PopulateCoreHeader(detachHeader, DCGM_CORE_SR_DETACH_GPUS, dcgm_core_msg_detach_gpus_version);
        auto const detachResult = diagModule.ProcessMessage(&detachHeader);

        THEN("both notifications succeed")
        {
            CHECK(attachResult == DCGM_ST_OK);
            CHECK(detachResult == DCGM_ST_OK);
        }
    }
}

TEST_CASE("DcgmModuleDiag C API process wrapper handles bad inputs and dispatches messages")
{
    auto dcc = MakeCallbacks();
    DcgmModuleDiag diagModule(dcc);

    dcgm_module_command_header_t header {};
    PopulateDiagHeader(header, DCGM_DIAG_SR_COUNT + 10, 1);

    WHEN("the command pointer is null")
    {
        auto const result = dcgm_module_process_message(&diagModule, nullptr);

        THEN("bad parameter is returned")
        {
            CHECK(result == DCGM_ST_BADPARAM);
        }
    }

    WHEN("the module pointer is null")
    {
        auto const result = dcgm_module_process_message(nullptr, &header);

        THEN("bad parameter is returned")
        {
            CHECK(result == DCGM_ST_BADPARAM);
        }
    }

    WHEN("the wrapper dispatches a valid message")
    {
        auto const result = dcgm_module_process_message(&diagModule, &header);

        THEN("the module result is returned")
        {
            CHECK(result == DCGM_ST_FUNCTION_NOT_FOUND);
        }
    }
}

SCENARIO("DcgmModuleDiag supported run wire versions propagate diagnostic resource reservation failures")
{
    DcgmNs::Tests::ResourceReservationContext context;
    auto dcc = DcgmNs::Tests::MakeResourceReservationCallbacks(context);
    DcgmModuleDiag diagModule(dcc);

    auto checkRunRequest = [&](dcgm_module_command_header_t &header) {
        header.connectionId = 17;

        auto const ret = diagModule.ProcessMessage(&header);

        CHECK(ret == DCGM_ST_IN_USE);
        CHECK(context.reserveCalls == 1);
        CHECK(context.freeCalls == 0);
        CHECK(header.moduleId == DcgmModuleIdDiag);
        CHECK(header.subCommand == DCGM_DIAG_SR_RUN);
        CHECK(header.connectionId == 17);
    };

    SECTION("latest v12 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v12>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version12);

        checkRunRequest(msg->header);
    }

    SECTION("v11 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v11>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version11);

        checkRunRequest(msg->header);
    }

    SECTION("v10 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v10>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version10);

        checkRunRequest(msg->header);
    }

    SECTION("v9 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v9>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version9);

        checkRunRequest(msg->header);
    }

    SECTION("v8 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v8>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version8);

        checkRunRequest(msg->header);
    }

    SECTION("v7 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v7>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version7);

        checkRunRequest(msg->header);
    }

    SECTION("v6 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v6>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version6);

        checkRunRequest(msg->header);
    }

    SECTION("v5 run message")
    {
        auto msg = std::make_unique<dcgm_diag_msg_run_v5>();
        PopulateDiagHeader(msg->header, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version5);

        checkRunRequest(msg->header);
    }
}

class DcgmModuleDiagTestFixture
{
protected:
    dcgmCoreCallbacks_t callbacks = MakeCallbacks();
    DcgmModuleDiag diagModule { callbacks };
};

SCENARIO_METHOD(DcgmModuleDiagTestFixture, "DcgmModuleDiag: run requests reject unsupported wire versions")
{
    GIVEN("run messages whose versions do not map to any supported legacy payload")
    {
        auto const version = GENERATE(0U, dcgm_diag_msg_run_version14 - 1, dcgm_diag_msg_run_version14 + 1);
        CAPTURE(version);

        dcgm_module_command_header_t header {};
        PopulateDiagHeader(header, DCGM_DIAG_SR_RUN, version);
        header.connectionId = 11;

        WHEN("the message is routed through ProcessMessage")
        {
            auto const ret = diagModule.ProcessMessage(&header);

            THEN("the version mismatch is observable and the header is otherwise left intact")
            {
                CHECK(ret == DCGM_ST_VER_MISMATCH);
                CHECK(header.moduleId == DcgmModuleIdDiag);
                CHECK(header.subCommand == DCGM_DIAG_SR_RUN);
                CHECK(header.connectionId == 11);
            }
        }
    }
}

class DcgmModuleDiagLogFilenameTestFixture
{
protected:
    ScopedEnvVars environment { "NVVS_BIN_PATH", std::nullopt };
    DcgmNs::Tests::ResourceReservationContext reservation;
    TempDir tempDir                      = TempDir::Random("diag-log-");
    std::filesystem::path statsDirectory = tempDir.Path() / "nvvs";
    std::string configuredLogFile        = (tempDir.Path() / "hostengine.log").string();
    dcgmReturn_t logPathStatus           = DCGM_ST_OK;
    dcgmReturn_t serviceAccountStatus    = DCGM_ST_OK;
    std::string requestedStatsPath;
    dcgmCoreCallbacks_t callbacks { .version  = dcgmCoreCallbacks_version,
                                    .postfunc = [](dcgm_module_command_header_t *header, void *poster) -> dcgmReturn_t {
                                        auto &fixture = *static_cast<DcgmModuleDiagLogFilenameTestFixture *>(poster);
                                        if (header->subCommand == DcgmCoreReqIdGetConfiguredLogFilePath)
                                        {
                                            auto &query = *std::bit_cast<dcgmCoreGetConfiguredLogFilePath_v1 *>(header);
                                            SafeCopyTo(query.logFile, fixture.configuredLogFile.c_str());
                                            return fixture.logPathStatus;
                                        }
                                        if (header->subCommand == DcgmCoreReqGetServiceAccount)
                                        {
                                            return fixture.serviceAccountStatus;
                                        }
                                        auto const callbacks
                                            = DcgmNs::Tests::MakeResourceReservationCallbacks(fixture.reservation);
                                        return callbacks.postfunc(header, callbacks.poster);
                                    },
                                    .poster     = this,
                                    .loggerfunc = [](void const *) {} };
    DcgmModuleDiag module { callbacks };

    template <typename Message>
    dcgmReturn_t Process(unsigned int wireVersion, std::string const &filename, unsigned int requestVersion = 0)
    {
        auto message = std::make_unique<Message>();
        PopulateNoOpRunMessage(*message, MAKE_DCGM_VERSION(Message, wireVersion));
        if (wireVersion == 13)
        {
            message->runDiag.version = dcgmRunDiag_version11;
        }
        if (requestVersion != 0)
        {
            message->runDiag.version = requestVersion;
        }
        message->header.length             = sizeof(Message);
        unsigned int const responseVersion = wireVersion <= 7    ? wireVersion + 2
                                             : wireVersion <= 9  ? 10
                                             : wireVersion <= 11 ? 11
                                                                 : 12;
        message->diagResponse.version      = MAKE_DCGM_VERSION(decltype(message->diagResponse), responseVersion);
        message->runDiag.validate          = DCGM_POLICY_VALID_SV_SHORT;
        REQUIRE(filename.size() <= sizeof(message->runDiag.debugLogFile));
        std::memcpy(message->runDiag.debugLogFile, filename.data(), filename.size());
        if constexpr (requires { message->runDiag.statsPath; })
        {
            SafeCopyTo(message->runDiag.statsPath, requestedStatsPath.c_str());
        }
        return module.ProcessMessage(&message->header);
    }

    dcgmReturn_t Process(unsigned int wireVersion, std::string const &filename)
    {
        switch (wireVersion)
        {
            case 5:
                return Process<dcgm_diag_msg_run_v5>(wireVersion, filename);
            case 6:
                return Process<dcgm_diag_msg_run_v6>(wireVersion, filename);
            case 7:
                return Process<dcgm_diag_msg_run_v7>(wireVersion, filename);
            case 8:
                return Process<dcgm_diag_msg_run_v8>(wireVersion, filename);
            case 9:
                return Process<dcgm_diag_msg_run_v9>(wireVersion, filename);
            case 10:
                return Process<dcgm_diag_msg_run_v10>(wireVersion, filename);
            case 11:
                return Process<dcgm_diag_msg_run_v11>(wireVersion, filename);
            case 12:
            case 13:
                return Process<dcgm_diag_msg_run_v12>(wireVersion, filename);
            case 14:
                return Process<dcgm_diag_msg_run_v14>(wireVersion, filename);
            default:
                FAIL("Unexpected diagnostic wire version");
                return DCGM_ST_GENERIC_ERROR;
        }
    }
};

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: supported wire versions reject log paths before resource reservation",
                "[diag][log-filename]")
{
    auto const wireVersion = GENERATE(5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U);
    auto const filename    = GENERATE("/tmp/diag.log",
                                      "../diag.log",
                                      "./diag.log",
                                      "subdir/diag.log",
                                      "subdir/../diag.log",
                                      "subdir\\diag.log",
                                      ".",
                                      "..");
    CAPTURE(wireVersion, filename);

    auto const result = Process(wireVersion, filename);

    CHECK(result == DCGM_ST_BADPARAM);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: supported wire versions preserve empty log filename requests",
                "[diag][log-filename]")
{
    auto const wireVersion = GENERATE(5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U);
    CAPTURE(wireVersion);

    auto const result = Process(wireVersion, "");

    CHECK(result == reservation.reserveReturn);
    CHECK(reservation.reserveCalls == 1);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: legacy wire versions reject populated log filenames before resource reservation",
                "[diag][log-filename]")
{
    auto const wireVersion = GENERATE(5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U);
    auto const filename    = GENERATE(std::string { "-" },
                                      std::string { "diag.log" },
                                      std::string { "gpu_0-debug.log" },
                                      std::string { "é-diag.log" },
                                      std::string(DCGM_PATH_LEN - 1, 'a'));
    CAPTURE(wireVersion, filename);

    auto const result = Process(wireVersion, filename);

    CHECK(result == DCGM_ST_BADPARAM);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: current wire version preserves valid log filename requests",
                "[diag][log-filename]")
{
    auto const filename    = GENERATE(std::string { "-" },
                                      std::string { "diag.log" },
                                      std::string { "gpu_0-debug.log" },
                                      std::string { "gpu-1_trace.log" },
                                      std::string(DCGM_PATH_LEN - 1, 'a'));
    auto const wireVersion = GENERATE(13U, 14U);
    CAPTURE(wireVersion, filename);

    auto const result = Process(wireVersion, filename);

    CHECK(result == reservation.reserveReturn);
    CHECK(reservation.reserveCalls == 1);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: populated log filenames require current wire and request versions",
                "[diag][log-filename]")
{
    auto const wireVersion    = GENERATE(12U, 13U);
    auto const requestVersion = wireVersion == 12 ? dcgmRunDiag_version11 : dcgmRunDiag_version10;
    CAPTURE(wireVersion, requestVersion);

    auto const result = Process<dcgm_diag_msg_run_v12>(wireVersion, "diag.log", requestVersion);

    CHECK(result == DCGM_ST_BADPARAM);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: supported wire versions reject unterminated log filename fields",
                "[diag][log-filename]")
{
    auto const wireVersion = GENERATE(5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U);
    auto const finalByte   = GENERATE('a', '/', '\\');
    std::string filename(DCGM_PATH_LEN, 'a');
    filename.back() = finalByte;
    CAPTURE(wireVersion, finalByte);

    auto const result = Process(wireVersion, filename);

    CHECK(result == DCGM_ST_BADPARAM);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: wire version 14 rejects incompatible request versions before reservation",
                "[diag][stats-prefix]")
{
    auto const requestVersion = GENERATE(dcgmRunDiag_version7,
                                         dcgmRunDiag_version8,
                                         dcgmRunDiag_version9,
                                         dcgmRunDiag_version10,
                                         dcgmRunDiag_version11,
                                         MAKE_DCGM_VERSION(dcgmRunDiag_v12, 99));
    CAPTURE(requestVersion);

    CHECK(Process<dcgm_diag_msg_run_v14>(14, "", requestVersion) == DCGM_ST_VER_MISMATCH);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
}

SCENARIO_METHOD(DcgmModuleDiagLogFilenameTestFixture,
                "DcgmModuleDiag: legacy wire versions reject client-selected statistics paths",
                "[diag][stats-prefix]")
{
    auto const wireVersion = GENERATE(5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U);
    auto const statsPath   = GENERATE("stats", "/tmp", "../escape", "./");
    CAPTURE(wireVersion, statsPath);

    requestedStatsPath = statsPath;
    CHECK(Process(wireVersion, "") == DCGM_ST_BADPARAM);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
}

class DcgmModuleDiagStatsPathTestFixture : public DcgmModuleDiagLogFilenameTestFixture
{
protected:
    DcgmModuleDiagStatsPathTestFixture()
    {
        PopulateNoOpRunMessage(*msg, dcgm_diag_msg_run_version14);
        msg->runDiag.validate = DCGM_POLICY_VALID_SV_SHORT;
        msg->runDiag.version  = dcgmRunDiag_version12;
    }

    std::unique_ptr<dcgm_diag_msg_run_v14> msg = std::make_unique<dcgm_diag_msg_run_v14>();
};

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture, "DcgmModuleDiag: statistics use the host-controlled directory")
{
    auto const requested = GENERATE("", "stats", "session-1", "run_2.json");
    auto const namedTest = GENERATE(false, true);
    CAPTURE(requested, namedTest);
    if (namedTest)
    {
        msg->runDiag.validate = DCGM_POLICY_VALID_NONE;
        SafeCopyTo(msg->runDiag.testNames[0], "diagnostic");
    }
    SafeCopyTo(msg->runDiag.statsPrefix, requested);

    CHECK(module.ProcessMessage(&msg->header) == DCGM_ST_IN_USE);
    CHECK(reservation.reserveCalls == 1);
    CHECK(std::string_view(msg->runDiag.statsPrefix) == requested);
    REQUIRE(std::filesystem::is_directory(statsDirectory));
    CHECK(std::filesystem::status(statsDirectory).permissions() == std::filesystem::perms::owner_all);
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture,
                "DcgmModuleDiag: console logging uses the diagnostic home for statistics")
{
    configuredLogFile       = "-";
    auto const debugLogFile = GENERATE("", "-", "debug.log");
    CAPTURE(configuredLogFile, debugLogFile);
    ScopedEnvVars home(DCGM_HOME_DIR_VAR_NAME, tempDir.Path().string());
    SafeCopyTo(msg->runDiag.debugLogFile, debugLogFile);
    CHECK(module.ProcessMessage(&msg->header) == DCGM_ST_IN_USE);
    CHECK(reservation.reserveCalls == 1);
    CHECK(std::filesystem::exists(statsDirectory));
    CHECK(std::string_view(msg->runDiag.statsPrefix).empty());
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture,
                "DcgmModuleDiag: console statistics fallback fails when the diagnostic home is absent")
{
    configuredLogFile      = "-";
    auto const missingHome = tempDir.Path() / "missing-home";
    statsDirectory         = missingHome / "nvvs";
    REQUIRE_FALSE(std::filesystem::exists(missingHome));
    ScopedEnvVars home(DCGM_HOME_DIR_VAR_NAME, missingHome.string());

    CHECK(module.ProcessMessage(&msg->header) == DCGM_ST_GENERIC_ERROR);
    CHECK(reservation.reserveCalls == 0);
    CHECK(reservation.freeCalls == 0);
    CHECK_FALSE(std::filesystem::exists(statsDirectory));
    CHECK_FALSE(std::filesystem::exists(missingHome));
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture, "DcgmModuleDiag: invalid statistics paths reject before dispatch")
{
    SECTION("unapproved client filenames")
    {
        auto const requested
            = GENERATE("../escape", "/tmp", ".", "./", "./nvvs", "nvvs/..", "-", "--", "file..json", "a b");
        auto const noOp = GENERATE(false, true);
        if (noOp)
        {
            msg->runDiag.validate = DCGM_POLICY_VALID_NONE;
        }
        SafeCopyTo(msg->runDiag.statsPrefix, requested);
    }
    SECTION("subdirectories and traversal aliases")
    {
        auto const suffix = GENERATE("/child", "/../nvvs", "/.", "/", "-other");
        SafeCopyTo(msg->runDiag.statsPrefix, (statsDirectory.string() + suffix).c_str());
    }
    SECTION("unusable host log paths")
    {
        configuredLogFile = GENERATE("", "relative.log", "/");
    }

    CAPTURE(msg->runDiag.statsPrefix, msg->runDiag.validate, configuredLogFile);
    CHECK(module.ProcessMessage(&msg->header) == DCGM_ST_BADPARAM);
    CHECK(reservation.reserveCalls == 0);
    CHECK_FALSE(std::filesystem::exists(statsDirectory));
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture,
                "DcgmModuleDiag: statistics reject symlink destinations and aliases")
{
    auto const fixedDirectoryIsLink = GENERATE(false, true);
    CAPTURE(fixedDirectoryIsLink);
    auto const otherDirectory = tempDir.Path() / "other";
    REQUIRE(std::filesystem::create_directory(fixedDirectoryIsLink ? otherDirectory : statsDirectory));
    auto const target = fixedDirectoryIsLink ? otherDirectory : statsDirectory;
    std::filesystem::permissions(target, std::filesystem::perms::owner_all);
    auto const link = fixedDirectoryIsLink ? statsDirectory : otherDirectory;
    std::filesystem::create_directory_symlink(target, link);
    SafeCopyTo(msg->runDiag.statsPrefix, fixedDirectoryIsLink ? "stats" : link.c_str());

    CHECK(module.ProcessMessage(&msg->header) == (fixedDirectoryIsLink ? DCGM_ST_GENERIC_ERROR : DCGM_ST_BADPARAM));
    CHECK(reservation.reserveCalls == 0);
    CHECK(std::filesystem::is_empty(target));
    CHECK(std::filesystem::status(target).permissions() == std::filesystem::perms::owner_all);
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture, "DcgmModuleDiag: statistics propagate host configuration failures")
{
    auto const serviceAccount = GENERATE(false, true);
    auto const status         = GENERATE(DCGM_ST_NOT_SUPPORTED, DCGM_ST_GENERIC_ERROR);
    CAPTURE(serviceAccount, status);
    (serviceAccount ? serviceAccountStatus : logPathStatus) = status;

    CHECK(module.ProcessMessage(&msg->header) == status);
    CHECK(reservation.reserveCalls == 0);
    if (!serviceAccount)
    {
        CHECK_FALSE(std::filesystem::exists(statsDirectory));
    }
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture,
                "DcgmModuleDiag: host-controlled statistics paths can exceed the prefix buffer capacity")
{
    auto const length
        = static_cast<size_t>(GENERATE(DCGM_PATH_LEN - 2, DCGM_PATH_LEN - 1, DCGM_PATH_LEN, DCGM_PATH_LEN + 1));
    CAPTURE(length);
    auto const base = tempDir.Path().string();
    REQUIRE(base.size() + 6 < length);
    auto const parent = tempDir.Path() / std::string(length - base.size() - 6, 'a');
    REQUIRE(std::filesystem::create_directory(parent));
    statsDirectory    = parent / "nvvs";
    configuredLogFile = (parent / "hostengine.log").string();
    REQUIRE(statsDirectory.string().size() == length);
    REQUIRE(configuredLogFile.size() < DCGM_PATH_LEN_V2);

    CHECK(module.ProcessMessage(&msg->header) == DCGM_ST_IN_USE);
    CHECK(reservation.reserveCalls == 1);
    CHECK(std::filesystem::is_directory(statsDirectory));
    CHECK(std::string_view(msg->runDiag.statsPrefix).empty());
}

SCENARIO_METHOD(DcgmModuleDiagStatsPathTestFixture,
                "DcgmModuleDiag: statistics prefixes reject unterminated wire buffers")
{
    auto const length = GENERATE(1U, 2U, DCGM_PATH_LEN - 2U, DCGM_PATH_LEN - 1U, DCGM_PATH_LEN + 0U);
    CAPTURE(length);
    std::fill_n(msg->runDiag.statsPrefix, length, 'a');
    bool const terminated = length < DCGM_PATH_LEN;
    CHECK(module.ProcessMessage(&msg->header) == (terminated ? DCGM_ST_IN_USE : DCGM_ST_BADPARAM));
    CHECK(reservation.reserveCalls == (terminated ? 1 : 0));
    CHECK(std::filesystem::exists(statsDirectory) == terminated);
}

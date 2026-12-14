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

#include <DcgmHealthWatch.h>
#include <DcgmModuleHealth.h>
#include <ScopedEnvVars.hpp>
#include <catch2/catch_all.hpp>
#include <cstring>
#include <dcgm_core_communication.h>
#include <limits>

namespace
{
/**
 * Populates the error-threshold response with every threshold the health watches require,
 * so the module under test constructs its health watch successfully.
 *
 * @param[in,out] header Command header holding the response.
 */
void PopulateErrorThresholdsResponse(dcgm_module_command_header_t *header)
{
    if (header == nullptr || header->subCommand != DcgmCoreReqIdGetErrorThresholds)
    {
        return;
    }

    static_assert(DcgmHealthWatch::c_requiredThresholds.size() <= DCGM_CORE_MAX_THRESHOLDS,
                  "The health watches require more thresholds than a core response can carry.");

    static auto const response = [] {
        dcgmCoreGetErrorThresholdsResponse_t built {};
        for (auto const name : DcgmHealthWatch::c_requiredThresholds)
        {
            auto &entry = built.thresholds[built.count];
            std::strncpy(entry.name, name.data(), sizeof(entry.name) - 1);
            entry.value = 0.0;
            built.count++;
        }
        return built;
    }();

    reinterpret_cast<dcgmCoreGetErrorThresholds_t *>(header)->response = response;
}

dcgmCoreCallbacks_t MakeCallbacks()
{
    return { .version  = dcgmCoreCallbacks_version,
             .postfunc = [](dcgm_module_command_header_t *header, void *) -> dcgmReturn_t {
                 PopulateErrorThresholdsResponse(header);
                 return DCGM_ST_OK;
             },
             .poster     = nullptr,
             .loggerfunc = [](void const *) { /* do nothing */ } };
}

void PopulateHealthHeader(dcgm_module_command_header_t &header, unsigned int subCommand, unsigned int version)
{
    header.moduleId   = DcgmModuleIdHealth;
    header.subCommand = subCommand;
    header.version    = version;
}

void PopulateCoreHeader(dcgm_module_command_header_t &header, unsigned int subCommand, unsigned int version)
{
    header.moduleId   = DcgmModuleIdCore;
    header.subCommand = subCommand;
    header.version    = version;
}

/**
 * Returns core callbacks that also accept every group ID as valid and unchanged, so health
 * systems stay stored under the group ID the test uses.
 */
dcgmCoreCallbacks_t MakeCallbacksWithValidGroups()
{
    return { .version  = dcgmCoreCallbacks_version,
             .postfunc = [](dcgm_module_command_header_t *header, void *) -> dcgmReturn_t {
                 PopulateErrorThresholdsResponse(header);
                 if (header->subCommand == DcgmCoreReqIdGMVerifyAndUpdateGroupId)
                 {
                     auto *query                = reinterpret_cast<dcgmCoreBasicQuery_t *>(header);
                     query->response.uintAnswer = query->request.entityId;
                     query->response.ret        = DCGM_ST_OK;
                 }
                 return DCGM_ST_OK;
             },
             .poster     = nullptr,
             .loggerfunc = [](void const *) { /* do nothing */ } };
}

/**
 * Asks the health module for a group's health systems, the way dcgmHealthGet does.
 */
dcgmHealthSystems_t GetHealthSystems(DcgmModuleHealth &healthModule, unsigned int groupId)
{
    dcgm_health_msg_get_systems_t msg {};
    PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_GET_SYSTEMS, dcgm_health_msg_get_systems_version);
    msg.groupId = static_cast<dcgmGpuGrp_t>(groupId);

    REQUIRE(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
    return msg.systems;
}
} //namespace

TEST_CASE("DcgmModuleHealth::ProcessMessage rejects null moduleCommand")
{
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);
    CHECK(healthModule.ProcessMessage(nullptr) == DCGM_ST_BADPARAM);
}

TEST_CASE("DcgmModuleHealth::ProcessMessage rejects mismatched moduleId")
{
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);

    dcgm_module_command_header_t header {};
    header.moduleId = DcgmModuleIdNvSwitch;
    CHECK(healthModule.ProcessMessage(&header) == DCGM_ST_BADPARAM);
}

TEST_CASE("DcgmModuleHealth::ProcessMessage handles health routing errors")
{
    ScopedEnvVars envVars("DCGM_ENABLE_TEST_FUNCTIONALITY", "1");
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);

    SECTION("unknown health subcommand")
    {
        dcgm_module_command_header_t header {};
        PopulateHealthHeader(header, DCGM_HEALTH_SR_COUNT + 10, 1);

        CHECK(healthModule.ProcessMessage(&header) == DCGM_ST_FUNCTION_NOT_FOUND);
    }

    SECTION("health subcommands reject version mismatches")
    {
        GIVEN("a health message with an invalid version")
        {
            SECTION("get systems")
            {
                dcgm_health_msg_get_systems_t msg {};
                PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_GET_SYSTEMS, dcgm_health_msg_get_systems_version - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }

            SECTION("set systems")
            {
                dcgm_health_msg_set_systems_t msg {};
                PopulateHealthHeader(
                    msg.header, DCGM_HEALTH_SR_SET_SYSTEMS_V2, dcgm_health_msg_set_systems_version - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }

            SECTION("strict set systems")
            {
                dcgm_health_msg_set_systems_v3 msg {};
                PopulateHealthHeader(
                    msg.header, DCGM_HEALTH_SR_SET_SYSTEMS_V3, dcgm_health_msg_set_systems_version3 - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }

            SECTION("get supported systems")
            {
                dcgm_health_msg_get_supported_systems_t msg {};
                PopulateHealthHeader(msg.header,
                                     DCGM_HEALTH_SR_GET_SUPPORTED_SYSTEMS,
                                     dcgm_health_msg_get_supported_systems_version1 - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }

            SECTION("check v5")
            {
                dcgm_health_msg_check_v5 msg {};
                PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CHECK_V5, dcgm_health_msg_check_version5 - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }

            SECTION("check GPUs")
            {
                dcgm_health_msg_check_gpus_t msg {};
                PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CHECK_GPUS, dcgm_health_msg_check_gpus_version - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }

            SECTION("clear XID history")
            {
                dcgm_health_msg_clear_xid_history_v1 msg {};
                PopulateHealthHeader(
                    msg.header, DCGM_HEALTH_SR_CLEAR_XID_HISTORY, dcgm_health_msg_clear_xid_history_version1 - 1);

                CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_VER_MISMATCH);
            }
        }
    }
}

TEST_CASE("DcgmModuleHealth::ProcessMessage reports supported health systems")
{
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);
    dcgm_health_msg_get_supported_systems_t msg {};
    PopulateHealthHeader(
        msg.header, DCGM_HEALTH_SR_GET_SUPPORTED_SYSTEMS, dcgm_health_msg_get_supported_systems_version1);

    auto const result = healthModule.ProcessMessage(&msg.header);

    REQUIRE(result == DCGM_ST_OK);
    CHECK(msg.supportedSystems.version == dcgmHealthSupportedSystems_version1);
    CHECK(msg.supportedSystems.systems == DcgmHealthWatch::GetSupportedSystems());
}

TEST_CASE("DcgmModuleHealth::ProcessMessage applies strict health-set validation")
{
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);

    SECTION("an empty supported mask is accepted")
    {
        dcgm_health_msg_set_systems_v3 msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_SET_SYSTEMS_V3, dcgm_health_msg_set_systems_version3);
        msg.healthSet.version = dcgmHealthSetParams_version2;
        msg.healthSet.groupId = static_cast<dcgmGpuGrp_t>(1);

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
    }

    SECTION("an unknown bit is rejected")
    {
        dcgm_health_msg_set_systems_v3 msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_SET_SYSTEMS_V3, dcgm_health_msg_set_systems_version3);
        msg.healthSet.version       = dcgmHealthSetParams_version2;
        msg.healthSet.groupId       = static_cast<dcgmGpuGrp_t>(1);
        auto const supportedSystems = static_cast<unsigned int>(DcgmHealthWatch::GetSupportedSystems());
        unsigned int unsupportedBit = 1U;
        while (unsupportedBit != 0U && (unsupportedBit & supportedSystems) != 0U)
        {
            unsupportedBit <<= 1U;
        }
        REQUIRE(unsupportedBit != 0U);
        msg.healthSet.systems = static_cast<dcgmHealthSystems_t>(unsupportedBit);

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_NOT_SUPPORTED);
    }
}

TEST_CASE("DcgmModuleHealth::ProcessMessage handles simple core routing")
{
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);

    SECTION("unknown core subcommand")
    {
        dcgm_module_command_header_t header {};
        PopulateCoreHeader(header, DCGM_CORE_SR_MARK_MODULES_RELOADABLE + 10, 1);

        CHECK(healthModule.ProcessMessage(&header) == DCGM_ST_FUNCTION_NOT_FOUND);
    }

    SECTION("pause resume returns success")
    {
        dcgm_module_command_header_t header {};
        PopulateCoreHeader(header, DCGM_CORE_SR_PAUSE_RESUME, 1);

        CHECK(healthModule.ProcessMessage(&header) == DCGM_ST_OK);
    }

    SECTION("logging changed routes successfully")
    {
        dcgm_core_msg_logging_changed_t msg {};
        PopulateCoreHeader(msg.header, DCGM_CORE_SR_LOGGING_CHANGED, dcgm_core_msg_logging_changed_version);

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
    }

    SECTION("empty field update routes successfully")
    {
        dcgm_core_msg_field_values_updated_t msg {};
        PopulateCoreHeader(msg.header, DCGM_CORE_SR_FIELD_VALUES_UPDATED, dcgm_core_msg_field_values_updated_version);

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
    }
}

TEST_CASE("DcgmModuleHealth::ProcessMessage validates check GPUs requests")
{
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);

    SECTION("systems mask is required")
    {
        dcgm_health_msg_check_gpus_t msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CHECK_GPUS, dcgm_health_msg_check_gpus_version);
        msg.numGpuIds = 1;
        msg.gpuIds[0] = 0;

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_BADPARAM);
    }

    SECTION("at least one GPU id is required")
    {
        dcgm_health_msg_check_gpus_t msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CHECK_GPUS, dcgm_health_msg_check_gpus_version);
        msg.systems   = DCGM_HEALTH_WATCH_PCIE;
        msg.numGpuIds = 0;

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_BADPARAM);
    }

    SECTION("too many GPU ids are rejected")
    {
        dcgm_health_msg_check_gpus_t msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CHECK_GPUS, dcgm_health_msg_check_gpus_version);
        msg.systems   = DCGM_HEALTH_WATCH_PCIE;
        msg.numGpuIds = DCGM_MAX_NUM_DEVICES + 1;

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_BADPARAM);
    }
}


class DcgmModuleHealthTestFixture
{
protected:
    dcgmCoreCallbacks_t callbacks = MakeCallbacks();
    DcgmModuleHealth healthModule { callbacks };
};

SCENARIO_METHOD(DcgmModuleHealthTestFixture,
                "DcgmModuleHealth: core notifications and health checks preserve public contracts")
{
    GIVEN("a core attach notification")
    {
        dcgm_module_command_header_t header {};
        PopulateCoreHeader(header, DCGM_CORE_SR_ATTACH_GPUS, 1);

        WHEN("the notification is processed")
        {
            auto const ret = healthModule.ProcessMessage(&header);

            THEN("the module accepts the no-hardware notification")
            {
                CHECK(ret == DCGM_ST_OK);
            }
        }
    }

    GIVEN("a health check-gpus request with a single fake id and valid systems mask")
    {
        dcgm_health_msg_check_gpus_t msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CHECK_GPUS, dcgm_health_msg_check_gpus_version);
        msg.systems          = DCGM_HEALTH_WATCH_PCIE;
        msg.numGpuIds        = 1;
        msg.gpuIds[0]        = 0;
        msg.response.version = 0;

        WHEN("the request is processed")
        {
            auto const ret = healthModule.ProcessMessage(&msg.header);

            THEN("the response is initialized even when no real GPU data is available")
            {
                CHECK(msg.response.version == dcgmHealthResponse_version5);
                CHECK(ret == DCGM_ST_OK);
            }
        }
    }
}

TEST_CASE("DcgmModuleHealth::ProcessMessage validates clear XID history requests")
{
    ScopedEnvVars envVars("DCGM_ENABLE_TEST_FUNCTIONALITY", "1");
    auto dcc = MakeCallbacks();
    DcgmModuleHealth healthModule(dcc);

    SECTION("at least one GPU id is required")
    {
        dcgm_health_msg_clear_xid_history_v1 msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CLEAR_XID_HISTORY, dcgm_health_msg_clear_xid_history_version1);
        msg.numGpuIds = 0;

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_BADPARAM);
    }

    SECTION("too many GPU ids are rejected")
    {
        dcgm_health_msg_clear_xid_history_v1 msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CLEAR_XID_HISTORY, dcgm_health_msg_clear_xid_history_version1);
        msg.numGpuIds = DCGM_MAX_NUM_DEVICES + 1;

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_BADPARAM);
    }

    SECTION("GPU ids that do not exist are accepted, as there is nothing to clear for them")
    {
        dcgm_health_msg_clear_xid_history_v1 msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CLEAR_XID_HISTORY, dcgm_health_msg_clear_xid_history_version1);
        msg.numGpuIds = 2;
        msg.gpuIds[0] = std::numeric_limits<unsigned int>::max();
        msg.gpuIds[1] = msg.gpuIds[0];

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
    }

    SECTION("a valid request is accepted")
    {
        dcgm_health_msg_clear_xid_history_v1 msg {};
        PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CLEAR_XID_HISTORY, dcgm_health_msg_clear_xid_history_version1);
        msg.numGpuIds = 2;
        msg.gpuIds[0] = 0;
        msg.gpuIds[1] = 1;

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
    }
}

TEST_CASE("DcgmModuleHealth::ProcessMessage gates clear XID history on the test functionality env var")
{
    auto dcc = MakeCallbacks();

    dcgm_health_msg_clear_xid_history_v1 msg {};
    PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_CLEAR_XID_HISTORY, dcgm_health_msg_clear_xid_history_version1);
    msg.numGpuIds = 0;

    SECTION("returns no permission when the env var is unset")
    {
        ScopedEnvVars envVars("DCGM_ENABLE_TEST_FUNCTIONALITY", std::nullopt);
        // The variable is read when the module is constructed.
        DcgmModuleHealth healthModule(dcc);

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_NO_PERMISSION);
    }

    SECTION("proceeds to request validation when the env var is set")
    {
        ScopedEnvVars envVars("DCGM_ENABLE_TEST_FUNCTIONALITY", "1");
        DcgmModuleHealth healthModule(dcc);

        CHECK(healthModule.ProcessMessage(&msg.header) == DCGM_ST_BADPARAM);
    }
}

SCENARIO("DcgmModuleHealth: removing a group clears its health systems")
{
    auto dcc = MakeCallbacksWithValidGroups();
    DcgmModuleHealth healthModule(dcc);

    constexpr unsigned int removedGroupId = 5;
    constexpr unsigned int otherGroupId   = 6;

    GIVEN("two groups with PCIe health watches")
    {
        for (auto const groupId : { removedGroupId, otherGroupId })
        {
            dcgm_health_msg_set_systems_v2 msg {};
            PopulateHealthHeader(msg.header, DCGM_HEALTH_SR_SET_SYSTEMS_V2, dcgm_health_msg_set_systems_version2);
            msg.healthSet.version = dcgmHealthSetParams_version2;
            msg.healthSet.groupId = static_cast<dcgmGpuGrp_t>(groupId);
            msg.healthSet.systems = DCGM_HEALTH_WATCH_PCIE;
            REQUIRE(healthModule.ProcessMessage(&msg.header) == DCGM_ST_OK);
        }
        REQUIRE(GetHealthSystems(healthModule, removedGroupId) == DCGM_HEALTH_WATCH_PCIE);

        WHEN("the host engine reports that one group was removed")
        {
            dcgm_core_msg_group_removed_t msg {};
            PopulateCoreHeader(msg.header, DCGM_CORE_SR_GROUP_REMOVED, dcgm_core_msg_group_removed_version);
            msg.header.length = sizeof(msg);
            msg.groupId       = removedGroupId;

            auto const ret = healthModule.ProcessMessage(&msg.header);

            THEN("the module accepts the notification")
            {
                CHECK(ret == DCGM_ST_OK);
            }

            THEN("only the removed group's health systems are cleared")
            {
                CHECK(GetHealthSystems(healthModule, removedGroupId) == 0);
                CHECK(GetHealthSystems(healthModule, otherGroupId) == DCGM_HEALTH_WATCH_PCIE);
            }
        }

        WHEN("a group removal arrives with the wrong version")
        {
            dcgm_core_msg_group_removed_t msg {};
            PopulateCoreHeader(msg.header, DCGM_CORE_SR_GROUP_REMOVED, dcgm_core_msg_group_removed_version - 1);
            msg.header.length = sizeof(msg);
            msg.groupId       = removedGroupId;

            auto const ret = healthModule.ProcessMessage(&msg.header);

            THEN("it is rejected and the group's health systems are kept")
            {
                CHECK(ret == DCGM_ST_VER_MISMATCH);
                CHECK(GetHealthSystems(healthModule, removedGroupId) == DCGM_HEALTH_WATCH_PCIE);
            }
        }
    }
}

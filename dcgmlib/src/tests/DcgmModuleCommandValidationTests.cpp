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

#include <catch2/catch_all.hpp>

#include <DcgmModuleCommandValidation.h>
#include <DcgmProtocol.h>
#include <dcgm_core_structs.h>
#include <dcgm_health_structs.h>
#include <dcgm_policy_structs.h>
#include <diag/dcgm_diag_structs.h>

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace
{
std::vector<char> MakeModuleCommand(dcgmModuleId_t moduleId,
                                    unsigned int subCommand,
                                    unsigned int version,
                                    std::size_t length)
{
    std::vector<char> buffer(length, '\0');
    auto *header       = reinterpret_cast<dcgm_module_command_header_t *>(buffer.data());
    header->moduleId   = moduleId;
    header->subCommand = subCommand;
    header->version    = version;
    header->length     = static_cast<unsigned int>(buffer.size());
    return buffer;
}
} // namespace

TEST_CASE("DcgmModuleCommandValidation: full-sized exact-version command dispatches unchanged")
{
    auto buffer = MakeModuleCommand(DcgmModuleIdCore,
                                    DCGM_CORE_SR_GET_GPU_STATUS,
                                    dcgm_core_msg_get_gpu_status_version,
                                    sizeof(dcgm_core_msg_get_gpu_status_t));

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_OK);
    REQUIRE(validation.shouldDispatch);
    REQUIRE_FALSE(validation.shouldRespond);
    REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_core_msg_get_gpu_status_t));
    REQUIRE(buffer.size() == sizeof(dcgm_core_msg_get_gpu_status_t));
    auto const *header = reinterpret_cast<dcgm_module_command_header_t const *>(buffer.data());
    REQUIRE(header->length == sizeof(dcgm_core_msg_get_gpu_status_t));
}

TEST_CASE("DcgmModuleCommandValidation: version 14 diagnostic uses the version 14 message size")
{
    auto buffer = MakeModuleCommand(
        DcgmModuleIdDiag, DCGM_DIAG_SR_RUN, dcgm_diag_msg_run_version14, sizeof(dcgm_diag_msg_run_v14));

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    CHECK(validation.status == DCGM_ST_OK);
    CHECK(validation.shouldDispatch);
    CHECK(validation.dispatchBufferLength == sizeof(dcgm_diag_msg_run_v14));
}

TEST_CASE("DcgmModuleCommandValidation: legacy diagnostic run messages remain supported")
{
    struct VersionAndSize
    {
        unsigned int version;
        std::size_t size;
    };
    for (auto const &[version, size] :
         { VersionAndSize { dcgm_diag_msg_run_version5, sizeof(dcgm_diag_msg_run_v5) },
           VersionAndSize { dcgm_diag_msg_run_version6, sizeof(dcgm_diag_msg_run_v6) },
           VersionAndSize { dcgm_diag_msg_run_version7, sizeof(dcgm_diag_msg_run_v7) },
           VersionAndSize { dcgm_diag_msg_run_version8, sizeof(dcgm_diag_msg_run_v8) },
           VersionAndSize { dcgm_diag_msg_run_version9, sizeof(dcgm_diag_msg_run_v9) },
           VersionAndSize { dcgm_diag_msg_run_version10, sizeof(dcgm_diag_msg_run_v10) },
           VersionAndSize { dcgm_diag_msg_run_version11, sizeof(dcgm_diag_msg_run_v11) },
           VersionAndSize { dcgm_diag_msg_run_version12, sizeof(dcgm_diag_msg_run_v12) },
           VersionAndSize { dcgm_diag_msg_run_version13, sizeof(dcgm_diag_msg_run_v12) } })
    {
        DYNAMIC_SECTION("version " << (version >> 24U))
        {
            auto buffer           = MakeModuleCommand(DcgmModuleIdDiag, DCGM_DIAG_SR_RUN, version, size);
            auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);
            CHECK(validation.status == DCGM_ST_OK);
            CHECK(validation.shouldDispatch);
            CHECK_FALSE(validation.shouldRespond);
            CHECK(buffer.size() == size);
        }
    }
}

TEST_CASE("DcgmModuleCommandValidation: truncated exact-version command is rejected")
{
    auto buffer = MakeModuleCommand(DcgmModuleIdCore,
                                    DCGM_CORE_SR_GET_GPU_STATUS,
                                    dcgm_core_msg_get_gpu_status_version,
                                    sizeof(dcgm_core_msg_get_gpu_status_t) - 1);

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_BADPARAM);
    REQUIRE_FALSE(validation.shouldDispatch);
    REQUIRE_FALSE(validation.shouldRespond);
    REQUIRE(buffer.size() == sizeof(dcgm_core_msg_get_gpu_status_t) - 1);
}

TEST_CASE("DcgmModuleCommandValidation: known subcommand with unknown version requests mismatch response")
{
    auto buffer
        = MakeModuleCommand(DcgmModuleIdCore, DCGM_CORE_SR_GET_GPU_STATUS, 0, sizeof(dcgm_core_msg_get_gpu_status_t));

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_VER_MISMATCH);
    REQUIRE_FALSE(validation.shouldDispatch);
    REQUIRE(validation.shouldRespond);
    REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_core_msg_get_gpu_status_t));
    REQUIRE(buffer.size() == sizeof(dcgm_core_msg_get_gpu_status_t));
}

TEST_CASE("DcgmModuleCommandValidation: unknown module id is rejected")
{
    auto buffer = MakeModuleCommand(DcgmModuleIdCount,
                                    DCGM_CORE_SR_GET_GPU_STATUS,
                                    dcgm_core_msg_get_gpu_status_version,
                                    sizeof(dcgm_module_command_header_t));

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_BADPARAM);
    REQUIRE_FALSE(validation.shouldDispatch);
    REQUIRE(validation.shouldRespond);
    REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_module_command_header_t));
    REQUIRE(buffer.size() == sizeof(dcgm_module_command_header_t));
}

TEST_CASE("DcgmModuleCommandValidation: unknown subcommand is rejected")
{
    unsigned int const unknownSubCommand = std::numeric_limits<unsigned int>::max();
    auto buffer                          = MakeModuleCommand(DcgmModuleIdCore,
                                                             unknownSubCommand,
                                                             dcgm_core_msg_get_gpu_status_version,
                                                             sizeof(dcgm_module_command_header_t));

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_FUNCTION_NOT_FOUND);
    REQUIRE_FALSE(validation.shouldDispatch);
    REQUIRE(validation.shouldRespond);
    REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_module_command_header_t));
    REQUIRE(buffer.size() == sizeof(dcgm_module_command_header_t));
}

TEST_CASE("DcgmModuleCommandValidation: field-policy commands dispatch")
{
    struct FieldPolicyCommand
    {
        unsigned int subCommand;
        unsigned int version;
        std::size_t size;
    };

    constexpr std::array fieldPolicyCommands {
        FieldPolicyCommand { DCGM_POLICY_SR_CREATE, dcgm_policy_msg_create_version, sizeof(dcgm_policy_msg_create_t) },
        FieldPolicyCommand { DCGM_POLICY_SR_MODIFY, dcgm_policy_msg_modify_version, sizeof(dcgm_policy_msg_modify_t) },
        FieldPolicyCommand { DCGM_POLICY_SR_DELETE, dcgm_policy_msg_delete_version, sizeof(dcgm_policy_msg_delete_t) },
        FieldPolicyCommand {
            DCGM_POLICY_SR_ENABLE, dcgm_policy_msg_set_state_version, sizeof(dcgm_policy_msg_set_state_t) },
        FieldPolicyCommand {
            DCGM_POLICY_SR_DISABLE, dcgm_policy_msg_set_state_version, sizeof(dcgm_policy_msg_set_state_t) },
        FieldPolicyCommand {
            DCGM_POLICY_SR_GET_ONE, dcgm_policy_msg_get_one_version, sizeof(dcgm_policy_msg_get_one_t) },
        FieldPolicyCommand {
            DCGM_POLICY_SR_GET_ALL, dcgm_policy_msg_get_all_version, sizeof(dcgm_policy_msg_get_all_t) },
        FieldPolicyCommand {
            DCGM_POLICY_SR_IMPORT, dcgm_policy_msg_import_version1, sizeof(dcgm_policy_msg_import_v1) },
        FieldPolicyCommand {
            DCGM_POLICY_SR_IMPORT, dcgm_policy_msg_import_version2, sizeof(dcgm_policy_msg_import_v2) },
        FieldPolicyCommand { DCGM_POLICY_SR_GET_VIOLATIONS,
                             dcgm_policy_msg_get_violations_version,
                             sizeof(dcgm_policy_msg_get_violations_t) },
        FieldPolicyCommand { DCGM_POLICY_SR_REGISTER_CALLBACK,
                             dcgm_policy_msg_register_callback_version,
                             sizeof(dcgm_policy_msg_register_callback_t) },
        FieldPolicyCommand { DCGM_POLICY_SR_UNREGISTER_CALLBACK,
                             dcgm_policy_msg_unregister_callback_version,
                             sizeof(dcgm_policy_msg_unregister_callback_t) },
    };

    for (auto const &command : fieldPolicyCommands)
    {
        auto buffer = MakeModuleCommand(DcgmModuleIdPolicy, command.subCommand, command.version, command.size);
        auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

        INFO("subcommand " << command.subCommand);
        REQUIRE(validation.status == DCGM_ST_OK);
        REQUIRE(validation.shouldDispatch);
        REQUIRE_FALSE(validation.shouldRespond);
        REQUIRE(validation.dispatchBufferLength == command.size);
    }
}

TEST_CASE("DcgmModuleCommandValidation: health capability commands dispatch")
{
    SECTION("Get supported systems")
    {
        auto buffer = MakeModuleCommand(DcgmModuleIdHealth,
                                        DCGM_HEALTH_SR_GET_SUPPORTED_SYSTEMS,
                                        dcgm_health_msg_get_supported_systems_version1,
                                        sizeof(dcgm_health_msg_get_supported_systems_t));

        auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

        REQUIRE(validation.status == DCGM_ST_OK);
        REQUIRE(validation.shouldDispatch);
        REQUIRE_FALSE(validation.shouldRespond);
        REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_health_msg_get_supported_systems_t));
    }

    SECTION("Set systems v3")
    {
        auto buffer = MakeModuleCommand(DcgmModuleIdHealth,
                                        DCGM_HEALTH_SR_SET_SYSTEMS_V3,
                                        dcgm_health_msg_set_systems_version3,
                                        sizeof(dcgm_health_msg_set_systems_v3));

        auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

        REQUIRE(validation.status == DCGM_ST_OK);
        REQUIRE(validation.shouldDispatch);
        REQUIRE_FALSE(validation.shouldRespond);
        REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_health_msg_set_systems_v3));
    }
}

TEST_CASE("DcgmModuleCommandValidation: entity-group entities commands dispatch for v2 and v3")
{
    struct VersionAndSize
    {
        unsigned int version;
        std::size_t size;
    };

    for (auto const [version, size] : { VersionAndSize { dcgm_core_msg_get_entity_group_entities_version2,
                                                         sizeof(dcgm_core_msg_get_entity_group_entities_v2) },
                                        VersionAndSize { dcgm_core_msg_get_entity_group_entities_version3,
                                                         sizeof(dcgm_core_msg_get_entity_group_entities_v3) } })
    {
        DYNAMIC_SECTION("version " << (version >> 24U))
        {
            auto buffer = MakeModuleCommand(DcgmModuleIdCore, DCGM_CORE_SR_GET_ENTITY_GROUP_ENTITIES, version, size);
            auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

            CHECK(validation.status == DCGM_ST_OK);
            CHECK(validation.shouldDispatch);
            CHECK_FALSE(validation.shouldRespond);
            CHECK(validation.dispatchBufferLength == size);
            CHECK(buffer.size() == size);
        }
    }
}

TEST_CASE("DcgmModuleCommandValidation: variable-response command accepts request prefix and resizes")
{
    auto constexpr prefixLength = offsetof(dcgm_core_msg_get_multiple_values_for_field_v2, fv.buffer);
    auto buffer                 = MakeModuleCommand(DcgmModuleIdCore,
                                                    DCGM_CORE_SR_GET_MULTIPLE_VALUES_FOR_FIELD_V2,
                                                    dcgm_core_msg_get_multiple_values_for_field_version2,
                                                    prefixLength);

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_OK);
    REQUIRE(validation.shouldDispatch);
    REQUIRE_FALSE(validation.shouldRespond);
    REQUIRE(validation.dispatchBufferLength == sizeof(dcgm_core_msg_get_multiple_values_for_field_v2));
    REQUIRE(buffer.size() == sizeof(dcgm_core_msg_get_multiple_values_for_field_v2));
    auto const *header = reinterpret_cast<dcgm_module_command_header_t const *>(buffer.data());
    REQUIRE(header->length == sizeof(dcgm_core_msg_get_multiple_values_for_field_v2));
}

TEST_CASE("DcgmModuleCommandValidation: variable-response command rejects request shorter than prefix")
{
    auto constexpr prefixLength = offsetof(dcgm_core_msg_get_multiple_values_for_field_v2, fv.buffer);
    auto buffer                 = MakeModuleCommand(DcgmModuleIdCore,
                                                    DCGM_CORE_SR_GET_MULTIPLE_VALUES_FOR_FIELD_V2,
                                                    dcgm_core_msg_get_multiple_values_for_field_version2,
                                                    prefixLength - 1);

    auto const validation = PrepareModuleCommandForDispatch(buffer, DCGM_PROTO_MAX_MESSAGE_SIZE);

    REQUIRE(validation.status == DCGM_ST_BADPARAM);
    REQUIRE_FALSE(validation.shouldDispatch);
    REQUIRE_FALSE(validation.shouldRespond);
    REQUIRE(buffer.size() == prefixLength - 1);
}

TEST_CASE("DcgmModuleCommandValidation: resize is capped to max message size")
{
    auto constexpr prefixLength = offsetof(dcgm_core_msg_entities_get_latest_values_v3, ev.buffer);
    auto constexpr maxSize      = prefixLength + 1;
    auto buffer                 = MakeModuleCommand(DcgmModuleIdCore,
                                                    DCGM_CORE_SR_ENTITIES_GET_LATEST_VALUES_V3,
                                                    dcgm_core_msg_entities_get_latest_values_version3,
                                                    prefixLength);

    auto const validation = PrepareModuleCommandForDispatch(buffer, maxSize);

    REQUIRE(validation.status == DCGM_ST_OK);
    REQUIRE(validation.shouldDispatch);
    REQUIRE_FALSE(validation.shouldRespond);
    REQUIRE(validation.dispatchBufferLength == maxSize);
    REQUIRE(buffer.size() == maxSize);
    auto const *header = reinterpret_cast<dcgm_module_command_header_t const *>(buffer.data());
    REQUIRE(header->length == maxSize);
}

SCENARIO("DcgmModuleCommandValidation: supported diagnostic wire versions retain dispatch and size checks")
{
    struct Version
    {
        unsigned int value;
        std::size_t size;
    };
    std::array const versions { Version { dcgm_diag_msg_run_version5, sizeof(dcgm_diag_msg_run_v5) },
                                Version { dcgm_diag_msg_run_version6, sizeof(dcgm_diag_msg_run_v6) },
                                Version { dcgm_diag_msg_run_version7, sizeof(dcgm_diag_msg_run_v7) },
                                Version { dcgm_diag_msg_run_version8, sizeof(dcgm_diag_msg_run_v8) },
                                Version { dcgm_diag_msg_run_version9, sizeof(dcgm_diag_msg_run_v9) },
                                Version { dcgm_diag_msg_run_version10, sizeof(dcgm_diag_msg_run_v10) },
                                Version { dcgm_diag_msg_run_version11, sizeof(dcgm_diag_msg_run_v11) },
                                Version { dcgm_diag_msg_run_version12, sizeof(dcgm_diag_msg_run_v12) },
                                Version { MAKE_DCGM_VERSION(dcgm_diag_msg_run_v12, 13),
                                          sizeof(dcgm_diag_msg_run_v12) } };
    for (auto const &version : versions)
    {
        CAPTURE(version.value);
        auto complete       = MakeModuleCommand(DcgmModuleIdDiag, DCGM_DIAG_SR_RUN, version.value, version.size);
        auto const accepted = PrepareModuleCommandForDispatch(complete, DCGM_PROTO_MAX_MESSAGE_SIZE);
        CHECK(accepted.status == DCGM_ST_OK);
        CHECK(accepted.shouldDispatch);
        CHECK_FALSE(accepted.shouldRespond);
        CHECK(accepted.dispatchBufferLength == version.size);
        CHECK(complete.size() == version.size);

        auto truncated      = MakeModuleCommand(DcgmModuleIdDiag, DCGM_DIAG_SR_RUN, version.value, version.size - 1);
        auto const rejected = PrepareModuleCommandForDispatch(truncated, DCGM_PROTO_MAX_MESSAGE_SIZE);
        CHECK(rejected.status == DCGM_ST_BADPARAM);
        CHECK_FALSE(rejected.shouldDispatch);
    }
}

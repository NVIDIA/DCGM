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

#include <DcgmPolicyUtils.h>

#include <DcgmCoreProxy.h>
#include <DcgmStringHelpers.h>
#include <catch2/catch_all.hpp>
#include <dcgm_core_communication.h>
#include <dcgm_fields.h>

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using namespace DcgmPolicyUtils;

namespace
{
std::string const kGpuUuid7       = "GPU-00000000-0000-0000-0000-000000000007";
std::string const kGpuUuidUnknown = "GPU-00000000-0000-0000-0000-0000000000ff";

struct EntityResolverTestContext
{
    dcgmReturn_t postResult                                = DCGM_ST_OK;
    dcgmReturn_t responseResult                            = DCGM_ST_OK;
    std::vector<std::pair<unsigned int, std::string>> gpus = { { 7, kGpuUuid7 } };
    DcgmEntityStatus_t gpuStatus                           = DcgmEntityStatusOk;
    unsigned int requestCount                              = 0;
};

dcgmReturn_t EntityResolverPostFunction(dcgm_module_command_header_t *header, void *poster)
{
    auto *context = static_cast<EntityResolverTestContext *>(poster);
    context->requestCount++;
    if (context->postResult != DCGM_ST_OK)
    {
        return context->postResult;
    }
    if (header->subCommand != DcgmCoreReqIdCMGetAllGpuInfo)
    {
        return DCGM_ST_BADPARAM;
    }

    auto *message               = reinterpret_cast<dcgmCoreQueryGpuInfo_t *>(header);
    message->response.ret       = context->responseResult;
    message->response.infoCount = 0;
    if (context->responseResult != DCGM_ST_OK)
    {
        return DCGM_ST_OK;
    }

    message->response.infoCount
        = static_cast<unsigned int>(std::min(context->gpus.size(), std::size(message->response.info)));
    for (unsigned int i = 0; i < message->response.infoCount; ++i)
    {
        message->response.info[i].gpuId  = context->gpus[i].first;
        message->response.info[i].status = context->gpuStatus;
        SafeCopyTo(message->response.info[i].uuid, context->gpus[i].second.c_str());
    }
    return DCGM_ST_OK;
}

dcgmCoreCallbacks_t MakeEntityResolverCallbacks(EntityResolverTestContext &context)
{
    return { .version    = dcgmCoreCallbacks_version,
             .postfunc   = EntityResolverPostFunction,
             .poster     = &context,
             .loggerfunc = [](void const *) {} };
}
} // namespace

TEST_CASE("DcgmPolicyUtils - OperatorToString conversions")
{
    SECTION("All operators convert correctly")
    {
        CHECK(OperatorToString(DCGM_POLICY_OP_EQ) == "EQUAL");
        CHECK(OperatorToString(DCGM_POLICY_OP_NE) == "NOT_EQUAL");
        CHECK(OperatorToString(DCGM_POLICY_OP_GT) == "GREATER_THAN");
        CHECK(OperatorToString(DCGM_POLICY_OP_LT) == "LESS_THAN");
        CHECK(OperatorToString(DCGM_POLICY_OP_GE) == "GREATER_THAN_OR_EQUAL");
        CHECK(OperatorToString(DCGM_POLICY_OP_LE) == "LESS_THAN_OR_EQUAL");
        CHECK(OperatorToString(DCGM_POLICY_OP_CHANGED) == "CHANGED");
    }

    SECTION("Unknown operator returns nullopt")
    {
        CHECK_FALSE(OperatorToString(static_cast<dcgmPolicyOperator_t>(999)).has_value());
    }
}

TEST_CASE("DcgmPolicyUtils - StringToOperator conversions")
{
    SECTION("All operator strings convert correctly")
    {
        CHECK(StringToOperator("EQUAL") == DCGM_POLICY_OP_EQ);
        CHECK(StringToOperator("NOT_EQUAL") == DCGM_POLICY_OP_NE);
        CHECK(StringToOperator("GREATER_THAN") == DCGM_POLICY_OP_GT);
        CHECK(StringToOperator("LESS_THAN") == DCGM_POLICY_OP_LT);
        CHECK(StringToOperator("GREATER_THAN_OR_EQUAL") == DCGM_POLICY_OP_GE);
        CHECK(StringToOperator("LESS_THAN_OR_EQUAL") == DCGM_POLICY_OP_LE);
        CHECK(StringToOperator("CHANGED") == DCGM_POLICY_OP_CHANGED);
    }

    SECTION("Unknown string returns nullopt")
    {
        CHECK_FALSE(StringToOperator("UNKNOWN").has_value());
        CHECK_FALSE(StringToOperator("").has_value());
        CHECK_FALSE(StringToOperator("invalid").has_value());
    }
}

TEST_CASE("DcgmPolicyUtils - ChannelToString conversions")
{
    SECTION("All channels convert correctly")
    {
        CHECK(ChannelToString(DCGM_POLICY_CHANNEL_CONSOLE) == "CONSOLE");
        CHECK(ChannelToString(DCGM_POLICY_CHANNEL_CALLBACK) == "CALLBACK");
        CHECK(ChannelToString(DCGM_POLICY_CHANNEL_FILE) == "FILE");
    }

    SECTION("Unknown channel returns nullopt")
    {
        CHECK_FALSE(ChannelToString(static_cast<dcgmPolicyChannel_t>(999)).has_value());
    }
}

TEST_CASE("DcgmPolicyUtils - StringToChannel conversions")
{
    SECTION("All channel strings convert correctly")
    {
        CHECK(StringToChannel("CONSOLE") == DCGM_POLICY_CHANNEL_CONSOLE);
        CHECK(StringToChannel("CALLBACK") == DCGM_POLICY_CHANNEL_CALLBACK);
        CHECK(StringToChannel("FILE") == DCGM_POLICY_CHANNEL_FILE);
    }

    SECTION("Unknown string returns nullopt")
    {
        CHECK_FALSE(StringToChannel("UNKNOWN").has_value());
        CHECK_FALSE(StringToChannel("").has_value());
        CHECK_FALSE(StringToChannel("invalid").has_value());
    }
}

TEST_CASE("DcgmPolicyUtils - Round-trip conversions")
{
    SECTION("Operator round-trip")
    {
        using P = std::pair<dcgmPolicyOperator_t, std::string_view>;
        for (auto const &[op, str] : { P { DCGM_POLICY_OP_EQ, "EQUAL" },
                                       P { DCGM_POLICY_OP_NE, "NOT_EQUAL" },
                                       P { DCGM_POLICY_OP_GT, "GREATER_THAN" },
                                       P { DCGM_POLICY_OP_LT, "LESS_THAN" },
                                       P { DCGM_POLICY_OP_GE, "GREATER_THAN_OR_EQUAL" },
                                       P { DCGM_POLICY_OP_LE, "LESS_THAN_OR_EQUAL" },
                                       P { DCGM_POLICY_OP_CHANGED, "CHANGED" } })
        {
            auto result = StringToOperator(std::string(str));
            REQUIRE(result.has_value());
            CHECK(*result == op);
            CHECK(OperatorToString(op) == str);
        }
    }

    SECTION("Channel round-trip")
    {
        using P = std::pair<dcgmPolicyChannel_t, std::string_view>;
        for (auto const &[ch, str] : { P { DCGM_POLICY_CHANNEL_CONSOLE, "CONSOLE" },
                                       P { DCGM_POLICY_CHANNEL_CALLBACK, "CALLBACK" },
                                       P { DCGM_POLICY_CHANNEL_FILE, "FILE" } })
        {
            auto result = StringToChannel(std::string(str));
            REQUIRE(result.has_value());
            CHECK(*result == ch);
            CHECK(ChannelToString(ch) == str);
        }
    }
}

TEST_CASE("DcgmPolicyUtils - IsPathWithinDirectory")
{
    SECTION("Path under directory is accepted")
    {
        CHECK(IsPathWithinDirectory("/tmp/sub/file.yaml", "/tmp"));
        CHECK(IsPathWithinDirectory("/tmp/file.yaml", "/tmp/")); // trailing slash on directory
    }

    SECTION("Path outside directory is rejected")
    {
        CHECK_FALSE(IsPathWithinDirectory("/etc/passwd", "/tmp"));
    }

    SECTION("Sibling directory with shared prefix is rejected")
    {
        // "/tmpfoo" must not be treated as being under "/tmp"
        CHECK_FALSE(IsPathWithinDirectory("/tmpfoo/file.yaml", "/tmp"));
    }

    SECTION("Directory is canonicalized before matching")
    {
        CHECK(IsPathWithinDirectory("/tmp/sub/file.yaml", "/tmp/../tmp"));
    }

    SECTION("Empty directory matches nothing")
    {
        CHECK_FALSE(IsPathWithinDirectory("/tmp/file.yaml", ""));
    }
}

TEST_CASE("DcgmPolicyUtils - GetComponentUuid")
{
    EntityResolverTestContext context;
    auto callbacks = MakeEntityResolverCallbacks(context);
    DcgmCoreProxy coreProxy(callbacks);

    SECTION("Known GPU entity ID")
    {
        auto result = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_GPU, .entityId = 7 });
        REQUIRE(result.has_value());
        CHECK(result->data() == kGpuUuid7);
    }

    SECTION("Unknown GPU entity ID")
    {
        auto result = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_GPU, .entityId = 8 });
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_BADPARAM);
    }

    SECTION("Detached GPU entity ID still resolves")
    {
        context.gpuStatus = DcgmEntityStatusDetached;
        auto result       = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_GPU, .entityId = 7 });
        REQUIRE(result.has_value());
        CHECK(result->data() == kGpuUuid7);
    }

    SECTION("Lost GPU entity ID still resolves")
    {
        context.gpuStatus = DcgmEntityStatusLost;
        auto result       = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_GPU, .entityId = 7 });
        REQUIRE(result.has_value());
        CHECK(result->data() == kGpuUuid7);
    }

    SECTION("Non-unique fake GPU UUID")
    {
        context.gpuStatus = DcgmEntityStatusFake;
        context.gpus.emplace_back(8, kGpuUuid7);
        auto result = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_GPU, .entityId = 7 });
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_DUPLICATE_KEY);
    }

    SECTION("Unsupported entity group")
    {
        auto result = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_SWITCH, .entityId = 7 });
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_BADPARAM);
        CHECK(context.requestCount == 0);
    }

    SECTION("Core proxy error")
    {
        context.responseResult = DCGM_ST_GENERIC_ERROR;
        auto result            = GetComponentUuid(coreProxy, { .entityGroupId = DCGM_FE_GPU, .entityId = 7 });
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_GENERIC_ERROR);
    }
}

TEST_CASE("DcgmPolicyUtils - GetEntityId")
{
    EntityResolverTestContext context;
    auto callbacks = MakeEntityResolverCallbacks(context);
    DcgmCoreProxy coreProxy(callbacks);

    SECTION("Known component UUID")
    {
        auto result = GetEntityId(coreProxy, DCGM_FE_GPU, kGpuUuid7);
        REQUIRE(result.has_value());
        REQUIRE(result->has_value());
        CHECK(**result == 7);
    }

    SECTION("Unknown component UUID")
    {
        auto result = GetEntityId(coreProxy, DCGM_FE_GPU, kGpuUuidUnknown);
        REQUIRE(result.has_value());
        CHECK_FALSE(result->has_value());
    }

    SECTION("Inactive component UUID")
    {
        context.gpuStatus = GENERATE(DcgmEntityStatusUnknown,
                                     DcgmEntityStatusUnsupported,
                                     DcgmEntityStatusInaccessible,
                                     DcgmEntityStatusLost,
                                     DcgmEntityStatusDisabled,
                                     DcgmEntityStatusDetached);
        CAPTURE(context.gpuStatus);
        auto result = GetEntityId(coreProxy, DCGM_FE_GPU, kGpuUuid7);
        REQUIRE(result.has_value());
        CHECK_FALSE(result->has_value());
    }

    SECTION("Fake component UUID is active")
    {
        context.gpuStatus = DcgmEntityStatusFake;
        auto result       = GetEntityId(coreProxy, DCGM_FE_GPU, kGpuUuid7);
        REQUIRE(result.has_value());
        REQUIRE(result->has_value());
        CHECK(**result == 7);
    }

    SECTION("Unsupported entity group")
    {
        auto result = GetEntityId(coreProxy, DCGM_FE_SWITCH, kGpuUuid7);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_BADPARAM);
        CHECK(context.requestCount == 0);
    }

    SECTION("Core callback error")
    {
        context.postResult = DCGM_ST_GENERIC_ERROR;
        auto result        = GetEntityId(coreProxy, DCGM_FE_GPU, kGpuUuid7);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == DCGM_ST_GENERIC_ERROR);
    }
}

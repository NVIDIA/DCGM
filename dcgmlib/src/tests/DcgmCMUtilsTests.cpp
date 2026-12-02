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

#include <DcgmCMUtils.h>

#include <catch2/catch_all.hpp>

#include <array>
#include <initializer_list>
#include <string_view>

TEST_CASE("NvmlErrorToValue: FUNCTION_NOT_FOUND maps to NOT_SUPPORTED sentinels")
{
    REQUIRE(std::string_view { NvmlErrorToStringValue(NVML_ERROR_FUNCTION_NOT_FOUND) } == DCGM_STR_NOT_SUPPORTED);
    REQUIRE(NvmlErrorToInt64Value(NVML_ERROR_FUNCTION_NOT_FOUND) == DCGM_INT64_NOT_SUPPORTED);
    REQUIRE(NvmlErrorToInt32Value(NVML_ERROR_FUNCTION_NOT_FOUND) == DCGM_INT32_NOT_SUPPORTED);
    REQUIRE(NvmlErrorToDoubleValue(NVML_ERROR_FUNCTION_NOT_FOUND) == DCGM_FP64_NOT_SUPPORTED);
}

TEST_CASE("ComputeNvLinkLinkCounts: aggregates NVLink link states")
{
    auto makeStates = [](std::initializer_list<dcgmNvLinkLinkState_t> init) {
        std::array<dcgmNvLinkLinkState_t, DCGM_NVLINK_MAX_LINKS_PER_GPU> states {};
        states.fill(DcgmNvLinkLinkStateNotSupported);
        size_t i = 0;
        for (auto state : init)
        {
            states[i++] = state;
        }
        return states;
    };

    SECTION("non-NVLink GPU reports unsupported")
    {
        auto const states = makeStates({});
        auto const counts = ComputeNvLinkLinkCounts(states);
        CHECK_FALSE(counts.supported);
        CHECK(counts.active == 0);
        CHECK(counts.inactive == 0);
        CHECK(counts.total == 0);
    }

    SECTION("all links up")
    {
        std::array<dcgmNvLinkLinkState_t, DCGM_NVLINK_MAX_LINKS_PER_GPU> states {};
        states.fill(DcgmNvLinkLinkStateUp);
        auto const counts = ComputeNvLinkLinkCounts(states);
        CHECK(counts.supported);
        CHECK(counts.active == DCGM_NVLINK_MAX_LINKS_PER_GPU);
        CHECK(counts.inactive == 0);
        CHECK(counts.total == DCGM_NVLINK_MAX_LINKS_PER_GPU);
    }

    SECTION("partially degraded with one lane down")
    {
        auto const states = makeStates({ DcgmNvLinkLinkStateUp,
                                         DcgmNvLinkLinkStateUp,
                                         DcgmNvLinkLinkStateDown,
                                         DcgmNvLinkLinkStateUp });
        auto const counts = ComputeNvLinkLinkCounts(states);
        CHECK(counts.supported);
        CHECK(counts.active == 3);
        CHECK(counts.inactive == 1);
        CHECK(counts.total == 4);
    }

    SECTION("disabled links count as inactive")
    {
        auto const states = makeStates({ DcgmNvLinkLinkStateUp,
                                         DcgmNvLinkLinkStateDisabled,
                                         DcgmNvLinkLinkStateDown,
                                         DcgmNvLinkLinkStateDisabled });
        auto const counts = ComputeNvLinkLinkCounts(states);
        CHECK(counts.supported);
        CHECK(counts.active == 1);
        CHECK(counts.inactive == 3);
        CHECK(counts.total == 4);
    }

    SECTION("all links down")
    {
        auto const states = makeStates({ DcgmNvLinkLinkStateDown, DcgmNvLinkLinkStateDown });
        auto const counts = ComputeNvLinkLinkCounts(states);
        CHECK(counts.supported);
        CHECK(counts.active == 0);
        CHECK(counts.inactive == 2);
        CHECK(counts.total == 2);
    }
}

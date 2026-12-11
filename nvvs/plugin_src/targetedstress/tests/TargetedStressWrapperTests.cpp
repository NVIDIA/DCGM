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

#include <PluginInterface.h>
#include <PluginStrings.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <string_view>
#include <utility>

extern "C" {
unsigned int GetPluginInterfaceVersion(void);
dcgmReturn_t GetPluginInfo(unsigned int pluginInterfaceVersion, dcgmDiagPluginInfo_t *info);
}

SCENARIO("TargetedStress: wrapper advertises plugin metadata")
{
    dcgmDiagPluginInfo_t info {};
    auto const version = GetPluginInterfaceVersion();
    auto const result  = GetPluginInfo(version, &info);

    constexpr std::array<std::pair<std::string_view, dcgmPluginValue_t>, 13> expectedParameters { {
        { TS_STR_TEST_DURATION, DcgmPluginParamInt },
        { TS_STR_TARGET_PERF, DcgmPluginParamFloat },
        { TS_STR_TARGET_PERF_MIN_RATIO, DcgmPluginParamFloat },
        { TS_STR_TEMPERATURE_MAX, DcgmPluginParamFloat },
        { TS_STR_IS_ALLOWED, DcgmPluginParamBool },
        { TS_STR_USE_DGEMM, DcgmPluginParamBool },
        { TS_STR_CUDA_STREAMS_PER_GPU, DcgmPluginParamInt },
        { TS_STR_CUDA_OPS_PER_STREAM, DcgmPluginParamInt },
        { TS_STR_MAX_PCIE_REPLAYS, DcgmPluginParamInt },
        { TS_STR_MAX_MEMORY_CLOCK, DcgmPluginParamFloat },
        { TS_STR_MAX_GRAPHICS_CLOCK, DcgmPluginParamFloat },
        { TS_STR_SBE_ERROR_THRESHOLD, DcgmPluginParamInt },
        { TS_STR_ALWAYS_USE_TENSOR, DcgmPluginParamBool },
    } };

    CHECK(version == DCGM_DIAG_PLUGIN_INTERFACE_VERSION);
    REQUIRE(result == DCGM_ST_OK);
    CHECK(std::string_view(info.pluginName) == TS_PLUGIN_NAME);
    CHECK(std::string_view(info.description) == "This plugin will keep the list of GPUs at a constant stress level.");
    REQUIRE(info.numTests == 1);
    CHECK(std::string_view(info.tests[0].testName) == TS_PLUGIN_NAME);
    CHECK(std::string_view(info.tests[0].description)
          == "This plugin will keep the list of GPUs at a constant stress level.");
    CHECK(std::string_view(info.tests[0].testCategory) == TS_PLUGIN_CATEGORY);
    CHECK(info.tests[0].targetEntityGroup == DCGM_FE_GPU);
    REQUIRE(info.tests[0].numValidParameters == std::size(expectedParameters));
    for (size_t i = 0; i < std::size(expectedParameters); ++i)
    {
        CAPTURE(i);
        CHECK(std::string_view(info.tests[0].validParameters[i].parameterName) == expectedParameters[i].first);
        CHECK(info.tests[0].validParameters[i].parameterType == expectedParameters[i].second);
    }
}

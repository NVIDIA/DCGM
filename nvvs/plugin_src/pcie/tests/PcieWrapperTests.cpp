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

#include <PciePluginInfo.h>
#include <PluginInterface.h>
#include <PluginStrings.h>
#include <dcgm_fields.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

namespace
{
struct PcieWrapperTestFixture
{
    static constexpr std::pair<std::string_view, dcgmPluginValue_t> ExpectedParameters[] = {
        { PCIE_STR_TEST_PINNED, DcgmPluginParamBool },
        { PCIE_STR_TEST_UNPINNED, DcgmPluginParamBool },
        { PCIE_STR_TEST_P2P_ON, DcgmPluginParamBool },
        { PCIE_STR_TEST_P2P_OFF, DcgmPluginParamBool },
        { PCIE_STR_NVSWITCH_NON_FATAL_CHECK, DcgmPluginParamBool },
        { PCIE_STR_IS_ALLOWED, DcgmPluginParamBool },
        { PCIE_STR_INTS_PER_COPY, DcgmPluginParamInt },
        { PCIE_STR_ITERATIONS, DcgmPluginParamInt },
        { PCIE_STR_MIN_BANDWIDTH, DcgmPluginParamFloat },
        { PCIE_STR_MAX_LATENCY, DcgmPluginParamFloat },
        { PCIE_STR_MIN_PCI_GEN, DcgmPluginParamInt },
        { PCIE_STR_MIN_PCI_WIDTH, DcgmPluginParamInt },
        { PCIE_STR_MAX_PCIE_REPLAYS, DcgmPluginParamInt },
        { PCIE_STR_MAX_MEMORY_CLOCK, DcgmPluginParamFloat },
        { PCIE_STR_MAX_GRAPHICS_CLOCK, DcgmPluginParamFloat },
        { PCIE_STR_CRC_ERROR_THRESHOLD, DcgmPluginParamInt },
        { PCIE_SUBTEST_H2D_D2H_SINGLE_PINNED, DcgmPluginParamBool },
        { PCIE_SUBTEST_H2D_D2H_SINGLE_UNPINNED, DcgmPluginParamBool },
        { PCIE_SUBTEST_H2D_D2H_CONCURRENT_PINNED, DcgmPluginParamBool },
        { PCIE_SUBTEST_H2D_D2H_CONCURRENT_UNPINNED, DcgmPluginParamBool },
        { PCIE_SUBTEST_H2D_D2H_LATENCY_PINNED, DcgmPluginParamBool },
        { PCIE_SUBTEST_H2D_D2H_LATENCY_UNPINNED, DcgmPluginParamBool },
        { PCIE_SUBTEST_P2P_BW_P2P_ENABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_P2P_BW_P2P_DISABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_P2P_BW_CONCURRENT_P2P_ENABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_P2P_BW_CONCURRENT_P2P_DISABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_1D_EXCH_BW_P2P_ENABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_1D_EXCH_BW_P2P_DISABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_P2P_LATENCY_P2P_ENABLED, DcgmPluginParamBool },
        { PCIE_SUBTEST_P2P_LATENCY_P2P_DISABLED, DcgmPluginParamBool },
        { PCIE_STR_TEST_NVLINK_STATUS, DcgmPluginParamBool },
        { PCIE_STR_TEST_BROKEN_P2P, DcgmPluginParamBool },
        { SMSTRESS_STR_TEST_DURATION, DcgmPluginParamInt },
        { SMSTRESS_STR_TARGET_PERF, DcgmPluginParamFloat },
        { SMSTRESS_STR_TEMPERATURE_MAX, DcgmPluginParamInt },
        { SMSTRESS_STR_USE_DGEMM, DcgmPluginParamBool },
        { SMSTRESS_STR_MATRIX_DIM, DcgmPluginParamInt },
        { PCIE_STR_AER_THRESHOLD, DcgmPluginParamInt },
        { PCIE_STR_TEST_WITH_GEMM, DcgmPluginParamBool },
        { PCIE_STR_DISABLE_TESTS, DcgmPluginParamString },
        { PCIE_STR_GPU_NVLINKS_EXPECTED_UP, DcgmPluginParamInt },
        { PCIE_STR_NVSWITCH_NVLINKS_EXPECTED_UP, DcgmPluginParamInt },
        { PCIE_STR_PARALLEL_BW_CHECK_DURATION, DcgmPluginParamInt },
        { PCIE_STR_DONT_BIND_NUMA, DcgmPluginParamBool },
        { PCIE_STR_MAX_NVLINK_RECOVERY_ERRORS, DcgmPluginParamInt },
        { PCIE_STR_MAX_PCIE_CORRECTABLE_ERRORS, DcgmPluginParamFloat },
    };

    static constexpr unsigned int ExpectedFieldIds[] = {
        DCGM_FI_DEV_PCIE_REPLAY_TOTAL,
        DCGM_FI_DEV_NVLINK_THROUGHPUT_TOTAL,
        DCGM_FI_DEV_SXID_NON_FATAL_ERROR,
        DCGM_FI_DEV_SXID_FATAL_ERROR,
        DCGM_FI_DEV_NVLINK_RX_SYMBOL_ERROR_TOTAL,
        DCGM_FI_DEV_PCIE_CORRECTABLE_ERROR_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L0_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L1_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L2_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L3_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L4_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L5_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L6_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L7_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L8_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L9_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L10_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L11_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L12_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L13_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L14_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L15_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L16_TOTAL,
        DCGM_FI_DEV_NVLINK_REPLAY_ERROR_L17_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L0_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L1_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L2_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L3_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L4_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L5_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L6_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L7_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L8_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L9_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L10_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L11_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L12_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L13_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L14_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L15_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L16_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_L17_TOTAL,
        DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL,
        DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_EVENT_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_SUCCESSFUL_TOTAL,
        DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL,
        DCGM_FI_DEV_NVLINK_TX_PACKET_TOTAL,
        DCGM_FI_DEV_NVLINK_RX_PACKET_TOTAL,
        DCGM_FI_DEV_NVLINK_TX_BYTES_TOTAL,
        DCGM_FI_DEV_NVLINK_RX_BYTES_TOTAL,
        DCGM_FI_DEV_NVLINK_RX_PACKET_MALFORMED_TOTAL,
        DCGM_FI_DEV_NVLINK_RX_PACKET_DROPPED_TOTAL,
        DCGM_FI_DEV_NVLINK_INTEGRITY_ERROR_TOTAL,
    };

    static bool HasParameter(dcgmDiagPluginTest_t const &testInfo, std::string_view name, dcgmPluginValue_t type)
    {
        return std::any_of(testInfo.validParameters,
                           testInfo.validParameters + testInfo.numValidParameters,
                           [name, type](dcgmDiagPluginParameterInfo_t const &param) {
                               return param.parameterType == type && name == std::string_view(param.parameterName);
                           });
    }
};
} // namespace

SCENARIO_METHOD(PcieWrapperTestFixture, "PcieWrapper: advertises metadata and watched fields")
{
    STATIC_REQUIRE(std::size(ExpectedFieldIds) <= DCGM_MAX_PLUGIN_FIELD_IDS);

    GIVEN("an empty plugin info response")
    {
        dcgmDiagPluginInfo_t info {};

        WHEN("the loader queries the PCIe plugin contract")
        {
            size_t firstFieldCount             = 0;
            size_t secondFieldCount            = 0;
            unsigned int const *firstFieldIds  = GetFieldIds(firstFieldCount);
            unsigned int const *secondFieldIds = GetFieldIds(secondFieldCount);
            auto const interfaceVersion        = GetPluginInterfaceVersion();
            dcgmReturn_t const infoResponse    = GetPluginInfo(interfaceVersion, &info);

            THEN("all advertised metadata and watched fields match the loader contract")
            {
                CHECK(interfaceVersion == DCGM_DIAG_PLUGIN_INTERFACE_VERSION);
                REQUIRE(infoResponse == DCGM_ST_OK);
                CHECK(std::string(info.pluginName) == PCIE_PLUGIN_NAME);
                CHECK(std::string(info.description)
                      == "This plugin will exercise the PCIe bus for a given list of GPUs.");
                CHECK(info.numTests == 1);
                CHECK(std::string(info.tests[0].testName) == PCIE_PLUGIN_NAME);
                CHECK(std::string(info.tests[0].description)
                      == "This plugin will exercise the PCIe bus for a given list of GPUs.");
                CHECK(std::string(info.tests[0].testCategory) == PCIE_PLUGIN_CATEGORY);
                CHECK(info.tests[0].targetEntityGroup == DCGM_FE_GPU);
                CHECK(info.tests[0].numValidParameters == std::size(ExpectedParameters));
                for (auto const &[name, type] : ExpectedParameters)
                {
                    CAPTURE(name);
                    CHECK(HasParameter(info.tests[0], name, type));
                }

                REQUIRE(firstFieldIds != nullptr);
                CHECK(firstFieldIds == secondFieldIds);
                REQUIRE(firstFieldCount == std::size(ExpectedFieldIds));
                CHECK(secondFieldCount == firstFieldCount);
                for (auto const fieldId : ExpectedFieldIds)
                {
                    CAPTURE(fieldId);
                    CHECK(std::find(firstFieldIds, firstFieldIds + firstFieldCount, fieldId)
                          != firstFieldIds + firstFieldCount);
                }
            }
        }

        WHEN("the loader requests metadata through an incompatible interface version")
        {
            auto const requestedVersion
                = GENERATE(0u, DCGM_DIAG_PLUGIN_INTERFACE_VERSION - 1, DCGM_DIAG_PLUGIN_INTERFACE_VERSION + 1);
            CAPTURE(requestedVersion);

            info.numTests      = 7;
            info.pluginName[0] = 'x';
            info.pluginName[1] = '\0';

            dcgmReturn_t const infoResponse = GetPluginInfo(requestedVersion, &info);

            THEN("the plugin rejects the incompatible loader without changing its output")
            {
                CHECK(infoResponse == DCGM_ST_VER_MISMATCH);
                CHECK(info.numTests == 7);
                CHECK(std::string_view(info.pluginName) == "x");
            }
        }

        WHEN("the loader omits its plugin info output pointer")
        {
            dcgmReturn_t const infoResponse = GetPluginInfo(GetPluginInterfaceVersion(), nullptr);

            THEN("the plugin rejects the invalid loader request")
            {
                CHECK(infoResponse == DCGM_ST_BADPARAM);
            }
        }
    }
}

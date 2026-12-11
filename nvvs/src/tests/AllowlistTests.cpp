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
#include <DcgmError.h>
#include <Defer.hpp>
#include <KnownPlugins.hpp>
#include <NvvsCommon.h>
#include <ParsingUtility.h>
#include <PluginStrings.h>
#include <TempFile.hpp>
#include <catch2/catch_all.hpp>
#include <fstream>
#include <stdexcept>

#include <Allowlist.h>


namespace
{
struct AllowlistTestFixture
{
    NvvsCommon nvvsCommon;
};
} // namespace

#define VALID_ID   "1194"
#define INVALID_ID "1190"

using namespace DcgmNs::Nvvs;

class TestAllowlist : protected Allowlist
{
public:
    void WrapperUpdateGlobalsForDeviceId(const std::string &deviceId);
    TestAllowlist(NvvsCommon &nvvsCommon, const ConfigFileParser_v2 &parser)
        : Allowlist(nvvsCommon, parser)
    {}
};

static FrameworkConfig fwcfg;

// bool Allowlist::IsAllowlisted(std::string deviceId)
SCENARIO_METHOD(AllowlistTestFixture, "Allowlist is initialized when constructed", "[.]")
{
    try
    {
        ConfigFileParser_v2 parser(nvvsCommon, "", fwcfg);
        Allowlist wl(nvvsCommon, parser);
        WHEN("Allowlist is initialized")
        {
            THEN("Allowlist correctly returns status of device IDs")
            {
                CHECK(wl.IsAllowlisted(VALID_ID));
                CHECK(!wl.IsAllowlisted(INVALID_ID));
            }
        }
    }
    catch (std::runtime_error &e)
    {
        CHECK(false);
    }
}

SCENARIO_METHOD(AllowlistTestFixture, "All valid GPUs are in allowlist", "[.]")
{
    try
    {
        ConfigFileParser_v2 parser(nvvsCommon, "", fwcfg);
        Allowlist wl(nvvsCommon, parser);
        // Tesla K8
        CHECK(wl.IsAllowlisted("1194"));
        // Tesla K80 ("Stella Duo" Gemini)
        CHECK(wl.IsAllowlisted("102d"));
        // GP100 SKU 201
        CHECK(wl.IsAllowlisted("15fa"));
        // GP100 SKU 200
        CHECK(wl.IsAllowlisted("15fb"));
        // DGX Station GP100
        CHECK(wl.IsAllowlisted("15fc"));
        // Serial Number : PH400-C01-P0203
        CHECK(wl.IsAllowlisted("15f8"));
        // Serial Number : PH400 SKU 202
        CHECK(wl.IsAllowlisted("15f7"));
        // GP100 Bringup - eris-l64-test12*
        CHECK(wl.IsAllowlisted("15ff"));
        // Tesla P100-SXM2-16GB
        CHECK(wl.IsAllowlisted("15f9"));
        // Tesla Stella Solo - Internal only
        CHECK(wl.IsAllowlisted("102f"));
        // Tesla K40d ("Stella" DFF)
        CHECK(wl.IsAllowlisted("102e"));
        // Tesla K40m
        CHECK(wl.IsAllowlisted("1023"));
        // Tesla K40c
        CHECK(wl.IsAllowlisted("1024"));
        // Tesla K40t ("Atlas" TTP) - values copied from Tesla K40c
        CHECK(wl.IsAllowlisted("102a"));
        // Tesla K40s - values copied from Tesla K40c
        CHECK(wl.IsAllowlisted("1029"));
        // Tesla K20X - values copied from Tesla K20xm
        CHECK(wl.IsAllowlisted("101e"));
        // Tesla K20Xm
        CHECK(wl.IsAllowlisted("1021"));
        // Tesla K20c - values copied from Tesla K20xm (except power)
        CHECK(wl.IsAllowlisted("1022"));
        // Tesla K20m - values copied from Tesla K20xm
        CHECK(wl.IsAllowlisted("1028"));
        // Tesla K20X
        CHECK(wl.IsAllowlisted("1020"));
        // Tesla K10
        CHECK(wl.IsAllowlisted("118f"));
        // Quadro M6000 //Not supported officially for NVVS
        CHECK(wl.IsAllowlisted("17f0"));
        // Quadro M5000
        CHECK(wl.IsAllowlisted("13f0"));
        // GeForce GTX TITAN X
        CHECK(wl.IsAllowlisted("17c2"));
        // Tesla M60
        CHECK(wl.IsAllowlisted("13f2"));
        // Tesla M6 (Copied from Tesla M60)
        CHECK(wl.IsAllowlisted("13f3"));
        // Tesla M40
        CHECK(wl.IsAllowlisted("17fd"));
        // Tesla M4
        CHECK(wl.IsAllowlisted("1431"));
        // Mostly copied from Tesla M40
        CHECK(wl.IsAllowlisted("13bd"));
        // Serial Number: PG503-A00-P0447
        CHECK(wl.IsAllowlisted("1dbd"));
        // Tesla GV100 DGX Station - Part number 692-2G500-0201-300
        CHECK(wl.IsAllowlisted("1db2"));
        // Tesla GV100 SXM2-32GB SKU 895
        CHECK(wl.IsAllowlisted("1db1"));
        // Tesla GV100 SXM2-16GB SKU 890
        CHECK(wl.IsAllowlisted("1db0"));
        // Tesla GV100 PCIE-16GB SKU 893
        CHECK(wl.IsAllowlisted("1db4"));
        // Tesla V100-SXM2-32GB-LS - PG503 SKU 203
        CHECK(wl.IsAllowlisted("1db5"));
        // Tesla V100 PCI-E-32GB (Passive) - PG500 SKU 202
        CHECK(wl.IsAllowlisted("1db6"));
        // Tesla P40
        CHECK(wl.IsAllowlisted("1b38"));
        // Tesla P10
        CHECK(wl.IsAllowlisted("1b39"));
        // Tesla P6
        CHECK(wl.IsAllowlisted("1bb4"));
        // Tesla P4
        CHECK(wl.IsAllowlisted("1bb3"));
        // Tesla V100-HS
        CHECK(wl.IsAllowlisted("1db3"));
        // Tesla V100 32GB
        CHECK(wl.IsAllowlisted("1db5"));
        // Tesla V100 DGX-Station 32GB
        CHECK(wl.IsAllowlisted("1db7"));
        // Tesla V100 DGX-Station 32GB
        CHECK(wl.IsAllowlisted("1db8"));
        // Tesla T4 - TU104_PG183_SKU200
        CHECK(wl.IsAllowlisted("1eb8"));
        // Tesla T40 - TU102-895
        CHECK(wl.IsAllowlisted("1e38"));
        // PRIS TS1
        CHECK(wl.IsAllowlisted("2236", "149d"));
        // A10c/noc
        CHECK(wl.IsAllowlisted("2236", "1482"));
        // A800 watercooled
        CHECK(wl.IsAllowlisted("20f3", "179C"));
        // A800
        CHECK(wl.IsAllowlisted("20f3"));
    }
    catch (std::runtime_error &e)
    {
        CHECK(false);
    }
}

SCENARIO_METHOD(AllowlistTestFixture, "Allowlist provides default values for device", "[.]")
{
    try
    {
        ConfigFileParser_v2 parser(nvvsCommon, "", fwcfg);
        Allowlist wl(nvvsCommon, parser);
        TestParameters tp;
        GIVEN("valid id, valid test")
        {
            const std::string id       = "102d";
            const std::string testName = SMSTRESS_PLUGIN_NAME;

            // For some amazing reason, when we are getting the test parameters, we
            // free the memory too... so without setting them first, we get a segfault
            tp.AddDouble(SMSTRESS_STR_TARGET_PERF, 0.0);
            tp.AddString(SMSTRESS_STR_USE_DGEMM, "True");
            tp.AddDouble(SMSTRESS_STR_TEMPERATURE_MAX, 0.0);

            wl.GetDefaultsByDeviceId(testName, id, &tp);

            CHECK(tp.GetDouble(SMSTRESS_STR_TARGET_PERF) == 950.0);
            CHECK(tp.GetString(SMSTRESS_STR_USE_DGEMM) == "False");
            CHECK(tp.GetDouble(SMSTRESS_STR_TEMPERATURE_MAX) == 0.0);
        }
    }
    catch (std::runtime_error &e)
    {
        CHECK(false);
    }
}

SCENARIO_METHOD(AllowlistTestFixture, "UpdateGlobalsForDeviceId sets the appropriate global flags", "[.]")
{
    try
    {
        ConfigFileParser_v2 parser(nvvsCommon, "", fwcfg);
        TestAllowlist wl(nvvsCommon, parser);

        GIVEN("An ID that requires global change")
        {
            std::string id = "102d";
            WHEN("clocksEventIgnoreMask is blank")
            {
                nvvsCommon.clocksEventIgnoreMask = DCGM_INT64_BLANK;
                THEN("UpdateGlobalsForDeviceId sets clocksEvent mask")
                {
                    wl.WrapperUpdateGlobalsForDeviceId(id);
                    CHECK(nvvsCommon.clocksEventIgnoreMask == MAX_CLOCKS_EVENT_IGNORE_MASK_VALUE);
                }
            }

            WHEN("clocksEventIgnoreMask is not blank")
            {
                nvvsCommon.clocksEventIgnoreMask = 1;
                THEN("UpdateGlobalsForDeviceId does not set clocks event mask")
                {
                    wl.WrapperUpdateGlobalsForDeviceId(id);
                    CHECK(nvvsCommon.clocksEventIgnoreMask == 1);
                }
            }
        }

        GIVEN("An ID that does not require global change")
        {
            std::string id = "0000";

            WHEN("clocksEventIgnoreMask is blank")
            {
                nvvsCommon.clocksEventIgnoreMask = DCGM_INT64_BLANK;
                THEN("UpdateGlobalsForDeviceId does not set clocksEvent mask")
                {
                    wl.WrapperUpdateGlobalsForDeviceId(id);
                    CHECK(nvvsCommon.clocksEventIgnoreMask == DCGM_INT64_BLANK);
                }
            }

            WHEN("clocksEventIgnoreMask is not blank")
            {
                nvvsCommon.clocksEventIgnoreMask = 1;
                THEN("UpdateGlobalsForDeviceId does not set clocksEvent mask")
                {
                    wl.WrapperUpdateGlobalsForDeviceId(id);
                    CHECK(nvvsCommon.clocksEventIgnoreMask == 1);
                }
            }
        }
    }
    catch (std::runtime_error &e)
    {
        CHECK(false);
    }
}

void TestAllowlist::WrapperUpdateGlobalsForDeviceId(const std::string &deviceId)
{
    UpdateGlobalsForDeviceId(deviceId);
}

TEST_CASE_METHOD(AllowlistTestFixture, "Allowlist applies configured defaults and global clock masks")
{
    ConfigFileParser_v2 parser(nvvsCommon, "", fwcfg);
    REQUIRE(parser.Init());

    SECTION("known device ids are allowlisted")
    {
        Allowlist wl(nvvsCommon, parser);

        CHECK(wl.IsAllowlisted(VALID_ID));
        CHECK_FALSE(wl.IsAllowlisted(INVALID_ID));
        CHECK(wl.IsAllowlisted("2236", "149d"));
    }

    SECTION("device-specific defaults override bootstrap values")
    {
        Allowlist wl(nvvsCommon, parser);
        TestParameters tp;
        tp.AddDouble(SMSTRESS_STR_TARGET_PERF, 0.0);
        tp.AddString(SMSTRESS_STR_USE_DGEMM, "True");
        tp.AddDouble(SMSTRESS_STR_TEMPERATURE_MAX, 0.0);

        wl.GetDefaultsByDeviceId(SMSTRESS_PLUGIN_NAME, "102d", &tp);

        CHECK(tp.GetDouble(SMSTRESS_STR_TARGET_PERF) == 950.0);
        CHECK(tp.GetString(SMSTRESS_STR_USE_DGEMM) == "False");
        CHECK(tp.GetDouble(SMSTRESS_STR_TEMPERATURE_MAX) == 0.0);
    }

    SECTION("global clock masks are applied only when unset")
    {
        TestAllowlist wl(nvvsCommon, parser);

        nvvsCommon.clocksEventIgnoreMask = DCGM_INT64_BLANK;
        wl.WrapperUpdateGlobalsForDeviceId("102d");
        CHECK(nvvsCommon.clocksEventIgnoreMask == MAX_CLOCKS_EVENT_IGNORE_MASK_VALUE);

        nvvsCommon.clocksEventIgnoreMask = DCGM_INT64_BLANK;
        wl.WrapperUpdateGlobalsForDeviceId("1df6");
        CHECK(nvvsCommon.clocksEventIgnoreMask == DCGM_CLOCKS_EVENT_REASON_SW_THERMAL);

        nvvsCommon.clocksEventIgnoreMask = DCGM_INT64_BLANK;
        wl.WrapperUpdateGlobalsForDeviceId("1e30");
        CHECK(nvvsCommon.clocksEventIgnoreMask
              == (DCGM_CLOCKS_EVENT_REASON_HW_SLOWDOWN | DCGM_CLOCKS_EVENT_REASON_HW_THERMAL
                  | DCGM_CLOCKS_EVENT_REASON_SW_THERMAL));

        nvvsCommon.clocksEventIgnoreMask = 1;
        wl.WrapperUpdateGlobalsForDeviceId("102d");
        CHECK(nvvsCommon.clocksEventIgnoreMask == 1);
    }
}

TEST_CASE_METHOD(AllowlistTestFixture, "Allowlist: FillMap skips unrecognized plugin keys")
{
    FrameworkConfig fc;

    SECTION("unknown key with flat map is skipped without error")
    {
        auto configFile = TempFile::MakeUniqueRandom("%YAML 1.2\n"
                                                     "---\n"
                                                     "skus:\n"
                                                     "- id: test-sku-flat\n"
                                                     "  unknown_plugin:\n"
                                                     "    is_allowed: true\n"
                                                     "  diagnostic:\n"
                                                     "    is_allowed: true\n"
                                                     "    test_duration: 30\n",
                                                     "allowlist-unknown-flat-");

        ConfigFileParser_v2 parser(nvvsCommon, configFile->Path().string(), fc);
        REQUIRE(parser.Init());

        Allowlist wl(nvvsCommon, parser);

        CHECK(wl.IsAllowlisted("test-sku-flat"));

        TestParameters tp;
        tp.AddDouble(DIAGNOSTIC_STR_TEST_DURATION, 0.0);
        tp.AddString(DIAGNOSTIC_STR_IS_ALLOWED, "False");
        wl.GetDefaultsByDeviceId(DIAGNOSTIC_PLUGIN_NAME, "test-sku-flat", &tp);

        CHECK(tp.GetDouble(DIAGNOSTIC_STR_TEST_DURATION) == 30.0);
        CHECK(tp.GetString(DIAGNOSTIC_STR_IS_ALLOWED) == "True");
    }

    SECTION("unknown key with nested map is skipped without error")
    {
        auto configFile = TempFile::MakeUniqueRandom("%YAML 1.2\n"
                                                     "---\n"
                                                     "skus:\n"
                                                     "- id: test-sku-nested\n"
                                                     "  mndiag:\n"
                                                     "    mnnvbandwidth:\n"
                                                     "      is_allowed: true\n"
                                                     "  diagnostic:\n"
                                                     "    is_allowed: true\n"
                                                     "    test_duration: 60\n",
                                                     "allowlist-unknown-nested-");

        ConfigFileParser_v2 parser(nvvsCommon, configFile->Path().string(), fc);
        REQUIRE(parser.Init());

        Allowlist wl(nvvsCommon, parser);

        CHECK(wl.IsAllowlisted("test-sku-nested"));

        TestParameters tp;
        tp.AddDouble(DIAGNOSTIC_STR_TEST_DURATION, 0.0);
        tp.AddString(DIAGNOSTIC_STR_IS_ALLOWED, "False");
        wl.GetDefaultsByDeviceId(DIAGNOSTIC_PLUGIN_NAME, "test-sku-nested", &tp);

        CHECK(tp.GetDouble(DIAGNOSTIC_STR_TEST_DURATION) == 60.0);
        CHECK(tp.GetString(DIAGNOSTIC_STR_IS_ALLOWED) == "True");
    }

    SECTION("known plugin keys are unaffected alongside unknown keys")
    {
        auto configFile = TempFile::MakeUniqueRandom("%YAML 1.2\n"
                                                     "---\n"
                                                     "skus:\n"
                                                     "- id: test-sku-mixed\n"
                                                     "  future_subsystem:\n"
                                                     "    nested_param: 99\n"
                                                     "  targeted_stress:\n"
                                                     "    is_allowed: true\n"
                                                     "    target_stress: 500\n"
                                                     "  pcie:\n"
                                                     "    is_allowed: true\n",
                                                     "allowlist-mixed-keys-");

        ConfigFileParser_v2 parser(nvvsCommon, configFile->Path().string(), fc);
        REQUIRE(parser.Init());

        Allowlist wl(nvvsCommon, parser);

        CHECK(wl.IsAllowlisted("test-sku-mixed"));

        TestParameters tsTp;
        tsTp.AddDouble(TS_STR_TARGET_PERF, 0.0);
        tsTp.AddString(TS_STR_IS_ALLOWED, "False");
        wl.GetDefaultsByDeviceId(TS_PLUGIN_NAME, "test-sku-mixed", &tsTp);

        CHECK(tsTp.GetDouble(TS_STR_TARGET_PERF) == 500.0);
        CHECK(tsTp.GetString(TS_STR_IS_ALLOWED) == "True");

        TestParameters pcieTp;
        pcieTp.AddString(PCIE_STR_IS_ALLOWED, "False");
        wl.GetDefaultsByDeviceId(PCIE_PLUGIN_NAME, "test-sku-mixed", &pcieTp);

        CHECK(pcieTp.GetString(PCIE_STR_IS_ALLOWED) == "True");
    }
}

TEST_CASE_METHOD(AllowlistTestFixture, "Allowlist: baked-in diag-skus keys are all recognized")
{
    FrameworkConfig fc;
    ConfigFileParser_v2 parser(nvvsCommon, "", fc);
    REQUIRE(parser.Init());

    auto const &plugins     = KnownPluginNames();
    auto const &nonNvvsKeys = KnownNonNvvsSkuKeys();

    for (auto const &[skuId, skuNode] : parser.GetSkus())
    {
        CAPTURE(skuId);
        for (auto it = skuNode.begin(); it != skuNode.end(); ++it)
        {
            std::string const key = it->first.Scalar();
            if (key == "name" || key == "id")
            {
                continue;
            }
            CAPTURE(key);
            CHECK((plugins.contains(key) || nonNvvsKeys.contains(key)));
        }
    }
}

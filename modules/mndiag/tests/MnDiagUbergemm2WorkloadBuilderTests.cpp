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

#include <MnDiagUbergemm2WorkloadBuilder.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <json/json.h>

#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace DcgmNs::MnDiag;
using namespace Catch::Matchers;

// ---------------------------------------------------------------------------
// BuildUbergemm2WorkloadJson tests
// ---------------------------------------------------------------------------

class Ubergemm2WorkloadBuilderTestFixture
{
protected:
    /** Parse a JSON string into a Json::Value, failing the test on parse errors. */
    static Json::Value ParseJson(std::string const &jsonStr)
    {
        Json::Value root;
        Json::CharReaderBuilder readerBuilder;
        std::string errors;
        std::istringstream stream(jsonStr);
        REQUIRE(Json::parseFromStream(readerBuilder, stream, &root, &errors));
        return root;
    }

    /** Return the names of all workload launchers. */
    static std::set<std::string> LauncherNames(Json::Value const &root)
    {
        std::set<std::string> names;
        for (auto const &launcher : root["init"]["workload_launchers"])
        {
            names.insert(launcher["name"].asString());
        }
        return names;
    }

    /** Return the names of all streams. */
    static std::set<std::string> StreamNames(Json::Value const &root)
    {
        std::set<std::string> names;
        for (auto const &stream : root["init"]["streams"])
        {
            names.insert(stream["name"].asString());
        }
        return names;
    }

    /** Return the (name, spec) pairs of all streams in declaration order. */
    static std::vector<std::pair<std::string, std::string>> StreamLayout(Json::Value const &root)
    {
        std::vector<std::pair<std::string, std::string>> layout;
        for (auto const &stream : root["init"]["streams"])
        {
            layout.emplace_back(stream["name"].asString(), stream["spec"].asString());
        }
        return layout;
    }

    /** Find a launcher by name. */
    static Json::Value FindLauncher(Json::Value const &root, std::string const &name)
    {
        for (auto const &launcher : root["init"]["workload_launchers"])
        {
            if (launcher["name"].asString() == name)
            {
                return launcher;
            }
        }
        return {};
    }

    /** Find a stream by name. */
    static Json::Value FindStream(Json::Value const &root, std::string const &name)
    {
        for (auto const &stream : root["init"]["streams"])
        {
            if (stream["name"].asString() == name)
            {
                return stream;
            }
        }
        return {};
    }

    Ubergemm2WorkloadConfig config;
};

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: default GC config produces valid JSON structure")
{
    GIVEN("a default GC workload config")
    {
        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is valid JSON with the expected top-level structure")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);

                CHECK(root.isMember("init"));
                CHECK(root.isMember("workload"));
                CHECK(root["init"].isMember("streams"));
                CHECK(root["init"].isMember("sync_launchers"));
                CHECK(root["init"].isMember("workload_launchers"));
                CHECK(root["workload"].isMember("repeat"));
                CHECK(root["workload"].isMember("phases"));
            }

            AND_THEN("NCCL init is absent for GC workload")
            {
                auto root = ParseJson(*result);
                CHECK_FALSE(root["init"].isMember("nccl"));
            }

            AND_THEN("streams contain GEMM and COPY but not NCCL")
            {
                auto root  = ParseJson(*result);
                auto names = StreamNames(root);
                CHECK(names.contains("GEMM"));
                CHECK(names.contains("COPY"));
                CHECK_FALSE(names.contains("NCCL"));
            }

            AND_THEN("launchers contain high and idle for GEMM and COPY")
            {
                auto root  = ParseJson(*result);
                auto names = LauncherNames(root);
                CHECK(names.contains("gemm_high"));
                CHECK(names.contains("gemm_idle"));
                CHECK(names.contains("copy_high"));
                CHECK(names.contains("copy_idle"));
                CHECK_FALSE(names.contains("nccl_high"));
                CHECK_FALSE(names.contains("nccl_idle"));
            }

            AND_THEN("the phase program has 4 phases: sync-work-sync-work")
            {
                auto root          = ParseJson(*result);
                auto const &phases = root["workload"]["phases"];
                REQUIRE(phases.size() == 4);
                CHECK(phases[0]["type"].asString() == "sync");
                CHECK(phases[1]["type"].asString() == "work");
                CHECK(phases[2]["type"].asString() == "sync");
                CHECK(phases[3]["type"].asString() == "work");
            }

            AND_THEN("the edge sync uses all_streams and no network_sync for GC")
            {
                auto root        = ParseJson(*result);
                auto const &sync = root["init"]["sync_launchers"][0];
                CHECK(sync["name"].asString() == "edge");
                CHECK(sync["all_streams"].asBool() == true);
                CHECK(sync["network_sync"].asBool() == false);
                CHECK(sync["cpu_sync"].asBool() == false);
            }

            AND_THEN("inner loops default to max(floor(freq), 10)")
            {
                auto root             = ParseJson(*result);
                unsigned int expected = std::max(static_cast<unsigned int>(std::floor(config.freq)), 10u);
                CHECK(root["workload"]["repeat"]["loops"].asUInt() == expected);
                CHECK(root["workload"]["repeat"]["check"].asBool() == true);
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: each workload letter produces correct streams and launchers")
{
    auto workload = GENERATE("G", "C", "N", "GC", "GN", "CN", "GCN");
    CAPTURE(workload);

    GIVEN(std::string("workload=") + workload)
    {
        config.workload = workload;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result succeeds")
            {
                REQUIRE(result.has_value());
                auto root      = ParseJson(*result);
                auto streams   = StreamNames(root);
                auto launchers = LauncherNames(root);

                std::string workloadStr(workload);
                bool hasG = workloadStr.find('G') != std::string::npos;
                bool hasC = workloadStr.find('C') != std::string::npos;
                bool hasN = workloadStr.find('N') != std::string::npos;

                CHECK(streams.contains("GEMM") == hasG);
                CHECK(streams.contains("COPY") == hasC);
                CHECK(streams.contains("NCCL") == hasN);

                CHECK(launchers.contains("gemm_high") == hasG);
                CHECK(launchers.contains("gemm_idle") == hasG);
                CHECK(launchers.contains("copy_high") == hasC);
                CHECK(launchers.contains("copy_idle") == hasC);
                CHECK(launchers.contains("nccl_high") == hasN);
                CHECK(launchers.contains("nccl_idle") == hasN);

                // NCCL init present only when N in workload
                CHECK(root["init"].isMember("nccl") == hasN);

                // Edge sync has network_sync only when N is present
                CHECK(root["init"]["sync_launchers"][0]["network_sync"].asBool() == hasN);
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: streams are declared COPY, NCCL, GEMM so GEMM takes the remaining SMs")
{
    using Layout = std::vector<std::pair<std::string, std::string>>;

    auto [workload, expected] = GENERATE(table<std::string, Layout>({
        { "G", { { "GEMM", "*" } } },
        { "C", { { "COPY", "2*" } } },
        { "N", { { "NCCL", "48+" } } },
        { "GC", { { "COPY", "2*" }, { "GEMM", "*" } } },
        { "GN", { { "NCCL", "48+" }, { "GEMM", "*" } } },
        { "CN", { { "COPY", "2*" }, { "NCCL", "48+" } } },
        { "GCN", { { "COPY", "2*" }, { "NCCL", "48+" }, { "GEMM", "*" } } },
        { "NGC", { { "COPY", "2*" }, { "NCCL", "48+" }, { "GEMM", "*" } } },
    }));
    CAPTURE(workload);

    GIVEN("workload=" + workload + " with NET_sm_count=48")
    {
        config.workload   = workload;
        config.netSmCount = 48;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the streams appear in the expected order with the expected specs")
            {
                REQUIRE(result.has_value());
                CHECK(StreamLayout(ParseJson(*result)) == expected);
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: freq and duty correctly compute pulse_width")
{
    GIVEN("custom freq and duty values")
    {
        config.freq     = 100.0;
        config.duty     = 0.3;
        config.workload = "G";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("high pulse_width = duty / freq and low pulse_width = (1-duty) / freq")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);

                double expectedHigh = 0.3 / 100.0;
                double expectedLow  = 0.7 / 100.0;

                auto gemmHigh = FindLauncher(root, "gemm_high");
                auto gemmIdle = FindLauncher(root, "gemm_idle");

                CHECK_THAT(gemmHigh["pulse_width"].asDouble(), WithinRel(expectedHigh, 1e-10));
                CHECK_THAT(gemmIdle["pulse_width"].asDouble(), WithinRel(expectedLow, 1e-10));
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: dynamic_adj enables pulse_resize")
{
    GIVEN("dynamic_adj is enabled")
    {
        config.dynamicAdj = true;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("recalc.pulse_resize is enabled with modulo 1")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK(root.isMember("recalc"));
                CHECK(root["recalc"]["pulse_resize"]["enabled"].asBool() == true);
                CHECK(root["recalc"]["pulse_resize"]["modulo"].asInt() == 1);
            }
        }
    }

    GIVEN("dynamic_adj is disabled")
    {
        config.dynamicAdj = false;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("recalc section is absent")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK_FALSE(root.isMember("recalc"));
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: library token renames")
{
    GIVEN("MM_lib is CUBLAS_LT (legacy token)")
    {
        config.workload = "G";
        config.mmLib    = "CUBLAS_LT";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the GEMM launcher libtype is CUBLASLT")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto gemm = FindLauncher(root, "gemm_high");
                CHECK(gemm["libtype"].asString() == "CUBLASLT");
            }
        }
    }

    GIVEN("MM_lib is CUSPARSE_LT (legacy token)")
    {
        config.workload = "G";
        config.mmLib    = "CUSPARSE_LT";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the GEMM launcher libtype is CUSPARSELT")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto gemm = FindLauncher(root, "gemm_high");
                CHECK(gemm["libtype"].asString() == "CUSPARSELT");
            }
        }
    }

    GIVEN("MM_lib is already CUBLASLT (no rename needed)")
    {
        config.workload = "G";
        config.mmLib    = "CUBLASLT";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the GEMM launcher libtype remains CUBLASLT")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto gemm = FindLauncher(root, "gemm_high");
                CHECK(gemm["libtype"].asString() == "CUBLASLT");
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: NET_link_order pair renamed to pairs")
{
    GIVEN("netLinkOrder is 'pair'")
    {
        config.workload     = "N";
        config.netLinkOrder = "pair";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the NCCL launcher uses 'pairs'")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto nccl = FindLauncher(root, "nccl_high");
                CHECK(nccl["nccl_copy_mode"].asString() == "pairs");
            }
        }
    }

    GIVEN("netLinkOrder is 'snake'")
    {
        config.workload     = "N";
        config.netLinkOrder = "snake";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the NCCL launcher uses 'snake' (no rename)")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto nccl = FindLauncher(root, "nccl_high");
                CHECK(nccl["nccl_copy_mode"].asString() == "snake");
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: CE_type=H maps to CE/HOST and CE_type=D maps to SM/DEV")
{
    GIVEN("CE_type=H")
    {
        config.workload = "C";
        config.ceType   = "H";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("copy_mode=CE and copy_dst=HOST")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto copy = FindLauncher(root, "copy_high");
                CHECK(copy["copy_mode"].asString() == "CE");
                CHECK(copy["copy_dst"].asString() == "HOST");
            }
        }
    }

    GIVEN("CE_type=D")
    {
        config.workload = "C";
        config.ceType   = "D";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("copy_mode=SM and copy_dst=DEV")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto copy = FindLauncher(root, "copy_high");
                CHECK(copy["copy_mode"].asString() == "SM");
                CHECK(copy["copy_dst"].asString() == "DEV");
            }
        }
    }

    GIVEN("CE_type=X (invalid)")
    {
        config.workload = "C";
        config.ceType   = "X";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("Invalid CE_type"));
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: NCCL config present only when N in workload")
{
    GIVEN("workload=GC (no N)")
    {
        config.workload = "GC";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("nccl init is absent and no NCCL launchers exist")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK_FALSE(root["init"].isMember("nccl"));

                auto names = LauncherNames(root);
                CHECK_FALSE(names.contains("nccl_high"));
                CHECK_FALSE(names.contains("nccl_idle"));
            }
        }
    }

    GIVEN("workload=GCN (has N)")
    {
        config.workload = "GCN";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("nccl init is present with correct structure")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK(root["init"]["nccl"]["enabled"].asBool() == true);
                CHECK(root["init"]["nccl"]["cgaClusterSize"].asInt() == 2);
                CHECK(root["init"]["nccl"]["netName"].asString() == "");

                auto names = LauncherNames(root);
                CHECK(names.contains("nccl_high"));
                CHECK(names.contains("nccl_idle"));
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: GEMM parameters map correctly")
{
    GIVEN("custom GEMM parameters")
    {
        config.workload = "G";
        config.mmType   = "H_H_HHH";
        config.mmLib    = "CUBLASLT";
        config.mmM      = 1024;
        config.mmMPerSm = 64;
        config.mmN      = 2048;
        config.mmAlgo   = "3";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the GEMM launcher has the correct parameters")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto gemm = FindLauncher(root, "gemm_high");

                CHECK(gemm["algotype"].asString() == "GEMM");
                CHECK(gemm["libtype"].asString() == "CUBLASLT");
                CHECK(gemm["datatype"].asString() == "H_H_HHH");
                CHECK(gemm["M"].asInt() == 1024);
                CHECK(gemm["M_per_sm"].asInt() == 64);
                CHECK(gemm["N"].asInt() == 2048);
                CHECK(gemm["algo"].asString() == "3");
            }

            AND_THEN("the GEMM stream uses all remaining SMs")
            {
                auto root   = ParseJson(*result);
                auto stream = FindStream(root, "GEMM");
                CHECK(stream["spec"].asString() == "*");
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: NCCL parameters map correctly")
{
    GIVEN("workload with N and custom NCCL parameters")
    {
        config.workload     = "GN";
        config.netLinkOrder = "pairs";
        config.netSmCount   = 48;
        config.netSize      = 1073741824;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the NCCL launcher has the correct parameters")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto nccl = FindLauncher(root, "nccl_high");

                CHECK(nccl["algotype"].asString() == "NCCL_COPY");
                CHECK(nccl["nccl_copy_mode"].asString() == "pairs");
                CHECK(nccl["copy_buff"].asInt() == 1073741824);
            }

            AND_THEN("the NCCL stream has the correct SM spec")
            {
                auto root   = ParseJson(*result);
                auto stream = FindStream(root, "NCCL");
                CHECK(stream["spec"].asString() == "48+");
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: Copy parameters map correctly")
{
    GIVEN("custom copy parameters with CE_type=H")
    {
        config.workload = "C";
        config.ceType   = "H";
        config.ceSize   = 500000;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the COPY launcher has the correct parameters")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                auto copy = FindLauncher(root, "copy_high");

                CHECK(copy["algotype"].asString() == "COPY");
                CHECK(copy["copy_mode"].asString() == "CE");
                CHECK(copy["copy_dst"].asString() == "HOST");
                CHECK(copy["copy_buff"].asInt() == 500000);
            }

            AND_THEN("the COPY stream requests two SMs")
            {
                auto root   = ParseJson(*result);
                auto stream = FindStream(root, "COPY");
                CHECK(stream["spec"].asString() == "2*");
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: inner_loops computation")
{
    GIVEN("freq=10000 (high frequency)")
    {
        config.freq = 10000.0;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("loops = floor(10000) = 10000")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK(root["workload"]["repeat"]["loops"].asUInt() == 10000);
            }
        }
    }

    GIVEN("freq=5.7 (low frequency)")
    {
        config.freq = 5.7;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("loops = max(floor(5.7), 10) = 10")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK(root["workload"]["repeat"]["loops"].asUInt() == 10);
            }
        }
    }

    GIVEN("freq=15.3 (above minimum)")
    {
        config.freq = 15.3;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("loops = floor(15.3) = 15")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);
                CHECK(root["workload"]["repeat"]["loops"].asUInt() == 15);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Error cases for BuildUbergemm2WorkloadJson
// ---------------------------------------------------------------------------

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: invalid freq or duty")
{
    GIVEN("freq=0")
    {
        config.freq = 0.0;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about freq")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("negative freq")
    {
        config.freq = -100.0;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about freq")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("duty=0")
    {
        config.duty = 0.0;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about duty")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }

    GIVEN("duty=1")
    {
        config.duty = 1.0;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about duty")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }

    GIVEN("duty > 1")
    {
        config.duty = 1.5;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about duty")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture, "Ubergemm2WorkloadBuilder: invalid workload strings")
{
    GIVEN("empty workload")
    {
        config.workload = "";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("empty"));
            }
        }
    }

    GIVEN("workload with invalid letter")
    {
        config.workload = "GX";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about invalid letter")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("Invalid workload letter"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ParseFlatParamsToConfig tests
// ---------------------------------------------------------------------------

class ParseFlatParamsTestFixture : public Ubergemm2WorkloadBuilderTestFixture
{
protected:
    /** Return the default mnubergemm parameter map. */
    static std::unordered_map<std::string, std::string> DefaultFlatParams()
    {
        return { { "workload", "GC" },        { "time_to_run", "3600" },
                 { "max_workload", "65536" }, { "MM_max_workload", "65536" },
                 { "CE_type", "H" },          { "MM_N", "0" },
                 { "CE_size", "200000" },     { "MM_type", "ST_ST_SSS" },
                 { "MM_M_per_sm", "32" },     { "freq", "10000" },
                 { "duty", "0.5" },           { "dynamic_adj", "" } };
    }

    std::unordered_map<std::string, std::string> params;
};

SCENARIO_METHOD(ParseFlatParamsTestFixture,
                "Ubergemm2WorkloadBuilder: parse default flat params produces default config")
{
    GIVEN("the default mnubergemm parameter map")
    {
        params = DefaultFlatParams();

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the config matches defaults with dynamic_adj enabled")
            {
                REQUIRE(result.has_value());
                auto const &cfg = *result;

                CHECK(cfg.workload == "GC");
                CHECK(cfg.freq == 10000.0);
                CHECK(cfg.duty == 0.5);
                CHECK(cfg.mmType == "ST_ST_SSS");
                CHECK(cfg.mmN == 0);
                CHECK(cfg.ceType == "H");
                CHECK(cfg.ceSize == 200000);
                CHECK(cfg.mmMPerSm == 32);
                CHECK(cfg.dynamicAdj == true);
                CHECK(cfg.extraFields.empty());
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: unknown params become extra fields")
{
    GIVEN("a map with unknown parameters")
    {
        params = { { "workload", "G" }, { "custom_field", "42" }, { "another_unknown", "hello" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("unknown params are in extraFields")
            {
                REQUIRE(result.has_value());
                CHECK(result->extraFields.size() == 2);
                CHECK(result->extraFields.at("custom_field") == "42");
                CHECK(result->extraFields.at("another_unknown") == "hello");
            }

            AND_THEN("extra fields appear in launchers after JSON generation")
            {
                auto jsonResult = BuildUbergemm2WorkloadJson(*result);
                REQUIRE(jsonResult.has_value());
                auto root = ParseJson(*jsonResult);

                for (auto const &launcher : root["init"]["workload_launchers"])
                {
                    CAPTURE(launcher["name"].asString());
                    CHECK(launcher["custom_field"].asString() == "42");
                    CHECK(launcher["another_unknown"].asString() == "hello");
                }
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: extra fields are merged into every workload launcher")
{
    GIVEN("a config with extra fields")
    {
        config.workload                   = "GCN";
        config.extraFields["custom_key"]  = "custom_value";
        config.extraFields["another_key"] = "42";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("every launcher contains the extra fields")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);

                for (auto const &launcher : root["init"]["workload_launchers"])
                {
                    CAPTURE(launcher["name"].asString());
                    CHECK(launcher.isMember("custom_key"));
                    CHECK(launcher["custom_key"].asString() == "custom_value");
                    CHECK(launcher.isMember("another_key"));
                    CHECK(launcher["another_key"].asString() == "42");
                }
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: extra fields do not overwrite generated launcher identity fields")
{
    GIVEN("a config with extra fields that collide with generated keys")
    {
        config.workload                = "G";
        config.extraFields["name"]     = "evil";
        config.extraFields["stream"]   = "BOGUS";
        config.extraFields["algotype"] = "WRONG";
        config.extraFields["safe_key"] = "ok";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("generated identity fields are preserved and the safe key is added")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);

                auto gemm = FindLauncher(root, "gemm_high");
                CHECK(gemm["name"].asString() == "gemm_high");
                CHECK(gemm["stream"].asString() == "GEMM");
                CHECK(gemm["algotype"].asString() == "GEMM");
                CHECK(gemm["safe_key"].asString() == "ok");

                auto idle = FindLauncher(root, "gemm_idle");
                CHECK(idle["name"].asString() == "gemm_idle");
                CHECK(idle["stream"].asString() == "GEMM");
                CHECK(idle["algotype"].asString() == "IDLE");
                CHECK(idle["safe_key"].asString() == "ok");
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: extremely large freq clamps inner_loops instead of overflowing")
{
    GIVEN("a config with frequency far above UINT_MAX")
    {
        config.workload = "G";
        config.freq     = 1.0e20;

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the build succeeds and repeat.loops is clamped to UINT_MAX")
            {
                REQUIRE(result.has_value());
                auto root = ParseJson(*result);

                CHECK(root["workload"]["repeat"]["loops"].asUInt() == std::numeric_limits<unsigned int>::max());
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: CLI-only params are consumed silently")
{
    GIVEN("a map with CLI-only parameters")
    {
        params = { { "workload", "G" }, { "time_to_run", "300" }, { "log", "debug" }, { "seed", "12345" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("CLI-only params do not appear in extraFields")
            {
                REQUIRE(result.has_value());
                CHECK(result->extraFields.empty());
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: invalid numeric values produce errors")
{
    GIVEN("invalid freq value")
    {
        params = { { "freq", "not_a_number" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("invalid CE_size value")
    {
        params = { { "CE_size", "xyz" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("CE_size"));
            }
        }
    }

    GIVEN("invalid duty value")
    {
        params = { { "duty", "invalid" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: MM_sm_count is rejected as unsupported")
{
    auto value = GENERATE("144", "0");
    CAPTURE(value);

    GIVEN("an otherwise valid map that includes MM_sm_count")
    {
        params = { { "workload", "GC" }, { "MM_sm_count", value } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error naming MM_sm_count as unsupported")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("MM_sm_count"));
                CHECK_THAT(result.error(), ContainsSubstring("not supported"));
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: negative count and size values are rejected")
{
    auto key = GENERATE("MM_M", "MM_M_per_sm", "MM_N", "CE_size", "NET_sm_count", "NET_size");
    CAPTURE(key);

    GIVEN("a negative value for the parameter")
    {
        params = { { key, "-1" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error mentioning the parameter")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring(key));
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture,
                "Ubergemm2WorkloadBuilder: trailing characters in numeric values are rejected")
{
    GIVEN("freq with trailing junk")
    {
        params = { { "freq", "10000Hz" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("NET_sm_count with trailing text")
    {
        params = { { "NET_sm_count", "32cores" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("NET_sm_count"));
            }
        }
    }

    GIVEN("duty with trailing text")
    {
        params = { { "duty", "0.5x" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }

    GIVEN("CE_size with trailing whitespace")
    {
        params = { { "CE_size", "200000 " } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("CE_size"));
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: non-finite numeric values are rejected")
{
    GIVEN("freq=nan")
    {
        params = { { "freq", "nan" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("freq=inf")
    {
        params = { { "freq", "inf" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("duty=nan")
    {
        params = { { "duty", "nan" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("the result is an error")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }
}

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: non-finite freq or duty in config is rejected by builder")
{
    GIVEN("freq=NaN set directly on config")
    {
        config.freq = std::numeric_limits<double>::quiet_NaN();

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about freq")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("freq=infinity set directly on config")
    {
        config.freq = std::numeric_limits<double>::infinity();

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about freq")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("freq"));
            }
        }
    }

    GIVEN("duty=NaN set directly on config")
    {
        config.duty = std::numeric_limits<double>::quiet_NaN();

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);

            THEN("the result is an error about duty")
            {
                REQUIRE_FALSE(result.has_value());
                CHECK_THAT(result.error(), ContainsSubstring("duty"));
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: dynamic_adj flag parsing")
{
    GIVEN("dynamic_adj with empty value (flag-style)")
    {
        params = { { "dynamic_adj", "" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("dynamicAdj is true")
            {
                REQUIRE(result.has_value());
                CHECK(result->dynamicAdj == true);
            }
        }
    }

    GIVEN("no dynamic_adj key at all")
    {
        params = { { "workload", "G" } };

        WHEN("params are parsed")
        {
            auto result = ParseFlatParamsToConfig(params);

            THEN("dynamicAdj is false")
            {
                REQUIRE(result.has_value());
                CHECK(result->dynamicAdj == false);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Round-trip test: parse defaults -> build JSON -> verify structure
// ---------------------------------------------------------------------------

SCENARIO_METHOD(ParseFlatParamsTestFixture,
                "Ubergemm2WorkloadBuilder: round-trip from DCGM defaults through JSON builder")
{
    GIVEN("the default mnubergemm parameter map")
    {
        params = DefaultFlatParams();

        WHEN("parsed and then built into JSON")
        {
            auto configResult = ParseFlatParamsToConfig(params);
            REQUIRE(configResult.has_value());

            auto jsonResult = BuildUbergemm2WorkloadJson(*configResult);
            REQUIRE(jsonResult.has_value());

            auto root = ParseJson(*jsonResult);

            THEN("the JSON has the correct structure and values")
            {
                // Streams: COPY first, GEMM takes the remaining SMs
                using Layout = std::vector<std::pair<std::string, std::string>>;
                CHECK(StreamLayout(root) == Layout { { "COPY", "2*" }, { "GEMM", "*" } });

                // GEMM launcher
                auto gemm = FindLauncher(root, "gemm_high");
                CHECK(gemm["algotype"].asString() == "GEMM");
                CHECK(gemm["libtype"].asString() == "CUBLASLT");
                CHECK(gemm["datatype"].asString() == "ST_ST_SSS");
                CHECK(gemm["M"].asInt() == 0);
                CHECK(gemm["M_per_sm"].asInt() == 32);
                CHECK(gemm["N"].asInt() == 0);

                // Pulse widths: 0.5/10000 = 5e-5, 0.5/10000 = 5e-5
                CHECK_THAT(gemm["pulse_width"].asDouble(), WithinRel(5e-5, 1e-10));

                auto gemmIdle = FindLauncher(root, "gemm_idle");
                CHECK_THAT(gemmIdle["pulse_width"].asDouble(), WithinRel(5e-5, 1e-10));

                // Copy launcher
                auto copy = FindLauncher(root, "copy_high");
                CHECK(copy["copy_mode"].asString() == "CE");
                CHECK(copy["copy_dst"].asString() == "HOST");
                CHECK(copy["copy_buff"].asInt() == 200000);

                // Phase structure
                CHECK(root["workload"]["phases"].size() == 4);
                CHECK(root["workload"]["repeat"]["loops"].asUInt() == 10000);
                CHECK(root["workload"]["repeat"]["check"].asBool() == true);

                // Recalc enabled
                CHECK(root["recalc"]["pulse_resize"]["enabled"].asBool() == true);
                CHECK(root["recalc"]["pulse_resize"]["modulo"].asInt() == 1);

                // No NCCL init for GC workload
                CHECK_FALSE(root["init"].isMember("nccl"));
            }
        }
    }
}

SCENARIO_METHOD(ParseFlatParamsTestFixture, "Ubergemm2WorkloadBuilder: round-trip for GCN workload with NCCL")
{
    GIVEN("a GCN parameter set")
    {
        params = {
            { "workload", "GCN" },
            { "freq", "100" },
            { "duty", "0.3" },
            { "NET_sm_count", "32" },
            { "NET_link_order", "pair" },
            { "NET_size", "1073741824" },
            { "CE_type", "D" },
            { "CE_size", "500000" },
        };

        WHEN("parsed and built into JSON")
        {
            auto configResult = ParseFlatParamsToConfig(params);
            REQUIRE(configResult.has_value());

            auto jsonResult = BuildUbergemm2WorkloadJson(*configResult);
            REQUIRE(jsonResult.has_value());

            auto root = ParseJson(*jsonResult);

            THEN("all three stream types and NCCL init are present")
            {
                using Layout = std::vector<std::pair<std::string, std::string>>;
                CHECK(StreamLayout(root) == Layout { { "COPY", "2*" }, { "NCCL", "32+" }, { "GEMM", "*" } });

                CHECK(root["init"]["nccl"]["enabled"].asBool() == true);

                // pair -> pairs rename
                auto nccl = FindLauncher(root, "nccl_high");
                CHECK(nccl["nccl_copy_mode"].asString() == "pairs");
                CHECK(nccl["copy_buff"].asInt() == 1073741824);

                // CE_type=D -> SM/DEV
                auto copy = FindLauncher(root, "copy_high");
                CHECK(copy["copy_mode"].asString() == "SM");
                CHECK(copy["copy_dst"].asString() == "DEV");
                CHECK(copy["copy_buff"].asInt() == 500000);

                // Edge sync has network_sync enabled
                CHECK(root["init"]["sync_launchers"][0]["network_sync"].asBool() == true);

                // Pulse widths
                double expectedHigh = 0.3 / 100.0;
                double expectedLow  = 0.7 / 100.0;
                auto gemmHigh       = FindLauncher(root, "gemm_high");
                CHECK_THAT(gemmHigh["pulse_width"].asDouble(), WithinRel(expectedHigh, 1e-10));

                auto gemmIdle = FindLauncher(root, "gemm_idle");
                CHECK_THAT(gemmIdle["pulse_width"].asDouble(), WithinRel(expectedLow, 1e-10));

                // Loops = max(floor(100), 10) = 100
                CHECK(root["workload"]["repeat"]["loops"].asUInt() == 100);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase program content tests
// ---------------------------------------------------------------------------

SCENARIO_METHOD(Ubergemm2WorkloadBuilderTestFixture,
                "Ubergemm2WorkloadBuilder: phase work items reference correct launchers and streams")
{
    GIVEN("a GCN workload")
    {
        config.workload = "GCN";

        WHEN("the JSON is built")
        {
            auto result = BuildUbergemm2WorkloadJson(config);
            REQUIRE(result.has_value());
            auto root = ParseJson(*result);

            THEN("the high work phase references all three high launchers")
            {
                auto const &highWork = root["workload"]["phases"][1];
                CHECK(highWork["type"].asString() == "work");

                std::set<std::string> highStreams;
                std::set<std::string> highWorkloads;
                for (auto const &item : highWork["desc"])
                {
                    highStreams.insert(item["stream"].asString());
                    for (auto const &wl : item["workload"])
                    {
                        highWorkloads.insert(wl.asString());
                    }
                }

                CHECK(highStreams == std::set<std::string> { "GEMM", "COPY", "NCCL" });
                CHECK(highWorkloads == std::set<std::string> { "gemm_high", "copy_high", "nccl_high" });
            }

            AND_THEN("the idle work phase references all three idle launchers")
            {
                auto const &idleWork = root["workload"]["phases"][3];
                CHECK(idleWork["type"].asString() == "work");

                std::set<std::string> idleStreams;
                std::set<std::string> idleWorkloads;
                for (auto const &item : idleWork["desc"])
                {
                    idleStreams.insert(item["stream"].asString());
                    for (auto const &wl : item["workload"])
                    {
                        idleWorkloads.insert(wl.asString());
                    }
                }

                CHECK(idleStreams == std::set<std::string> { "GEMM", "COPY", "NCCL" });
                CHECK(idleWorkloads == std::set<std::string> { "gemm_idle", "copy_idle", "nccl_idle" });
            }

            AND_THEN("both sync phases reference the 'edge' sync launcher")
            {
                CHECK(root["workload"]["phases"][0]["desc"]["name"].asString() == "edge");
                CHECK(root["workload"]["phases"][2]["desc"]["name"].asString() == "edge");
            }
        }
    }
}

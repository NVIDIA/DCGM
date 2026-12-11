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

#include <algorithm>
#include <catch2/catch_all.hpp>
#include <cstddef>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <vector>

#include <DcgmStringHelpers.h>

TEST_CASE("String Split_Join")
{
    using namespace DcgmNs;

    GIVEN("strings split by a single character separator")
    {
        SECTION("Multiple values")
        {
            CHECK(Join(Split("a,b,c,d", ','), "::") == "a::b::c::d");
        }

        SECTION("Single value")
        {
            CHECK(Join(Split("a", ','), "::") == "a");
        }

        SECTION("Empty value")
        {
            CHECK(Join(Split("", '\0'), ",").empty());
            CHECK(Join(Split("", '\0'), "").empty());
        }
    }

    GIVEN("string and string_view containers")
    {
        std::vector<std::string> v1      = { "a", "b", "c", "d" };
        std::vector<std::string_view> v2 = { "a", "b", "c", "d" };

        WHEN("the values are joined")
        {
            CHECK(Join(begin(v1), end(v1), ",") == "a,b,c,d");
            CHECK(Join(begin(v2), end(v2), "::") == "a::b::c::d");
        }
    }
}

TEST_CASE("dcgmTokenizeString")
{
    GIVEN("a target vector that may already contain values")
    {
        std::vector<std::string> tokens { "existing" };

        SECTION("Empty input leaves existing tokens untouched")
        {
            dcgmTokenizeString("", ",", tokens);
            CHECK(tokens == std::vector<std::string> { "existing" });
        }

        SECTION("Adjacent delimiters preserve empty tokens")
        {
            dcgmTokenizeString("a,,b,", ",", tokens);
            CHECK(tokens == std::vector<std::string> { "existing", "a", "", "b", "" });
        }
    }

    GIVEN("the vector-returning overload")
    {
        WHEN("the delimiter has multiple characters")
        {
            auto tokens = dcgmTokenizeString("gpu::cpu::switch", "::");

            CHECK(tokens == std::vector<std::string> { "gpu", "cpu", "switch" });
        }
    }
}

TEST_CASE("dcgmStrToLower")
{
    GIVEN("mixed-case ASCII text")
    {
        WHEN("it is normalized")
        {
            CHECK(dcgmStrToLower("GPU-ABC_xyz09") == "gpu-abc_xyz09");
        }
    }
}

TEST_CASE("EqualsAsciiCaseInsensitive")
{
    CHECK(DcgmNs::EqualsAsciiCaseInsensitive("false", "false"));
    CHECK(DcgmNs::EqualsAsciiCaseInsensitive("FALSE", "false"));
    CHECK(DcgmNs::EqualsAsciiCaseInsensitive("Off", "oFf"));
    CHECK(DcgmNs::EqualsAsciiCaseInsensitive("GPU-ABC_xyz09", "gpu-abc_xyz09"));
    CHECK(DcgmNs::EqualsAsciiCaseInsensitive("", ""));

    CHECK_FALSE(DcgmNs::EqualsAsciiCaseInsensitive("false", "false "));
    CHECK_FALSE(DcgmNs::EqualsAsciiCaseInsensitive("true", "trua"));
}

SCENARIO("StringHelpers: diagnostic filenames reject paths and unsafe basenames")
{
    auto const [filename, valid] = GENERATE(Catch::Generators::table<std::string, bool>({
        { "a", true },
        { "ab", true },
        { "stats", true },
        { "run-2_gpu.json", true },
        { "_stats", true },
        { std::string(DCGM_PATH_LEN - 2, 'a'), true },
        { std::string(DCGM_PATH_LEN - 1, 'a'), true },
        { std::string(DCGM_PATH_LEN, 'a'), false },
        { std::string(DCGM_PATH_LEN + 1, 'a'), false },
        { "", false },
        { "/tmp/stats", false },
        { "dir/stats", false },
        { "../stats", false },
        { "stats..json", false },
        { ".stats", false },
        { "-stats", false },
        { "stats name", false },
        { std::string("stats\0suffix", 12), false },
    }));
    CAPTURE(filename);
    CHECK(DcgmNs::IsValidDiagFilename(filename) == valid);
}

TEST_CASE("strictStrToInt")
{
    using namespace DcgmNs;

    GIVEN("an input that fully represents an integer")
    {
        CHECK(strictStrToInt("-42") == -42);
    }

    GIVEN("an input with extra trailing characters")
    {
        CHECK_THROWS_AS(strictStrToInt("42gpu"), std::invalid_argument);
    }

    GIVEN("an input outside the int range")
    {
        CHECK_THROWS_AS(strictStrToInt("999999999999999999999"), std::out_of_range);
    }
}

TEST_CASE("ParseRangeString")
{
    using namespace DcgmNs;
    std::vector<unsigned int> indices;
    dcgmReturn_t ret = ParseRangeString("1-a", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("-4", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("bob", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("0,2-4", indices);
    REQUIRE(ret == DCGM_ST_OK);
    REQUIRE(indices.size() == 4);
    CHECK(indices[0] == 0);
    for (unsigned int i = 1; i < 4; i++)
    {
        CHECK(indices[i] == i + 1);
    }
    indices.clear();

    ret = ParseRangeString("0-4,6,8,12-20,24", indices);
    REQUIRE(ret == DCGM_ST_OK);
    REQUIRE(indices.size() == 17);
    for (unsigned int i = 0; i < 5; i++)
    {
        CHECK(indices[i] == i);
    }
    CHECK(indices[5] == 6);
    CHECK(indices[6] == 8);
    for (unsigned int i = 0; i < 9; i++)
    {
        CHECK(indices[7 + i] == i + 12);
    }
    CHECK(indices[16] == 24);
    indices.clear();

    ret = ParseRangeString("1--2", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("1-2-3", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("1,", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString(",5", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("4,,7", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("1#-9", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);

    ret = ParseRangeString("1-5$", indices);
    REQUIRE(ret == DCGM_ST_BADPARAM);
}

TEST_CASE("ParseRangeString respects maxCount before expansion")
{
    using namespace DcgmNs;

    SECTION("Exactly at default limit expands")
    {
        STATIC_REQUIRE(DCGM_GROUP_MAX_ENTITIES_V2 > 0);
        std::vector<unsigned int> indices;
        auto const atLimit = fmt::format("0-{}", DCGM_GROUP_MAX_ENTITIES_V2 - 1);
        REQUIRE(ParseRangeString(atLimit, indices) == DCGM_ST_OK);
        REQUIRE(indices.size() == DCGM_GROUP_MAX_ENTITIES_V2);
        CHECK(indices.front() == 0);
        CHECK(indices.back() == DCGM_GROUP_MAX_ENTITIES_V2 - 1);
    }

    SECTION("One over default limit rejects without materializing")
    {
        std::vector<unsigned int> indices;
        auto const oneOver = fmt::format("0-{}", DCGM_GROUP_MAX_ENTITIES_V2);
        REQUIRE(ParseRangeString(oneOver, indices) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.empty());
    }

    SECTION("UINT_MAX span rejects without materializing")
    {
        std::vector<unsigned int> indices;
        REQUIRE(ParseRangeString("0-4294967295", indices) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.empty());
    }

    SECTION("Endpoints above UINT_MAX reject without truncating")
    {
        std::vector<unsigned int> indices;
        REQUIRE(ParseRangeString("0-4294967296", indices) == DCGM_ST_BADPARAM);
        CHECK(indices.empty());

        REQUIRE(ParseRangeString("4294967296", indices) == DCGM_ST_BADPARAM);
        CHECK(indices.empty());
    }

    SECTION("UINT_MAX singleton is accepted when budget allows")
    {
        std::vector<unsigned int> indices;
        REQUIRE(ParseRangeString("4294967295", indices) == DCGM_ST_OK);
        REQUIRE(indices.size() == 1);
        CHECK(indices[0] == std::numeric_limits<unsigned int>::max());
    }

    SECTION("Aggregate comma segments share one budget")
    {
        std::vector<unsigned int> indices;
        // 0-512 => 513 values; 513-1024 => 512 values; total 1025 > 1024
        REQUIRE(ParseRangeString("0-512,513-1024", indices) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.size() == 513);
    }

    SECTION("Pre-populated vector counts toward the budget")
    {
        std::vector<unsigned int> indices(1000, 0u);
        REQUIRE(ParseRangeString("0-30", indices) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.size() == 1000);
    }

    SECTION("Caller-supplied maxCount is honored")
    {
        std::vector<unsigned int> indices;
        REQUIRE(ParseRangeString("0-2", indices, 3) == DCGM_ST_OK);
        REQUIRE(indices.size() == 3);

        indices.clear();
        REQUIRE(ParseRangeString("0-2", indices, 2) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.empty());
    }

    SECTION("maxCount zero rejects any expansion")
    {
        std::vector<unsigned int> indices;
        REQUIRE(ParseRangeString("0", indices, 0) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.empty());

        REQUIRE(ParseRangeString("0-0", indices, 0) == DCGM_ST_MAX_LIMIT);
        CHECK(indices.empty());
    }
}

TEST_CASE("TokenizeStringQuoted")
{
    REQUIRE(DcgmNs::TokenizeStringQuoted("", ' ').empty());
    REQUIRE(DcgmNs::TokenizeStringQuoted(" ", ' ').empty());
    REQUIRE(DcgmNs::TokenizeStringQuoted("  ", ' ').empty());
    REQUIRE(DcgmNs::TokenizeStringQuoted("t1", ' ') == std::vector<std::string> { "t1" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("t1 ", ' ') == std::vector<std::string> { "t1" });
    REQUIRE(DcgmNs::TokenizeStringQuoted(" t1", ' ') == std::vector<std::string> { "t1" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("t1 t", ' ') == std::vector<std::string> { "t1", "t" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("t1 t2", ' ') == std::vector<std::string> { "t1", "t2" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("t1  t2", ' ') == std::vector<std::string> { "t1", "t2" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("'t1' t2", ' ') == std::vector<std::string> { "'t1'", "t2" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("'t1' t2", ' ', "'") == std::vector<std::string> { "t1", "t2" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("'t1' \"t2\"", ' ', "'") == std::vector<std::string> { "t1", "\"t2\"" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("'t1' \"t2\"", ' ', "'\"") == std::vector<std::string> { "t1", "t2" });
    REQUIRE(DcgmNs::TokenizeStringQuoted("'t1=\"t3\"' t2", ' ', "'\"")
            == std::vector<std::string> { "t1=\"t3\"", "t2" });
}
template <size_t N>
struct Literal
{
    constexpr Literal(const char (&str)[N]) noexcept
    {
        std::copy_n(str, N, array);
    }
    char array[N];
};

template <std::size_t BufferSize, Literal Input, Literal Expected>
struct SafeCopyToTest
{
    static constexpr auto input             = Input;
    static constexpr auto expected          = Expected;
    static constexpr std::size_t bufferSize = BufferSize;
};

using SafeCopyToTests = std::tuple<SafeCopyToTest<6, "1234", "1234\0">,
                                   SafeCopyToTest<5, "1234", "1234">,
                                   SafeCopyToTest<4, "1234", "123">,
                                   SafeCopyToTest<3, "1234", "12">>;

TEMPLATE_LIST_TEST_CASE("SafeCopyTo", "", SafeCopyToTests)
{
    char buffer[TestType::bufferSize] = {};
    static_assert(sizeof(buffer) == sizeof(TestType::expected.array));
    SECTION("SafeCopyTo with two arrays")
    {
        SafeCopyTo(buffer, TestType::input.array);
    }
    SECTION("SafeCopyTo with an array and a char*")
    {
        SafeCopyTo(buffer, static_cast<const char *>(TestType::input.array));
    }
    CHECK(std::memcmp(buffer, TestType::expected.array, TestType::bufferSize) == 0);
}

TEST_CASE("Trim")
{
    using namespace DcgmNs;

    SECTION("Normal cases")
    {
        REQUIRE(Trim("") == "");
        REQUIRE(Trim("a") == "a");
        REQUIRE(Trim(" ") == "");
        REQUIRE(Trim("\t\n\r\f\v  \t\n\r\f\v") == "");
        REQUIRE(Trim("capoo") == "capoo");
        REQUIRE(Trim("\t\n\r\f\v capoo") == "capoo");
        REQUIRE(Trim("capoo \t\n\r\f\v") == "capoo");
        REQUIRE(Trim("\t\n\r\f\v capoo\t\n\r\f\v ") == "capoo");
        REQUIRE(Trim("capoo\t\n\r\f\v and\t\n\r\f\v dogdog") == "capoo\t\n\r\f\v and\t\n\r\f\v dogdog");
    }

    SECTION("Unicode whitespace handling")
    {
        REQUIRE(Trim(" \t\n\r\f\v\u00A0hello\u00A0\t\n\r\f\v ") == "\u00A0hello\u00A0");
    }

    SECTION("Performance with large strings")
    {
        std::string largeString(10000, ' ');
        largeString.insert(5000, "content");
        REQUIRE(Trim(largeString) == "content");
    }
}

TEST_CASE("StrToUint32")
{
    using namespace DcgmNs;
    auto result = StrToUint32("1234");
    REQUIRE(!result.is_error());
    REQUIRE(*result == 1234);

    result = StrToUint32("1234a");
    REQUIRE(!result.is_error());
    REQUIRE(*result == 1234);

    result = StrToUint32("a1234");
    REQUIRE(result.is_error());

    result = StrToUint32("");
    REQUIRE(result.is_error());

    // Test overflow
    result = StrToUint32("5000000000");
    REQUIRE(result.is_error());

    result = StrToUint32("1234.56");
    REQUIRE(!result.is_error());
    REQUIRE(*result == 1234);

    std::string longString(1000000, '1');
    result = StrToUint32(longString);
    REQUIRE(result.is_error());

    result = StrToUint32("-1234");
    REQUIRE(result.is_error());

    result = StrToUint32("capoo");
    REQUIRE(result.is_error());

    char charWithEmbeddedNull[6] = { '1', '2', '3', '4', '\0', '5' };
    result                       = StrToUint32(charWithEmbeddedNull);
    REQUIRE(!result.is_error());
    REQUIRE(*result == 1234);
}

TEST_CASE("DcgmEntityStatusToString")
{
    using namespace DcgmNs;

    SECTION("All known status values return correct strings")
    {
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusUnknown) == "UNKNOWN");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusOk) == "OK");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusUnsupported) == "UNSUPPORTED");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusInaccessible) == "INACCESSIBLE");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusLost) == "LOST");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusFake) == "FAKE");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusDisabled) == "DISABLED");
        REQUIRE(DcgmEntityStatusToString(DcgmEntityStatusDetached) == "DETACHED");
    }

    SECTION("Unknown/invalid status values return UNKNOWN")
    {
        // Cast an invalid enum value to test default case
        auto invalidStatus = static_cast<DcgmEntityStatus_t>(999);
        REQUIRE(DcgmEntityStatusToString(invalidStatus) == "UNKNOWN");
    }
}

// Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <PciBusId.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include <fmt/format.h>

#include <stdexcept>
#include <unordered_map>

TEST_CASE("PciBusId: Parse")
{
    using namespace DcgmNs;

    auto result = PciBusId::Parse("0000:01:1f.7");

    REQUIRE(result.domain == 0);
    REQUIRE(result.bus == 1);
    REQUIRE(result.device == 0x1f);
    REQUIRE(result.function == 0x7);

    result = PciBusId::Parse("0000ffff:01:0f.1");

    REQUIRE(result.domain == 0xffff);
    REQUIRE(result.bus == 1);
    REQUIRE(result.device == 0xf);
    REQUIRE(result.function == 1);
}

TEST_CASE("PciBusId: rejects malformed values")
{
    using namespace DcgmNs;

    for (auto const input :
         { "0000:01:00.0trailing", "10000:01:00.0", "0000:100:00.0", "0000:01:20.0", "0000:01:00.8" })
    {
        CHECK_THROWS_AS(PciBusId::Parse(input), std::runtime_error);
    }
}

TEST_CASE("PciBusId: reports malformed component and input")
{
    using namespace DcgmNs;

    CHECK_THROWS_WITH(PciBusId::Parse("10000:01:00.0"),
                      "Failed to parse PCI bus ID component [domain] in [10000:01:00.0].");
    CHECK_THROWS_WITH(PciBusId::Parse("0000:01:00.8"),
                      "Failed to parse PCI bus ID component [function] in [0000:01:00.8].");
    CHECK_THROWS_WITH(PciBusId::Parse("0000:01:00"), "Failed to parse PCI bus ID component [PCI BDF] in [0000:01:00].");
}

TEST_CASE("PciBusId: Compare")
{
    using namespace DcgmNs;

    auto result1 = PciBusId::Parse("1234:01:1f.7");
    auto result2 = PciBusId::Parse("00001234:01:1f.7");

    REQUIRE(result1 == result2);
}

TEST_CASE("PciBusId: Print")
{
    using namespace DcgmNs;
    using fmt::v12::enums::format_as;

    SECTION("Normal form")
    {
        auto const *expected = "0000:01:1f.7";
        auto busId           = PciBusId::Parse(expected);
        auto result          = fmt::format("{}", busId);
        REQUIRE(result == expected);
    }

    SECTION("Long form")
    {
        auto const *expected = "00001234:01:1f.7";
        auto busId           = PciBusId::Parse(expected);
        auto result          = fmt::format("{:L}", busId);
        REQUIRE(result == expected);
    }

    SECTION("Short form")
    {
        auto const *expected = "0:1:1f.7";
        auto busId           = PciBusId::Parse(expected);
        auto result          = fmt::format("{:S}", busId);
        REQUIRE(result == expected);
    }
}

TEST_CASE("PciBusId: Container")
{
    using namespace DcgmNs;
    std::unordered_map<PciBusId, int> map;
    map[PciBusId::Parse("1234:01:1f.7")]     = 1;
    map[PciBusId::Parse("00001234:01:1f.7")] = 2;

    REQUIRE(map.size() == 1);

    auto result = map.find(PciBusId::Parse("1234:01:1f.7"));
    REQUIRE(result != map.end());
}

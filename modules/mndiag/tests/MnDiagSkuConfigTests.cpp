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

#include <MnDiagSkuConfig.h>

#include <MnDiagFallbackSkuConfig.h>

#include <catch2/catch_test_macros.hpp>

#include <string_view>

using namespace DcgmNs::MnDiag;

TEST_CASE("MnDiagSkuConfig: parses valid YAML with mndiag-allowed SKUs")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    mndiag:
      is_allowed: true
  - name: GPU B
    id: 'bbbb'
    mndiag:
      is_allowed: false
  - name: GPU C
    id: 'cccc'
    mndiag:
      is_allowed: true
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 2);
    CHECK(result->contains("aaaa"));
    CHECK_FALSE(result->contains("bbbb"));
    CHECK(result->contains("cccc"));
}

TEST_CASE("MnDiagSkuConfig: skips entries without mndiag section")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    mndiag:
      is_allowed: true
  - name: GPU B
    id: 'bbbb'
    targeted_power:
      is_allowed: true
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 1);
    CHECK(result->contains("aaaa"));
}

TEST_CASE("MnDiagSkuConfig: lowercases SKU IDs")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: '31C2'
    mndiag:
      is_allowed: true
  - name: GPU B
    id: 'ABCD'
    mndiag:
      is_allowed: true
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 2);
    CHECK(result->contains("31c2"));
    CHECK(result->contains("abcd"));
}

TEST_CASE("MnDiagSkuConfig: returns nullopt for missing skus sequence")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    CHECK_FALSE(result.has_value());
}

TEST_CASE("MnDiagSkuConfig: returns empty map for empty skus sequence")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus: []
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->empty());
}

TEST_CASE("MnDiagSkuConfig: returns nullopt for malformed YAML")
{
    constexpr std::string_view yaml = R"(
this is not: [valid yaml: {{{{
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    CHECK_FALSE(result.has_value());
}

TEST_CASE("MnDiagSkuConfig: returns nullopt for empty input")
{
    auto result = ParseMnDiagAllowedSkus("");
    CHECK_FALSE(result.has_value());
}

TEST_CASE("MnDiagSkuConfig: skips entries without id field")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    mndiag:
      is_allowed: true
  - name: GPU B
    id: 'bbbb'
    mndiag:
      is_allowed: true
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 1);
    CHECK(result->contains("bbbb"));
}

TEST_CASE("MnDiagSkuConfig: returns empty map when no SKUs have mndiag allowed")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    targeted_power:
      is_allowed: true
  - name: GPU B
    id: 'bbbb'
    mndiag:
      is_allowed: false
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->empty());
}

TEST_CASE("MnDiagSkuConfig: handles subsystem-qualified IDs")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: '31C220E5'
    mndiag:
      is_allowed: true
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 1);
    CHECK(result->contains("31c220e5"));
}

TEST_CASE("MnDiagSkuConfig: baked-in fallback contains expected SKUs")
{
    auto result = ParseMnDiagAllowedSkus(c_mndiagFallbackSkuYaml);
    REQUIRE(result.has_value());
    REQUIRE(result->size() >= 3);
    CHECK(result->contains("2941"));
    CHECK(result->contains("3041"));
    CHECK(result->contains("31c2"));
}

TEST_CASE("MnDiagSkuConfig: baked-in fallback selects ubergemm2 only for VR SKUs")
{
    auto result = ParseMnDiagAllowedSkus(c_mndiagFallbackSkuYaml);
    REQUIRE(result.has_value());
    REQUIRE(result->contains("2941"));
    REQUIRE(result->contains("3041"));
    REQUIRE(result->contains("307f"));
    REQUIRE(result->contains("31c2"));
    CHECK(result->at("2941").ubergemmBin == MnDiagUbergemmBin::Mnubergemm);
    CHECK(result->at("3041").ubergemmBin == MnDiagUbergemmBin::Ubergemm2);
    CHECK(result->at("307f").ubergemmBin == MnDiagUbergemmBin::Ubergemm2);
    CHECK(result->at("31c2").ubergemmBin == MnDiagUbergemmBin::Mnubergemm);
}

TEST_CASE("MnDiagSkuConfig: defaults ubergemm_bin to mnubergemm when absent")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    mndiag:
      is_allowed: true
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    REQUIRE(result->contains("aaaa"));
    CHECK(result->at("aaaa").ubergemmBin == MnDiagUbergemmBin::Mnubergemm);
}

TEST_CASE("MnDiagSkuConfig: parses explicit ubergemm_bin values")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    mndiag:
      is_allowed: true
      ubergemm_bin: mnubergemm
  - name: GPU B
    id: 'bbbb'
    mndiag:
      is_allowed: true
      ubergemm_bin: ubergemm2
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 2);
    REQUIRE(result->contains("aaaa"));
    REQUIRE(result->contains("bbbb"));
    CHECK(result->at("aaaa").ubergemmBin == MnDiagUbergemmBin::Mnubergemm);
    CHECK(result->at("bbbb").ubergemmBin == MnDiagUbergemmBin::Ubergemm2);
}

TEST_CASE("MnDiagSkuConfig: skips SKUs with an invalid ubergemm_bin")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    mndiag:
      is_allowed: true
      ubergemm_bin: ubergemm3
  - name: GPU B
    id: 'bbbb'
    mndiag:
      is_allowed: true
      ubergemm_bin: [ubergemm2]
  - name: GPU C
    id: 'cccc'
    mndiag:
      is_allowed: true
      ubergemm_bin: ubergemm2
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 1);
    CHECK_FALSE(result->contains("aaaa"));
    CHECK_FALSE(result->contains("bbbb"));
    REQUIRE(result->contains("cccc"));
    CHECK(result->at("cccc").ubergemmBin == MnDiagUbergemmBin::Ubergemm2);
}

TEST_CASE("MnDiagSkuConfig: omits disallowed SKUs regardless of ubergemm_bin")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: 'aaaa'
    mndiag:
      is_allowed: false
      ubergemm_bin: ubergemm2
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->empty());
}

TEST_CASE("MnDiagSkuConfig: applies ubergemm_bin to subsystem-qualified IDs")
{
    constexpr std::string_view yaml = R"(
version: "4.7.0"
spec: dcgm-diag-v1
skus:
  - name: GPU A
    id: '3041221A'
    mndiag:
      is_allowed: true
      ubergemm_bin: ubergemm2
)";

    auto result = ParseMnDiagAllowedSkus(yaml);
    REQUIRE(result.has_value());
    CHECK(result->size() == 1);
    REQUIRE(result->contains("3041221a"));
    CHECK(result->at("3041221a").ubergemmBin == MnDiagUbergemmBin::Ubergemm2);
}

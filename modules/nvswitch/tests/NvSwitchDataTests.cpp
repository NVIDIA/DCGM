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

#include <NvSwitchData.h>
#include <ScopedDcgmFields.hpp>
#include <dcgm_fields.h>

#include <catch2/catch_all.hpp>

#include <string_view>

using namespace DcgmNs::NvSwitch::Data;

TEST_CASE("NvSwitchData integer wrappers format values")
{
    SECTION("Int64Data defaults to blank and formats signed values")
    {
        Int64Data blank;
        CHECK(blank.value == DCGM_INT64_BLANK);
        CHECK(blank.Str() == std::to_string(DCGM_INT64_BLANK));

        Int64Data data(-42);
        CHECK(data.value == -42);
        CHECK(data.Str() == "-42");
    }

    SECTION("Uint64Data masks the sign bit before storing")
    {
        Uint64Data blank;
        CHECK(blank.value == DCGM_INT64_BLANK);
        CHECK(blank.Str() == std::to_string(DCGM_INT64_BLANK));

        Uint64Data data(0xffffffffffffffffULL);
        CHECK(data.value == 0x7fffffffffffffffLL);
        CHECK(data.Str() == "9223372036854775807");
    }
}

TEST_CASE("NvSwitchData string wrappers format values")
{
    SECTION("GuidHexData defaults to an empty string")
    {
        GuidHexData blank;
        CHECK(blank.Str().empty());
    }

    SECTION("GuidHexData formats lower-case zero-padded hexadecimal")
    {
        GuidHexData guid(0x12abULL);
        CHECK(guid.Str() == "0x00000000000012ab");
    }
}

TEST_CASE("NvSwitchData error wrapper formats value and timestamp")
{
    SECTION("default error data is blank at time zero")
    {
        ErrorData blank;
        CHECK(blank.value == DCGM_INT64_BLANK);
        CHECK(blank.time == 0);
        CHECK(blank.Str() == std::to_string(DCGM_INT64_BLANK) + "@0");
    }

    SECTION("NSCQ error data is copied into the wrapper")
    {
        nscq_error_t error {};
        error.error_value = 1234;
        error.time        = 5678;

        ErrorData data(error);
        CHECK(data.value == 1234);
        CHECK(data.time == 5678);
        CHECK(data.Str() == "1234@5678");
    }
}

TEST_CASE("NvSwitchData UuidData formats NSCQ uuid bytes as hex")
{
    struct UuidCase
    {
        nscq_uuid_t uuid;
        std::string_view expected;
    };

    constexpr nscq_uuid_t c_zeroUuid {};
    constexpr nscq_uuid_t c_onesUuid {
        .bytes = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff }
    };
    constexpr nscq_uuid_t c_mixedUuid {
        .bytes = { 0x6b, 0x0e, 0x41, 0xb4, 0x00, 0x01, 0xa2, 0xff, 0x10, 0x20, 0x30, 0x40, 0x5c, 0x6d, 0x7e, 0x80 }
    };
    constexpr std::string_view c_mixedUuidText = "0x6b0e41b40001a2ff102030405c6d7e80";

    SECTION("default UuidData is empty")
    {
        CHECK(UuidData().Str().empty());
    }

    SECTION("null uuid pointer leaves UuidData empty")
    {
        CHECK(UuidData(nullptr).Str().empty());
    }

    SECTION("uuid bytes become 0x followed by 32 lower-case hex digits")
    {
        auto const testCase = GENERATE_COPY(UuidCase { c_zeroUuid, "0x00000000000000000000000000000000" },
                                            UuidCase { c_onesUuid, "0xffffffffffffffffffffffffffffffff" },
                                            UuidCase { c_mixedUuid, c_mixedUuidText });
        CAPTURE(testCase.expected);

        CHECK(UuidData(&testCase.uuid).Str() == testCase.expected);
    }

    SECTION("BufferAdd publishes the hex string")
    {
        ScopedDcgmFields dcgmFields;
        constexpr dcgm_field_eid_t c_switchId = 3;
        constexpr timelib64_t c_now           = 1234567;
        DcgmFvBuffer buf;

        UuidData(&c_mixedUuid).BufferAdd(DCGM_FE_SWITCH, c_switchId, DCGM_FI_DEV_NVSWITCH_UUID, c_now, buf);

        dcgmBufferedFvCursor_t cursor = 0;
        dcgmBufferedFv_t *fv          = buf.GetNextFv(&cursor);
        REQUIRE(fv != nullptr);
        CHECK(fv->entityGroupId == DCGM_FE_SWITCH);
        CHECK(fv->entityId == c_switchId);
        CHECK(fv->fieldId == DCGM_FI_DEV_NVSWITCH_UUID);
        CHECK(fv->timestamp == c_now);
        CHECK(fv->status == DCGM_ST_OK);
        CHECK(std::string_view(fv->value.str) == c_mixedUuidText);
        CHECK(buf.GetNextFv(&cursor) == nullptr);
    }
}

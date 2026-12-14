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

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <DcgmDiagRuntimeInfo.hpp>
#include <DcgmStringHelpers.h>
#include <DiagResponseUtils.h>
#include <PluginStrings.h>
#include <UniquePtrUtil.h>
#include <dcgm_errors.h>

#include <DcgmDiagResponseWrapper.h>

#include <cstring>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace
{
/**
 * Test adapter that exposes protected response-wrapper helpers used by these tests.
 */
class TestDcgmDiagResponseWrapper : public DcgmDiagResponseWrapper
{
public:
    using DcgmDiagResponseWrapper::AddGpuStatusToAllTests;
    using DcgmDiagResponseWrapper::m_version;
    using DcgmDiagResponseWrapper::SetVersion10;
    using DcgmDiagResponseWrapper::SetVersion11;
    using DcgmDiagResponseWrapper::SetVersion12;
};

template <typename ResponseType>
void PopulateSetResultSource(ResponseType &response)
{
    if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v12>
                  || std::is_same_v<ResponseType, dcgmDiagResponse_v11>)
    {
        response.numTests = 1;
        SafeCopyTo(response.tests[0].name, "memory");
    }
    else
    {
        SafeCopyTo(response.systemError.msg, "legacy system error");
        response.systemError.code = DCGM_FR_INTERNAL;
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper keeps only the privileged EUD runtime",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11)
{
    using ResponseType = TestType;

    auto initializeWrapper = [](TestDcgmDiagResponseWrapper &wrapper, ResponseType *response) {
        if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v12>)
        {
            wrapper.SetVersion12(response);
        }
        else
        {
            wrapper.SetVersion11(response);
        }
    };

    SECTION("Replaces runtime and preserves unrelated info")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<ResponseType>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result         = DCGM_DIAG_RESULT_PASS;
        srcResponse->tests[0].numInfo        = 2;
        srcResponse->tests[0].infoIndices[0] = 0;
        srcResponse->tests[0].infoIndices[1] = 1;
        srcResponse->numTests                = 1;
        srcResponse->numInfo                 = 2;
        srcResponse->info[0].entity          = { DCGM_FE_NONE, 0 };
        srcResponse->info[0].testId          = 0;
        SafeCopyTo(srcResponse->info[0].msg, "privileged detail");
        srcResponse->info[1].entity = { DCGM_FE_NONE, 0 };
        srcResponse->info[1].testId = 0;
        SafeCopyTo(srcResponse->info[1].msg, "Test runtime: 2.000 seconds");
        initializeWrapper(src, srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<ResponseType>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->tests[1].numInfo         = 2;
        destResponse->tests[1].infoIndices[0]  = 0;
        destResponse->tests[1].infoIndices[1]  = 1;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->errors[0].testId         = 1;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        destResponse->numInfo                  = 2;
        destResponse->info[0].entity           = { DCGM_FE_NONE, 0 };
        destResponse->info[0].testId           = 1;
        SafeCopyTo(destResponse->info[0].msg, "unprivileged detail");
        destResponse->info[1].entity = { DCGM_FE_NONE, 0 };
        destResponse->info[1].testId = 1;
        SafeCopyTo(destResponse->info[1].msg, "Test runtime: 1.000 seconds");
        initializeWrapper(dest, destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(destResponse->numInfo == 3);
        CHECK(std::string_view(destResponse->info[0].msg) == "unprivileged detail");
        CHECK(std::string_view(destResponse->info[1].msg) == "Test runtime: 2.000 seconds");
        CHECK(std::string_view(destResponse->info[2].msg) == "privileged detail");
        CHECK(DcgmNs::IsDiagTestRuntimeInfo(destResponse->info[1]));
    }

    SECTION("Replaces runtime when destination info storage is full")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<ResponseType>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result         = DCGM_DIAG_RESULT_PASS;
        srcResponse->tests[0].numInfo        = 1;
        srcResponse->tests[0].infoIndices[0] = 0;
        srcResponse->numTests                = 1;
        srcResponse->numInfo                 = 1;
        srcResponse->info[0].entity          = { DCGM_FE_NONE, 0 };
        SafeCopyTo(srcResponse->info[0].msg, "Test runtime: 2.000 seconds");
        initializeWrapper(src, srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<ResponseType>();
        SafeCopyTo(destResponse->tests[0].name, EUD_PLUGIN_NAME);
        destResponse->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[0].numErrors       = 1;
        destResponse->tests[0].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 1;
        destResponse->numInfo                  = std::size(destResponse->info);
        destResponse->tests[0].numInfo         = std::size(destResponse->tests[0].infoIndices);
        for (unsigned int i = 0; i < destResponse->tests[0].numInfo; ++i)
        {
            destResponse->tests[0].infoIndices[i] = i;
            destResponse->info[i].entity          = { DCGM_FE_NONE, 0 };
            destResponse->info[i].testId          = 0;
            SafeCopyTo(destResponse->info[i].msg, "unrelated info");
        }
        SafeCopyTo(destResponse->info[0].msg, "Test runtime: 1.000 seconds");
        initializeWrapper(dest, destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        CHECK(destResponse->numInfo == std::size(destResponse->info));
        CHECK(std::string_view(destResponse->info[0].msg) == "Test runtime: 2.000 seconds");
    }

    SECTION("Does not replace runtime owned by another test through a malformed index")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<ResponseType>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result         = DCGM_DIAG_RESULT_PASS;
        srcResponse->tests[0].numInfo        = 1;
        srcResponse->tests[0].infoIndices[0] = 0;
        srcResponse->numTests                = 1;
        srcResponse->numInfo                 = 1;
        srcResponse->info[0].entity          = { DCGM_FE_NONE, 0 };
        SafeCopyTo(srcResponse->info[0].msg, "Test runtime: 2.000 seconds");
        initializeWrapper(src, srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<ResponseType>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->tests[1].numInfo         = 1;
        destResponse->tests[1].infoIndices[0]  = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->errors[0].testId         = 1;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        destResponse->numInfo                  = 1;
        destResponse->info[0].entity           = { DCGM_FE_NONE, 0 };
        destResponse->info[0].testId           = 0;
        SafeCopyTo(destResponse->info[0].msg, "Test runtime: 1.000 seconds");
        initializeWrapper(dest, destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(destResponse->numInfo == 2);
        CHECK(destResponse->info[0].testId == 0);
        CHECK(std::string_view(destResponse->info[0].msg) == "Test runtime: 1.000 seconds");
        CHECK(destResponse->info[1].testId == 1);
        CHECK(std::string_view(destResponse->info[1].msg) == "Test runtime: 2.000 seconds");
    }
}

template <typename ResponseType>
void CheckSetResultCopied(ResponseType const &response)
{
    if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v12>
                  || std::is_same_v<ResponseType, dcgmDiagResponse_v11>)
    {
        REQUIRE(response.numTests == 1);
        REQUIRE(std::string_view(response.tests[0].name) == "memory");
    }
    else
    {
        REQUIRE(std::string_view(response.systemError.msg) == "legacy system error");
        REQUIRE(response.systemError.code == DCGM_FR_INTERNAL);
    }
}
} //namespace

TEST_CASE("DcgmDiagResponseWrapper: HasTest")
{
    SECTION("Unsupported version")
    {
        TestDcgmDiagResponseWrapper ddr;
        auto dr12Uptr = MakeUniqueZero<dcgmDiagResponse_v12>();
        auto &dr12    = *dr12Uptr;

        dr12.numTests           = 1;
        std::string const capoo = "capoo";
        SafeCopyTo(dr12.tests[0].name, capoo.c_str());

        REQUIRE(ddr.SetVersion(&dr12) == DCGM_ST_OK);
        ddr.m_version = dcgmDiagResponse_version9;
        CHECK(ddr.HasTest(capoo) == false);
        CHECK(ddr.HasTest("dogdog") == false);
    }

    SECTION("Basic case")
    {
        TestDcgmDiagResponseWrapper ddr;
        auto dr12Uptr = MakeUniqueZero<dcgmDiagResponse_v12>();
        auto &dr12    = *dr12Uptr;

        dr12.numTests            = 2;
        std::string const capoo  = "capoo";
        std::string const dogdog = "dogdog";
        SafeCopyTo(dr12.tests[0].name, capoo.c_str());
        SafeCopyTo(dr12.tests[1].name, dogdog.c_str());

        REQUIRE(ddr.SetVersion(&dr12) == DCGM_ST_OK);

        CHECK(ddr.HasTest(capoo) == true);
        CHECK(ddr.HasTest("dogdog") == true);
        CHECK(ddr.HasTest("rabbit") == false);
    }
}

TEST_CASE("DcgmDiagResponseWrapper::MergeEudResponse::Version Mismatch")
{
    SECTION("v12/v11 mismatch")
    {
        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        dest.SetVersion(destResponse.get());

        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v11>();
        src.SetVersion(srcResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_VER_MISMATCH);
    }

    SECTION("v11/v10 mismatch")
    {
        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v11>();
        dest.SetVersion(destResponse.get());

        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v10>();
        src.SetVersion(srcResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_VER_MISMATCH);
    }
}

TEST_CASE("DcgmDiagResponseWrapper::MergeEudResponse::v12")
{
    SECTION("Version 12: Destination includes eud results with non-DCGM_FR_EUD_NON_ROOT_USER code")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result = DCGM_DIAG_RESULT_PASS;
        srcResponse->numTests        = 1;
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, EUD_PLUGIN_NAME);
        destResponse->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[0].numErrors       = 1;
        destResponse->tests[0].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_TEST_FAILED;
        destResponse->numTests                 = 1;
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(destResponse->tests[0].result == DCGM_DIAG_RESULT_FAIL);
    }

    SECTION("Version 12: Category found")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result = DCGM_DIAG_RESULT_PASS;
        srcResponse->numTests        = 1;
        srcResponse->numCategories   = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        destResponse->numCategories            = 2;
        SafeCopyTo(destResponse->categories[0], SW_PLUGIN_NAME);
        SafeCopyTo(destResponse->categories[1], PLUGIN_CATEGORY_HW);
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(destResponse->tests[1].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(destResponse->tests[1].categoryIndex == 1);
        REQUIRE(destResponse->tests[1].numErrors == 0);
    }

    SECTION("Version 12: Category not found")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result = DCGM_DIAG_RESULT_PASS;
        srcResponse->numTests        = 1;
        srcResponse->numCategories   = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, EUD_PLUGIN_NAME);
        destResponse->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[0].numErrors       = 1;
        destResponse->tests[0].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 1;
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(destResponse->tests[0].name) == EUD_PLUGIN_NAME);
        REQUIRE(destResponse->tests[0].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(destResponse->tests[0].categoryIndex == 0);
        REQUIRE(destResponse->tests[0].numErrors == 0);
    }

    SECTION("Version 12: Merge error")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        srcResponse->tests[0].errorIndices[0] = 0;
        srcResponse->tests[0].errorIndices[1] = 1;
        srcResponse->numTests                 = 1;
        srcResponse->numErrors                = 2;
        srcResponse->errors[0].code           = 0xc8763;
        srcResponse->errors[1].code           = 3345678;
        srcResponse->numCategories            = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(destResponse->tests[0].name) == MEMORY_PLUGIN_NAME);
        REQUIRE(std::string_view(destResponse->tests[1].name) == EUD_PLUGIN_NAME);
        REQUIRE(destResponse->numTests == 2);
        REQUIRE(destResponse->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(destResponse->tests[1].numErrors == 2);
        REQUIRE(destResponse->tests[1].errorIndices[0] == 0);
        REQUIRE(destResponse->tests[1].errorIndices[1] == 1);
        REQUIRE(destResponse->numErrors == 2);
        REQUIRE(destResponse->errors[0].code == 0xc8763);
        REQUIRE(destResponse->errors[0].testId == 1);
        REQUIRE(destResponse->errors[1].code == 3345678);
        REQUIRE(destResponse->errors[1].testId == 1);
    }

    SECTION("Version 12: Merge info")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result         = DCGM_DIAG_RESULT_FAIL;
        srcResponse->tests[0].infoIndices[0] = 0;
        srcResponse->tests[0].infoIndices[1] = 1;
        srcResponse->numTests                = 1;
        srcResponse->numInfo                 = 2;
        SafeCopyTo(srcResponse->info[0].msg, "Hello Capoo!");
        SafeCopyTo(srcResponse->info[1].msg, "Hello Dogdog!");
        srcResponse->numCategories = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(destResponse->tests[0].name) == MEMORY_PLUGIN_NAME);
        REQUIRE(std::string_view(destResponse->tests[1].name) == EUD_PLUGIN_NAME);
        REQUIRE(destResponse->numTests == 2);
        REQUIRE(destResponse->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(destResponse->tests[1].numInfo == 2);
        REQUIRE(destResponse->tests[1].infoIndices[0] == 0);
        REQUIRE(destResponse->tests[1].infoIndices[1] == 1);
        REQUIRE(destResponse->numInfo == 2);
        REQUIRE(std::string_view(destResponse->info[0].msg) == "Hello Capoo!");
        REQUIRE(destResponse->info[0].testId == 1);
        REQUIRE(std::string_view(destResponse->info[1].msg) == "Hello Dogdog!");
        REQUIRE(destResponse->info[1].testId == 1);
    }

    SECTION("Version 12: Merge empty results")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result           = DCGM_DIAG_RESULT_FAIL;
        srcResponse->tests[0].resultIndices[0] = 0;
        srcResponse->tests[0].resultIndices[1] = 1;
        srcResponse->numTests                  = 1;
        srcResponse->numResults                = 2;
        srcResponse->results[0].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        srcResponse->results[0].result         = DCGM_DIAG_RESULT_FAIL;
        srcResponse->results[1].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };
        srcResponse->results[1].result         = DCGM_DIAG_RESULT_PASS;
        srcResponse->numCategories             = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(destResponse->tests[0].name) == MEMORY_PLUGIN_NAME);
        REQUIRE(std::string_view(destResponse->tests[1].name) == EUD_PLUGIN_NAME);
        REQUIRE(destResponse->numTests == 2);
        REQUIRE(destResponse->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(destResponse->tests[1].numResults == 2);
        REQUIRE(destResponse->tests[1].resultIndices[0] == 0);
        REQUIRE(destResponse->tests[1].resultIndices[1] == 1);
        REQUIRE(destResponse->numResults == 2);
        REQUIRE(destResponse->results[0].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(destResponse->results[0].entity.entityId == 0);
        REQUIRE(destResponse->results[0].testId == 1);
        REQUIRE(destResponse->results[0].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(destResponse->results[1].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(destResponse->results[1].entity.entityId == 1);
        REQUIRE(destResponse->results[1].testId == 1);
        REQUIRE(destResponse->results[1].result == DCGM_DIAG_RESULT_PASS);
    }

    SECTION("Version 12: Merge non-empty results")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result           = DCGM_DIAG_RESULT_FAIL;
        srcResponse->tests[0].resultIndices[0] = 0;
        srcResponse->tests[0].resultIndices[1] = 1;
        srcResponse->tests[0].numResults       = 2;
        srcResponse->numTests                  = 1;
        srcResponse->numResults                = 2;
        srcResponse->results[0].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        srcResponse->results[0].result         = DCGM_DIAG_RESULT_FAIL;
        srcResponse->results[0].testId         = 0;
        srcResponse->results[1].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };
        srcResponse->results[1].result         = DCGM_DIAG_RESULT_PASS;
        srcResponse->results[1].testId         = 0;
        srcResponse->numCategories             = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result           = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors        = 1;
        destResponse->tests[1].errorIndices[0]  = 0;
        destResponse->errors[0].code            = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                 = 1;
        destResponse->tests[1].resultIndices[0] = 0;
        destResponse->tests[1].resultIndices[1] = 1;
        destResponse->tests[1].numResults       = 2;
        destResponse->results[0].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        destResponse->results[0].result         = DCGM_DIAG_RESULT_FAIL;
        destResponse->results[0].testId         = 1;
        destResponse->results[1].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };
        destResponse->results[1].result         = DCGM_DIAG_RESULT_FAIL;
        destResponse->results[1].testId         = 1;
        destResponse->numResults                = 2;
        destResponse->numTests                  = 2;
        dest.SetVersion12(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(destResponse->tests[0].name) == MEMORY_PLUGIN_NAME);
        REQUIRE(std::string_view(destResponse->tests[1].name) == EUD_PLUGIN_NAME);
        REQUIRE(destResponse->numTests == 2);
        REQUIRE(destResponse->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(destResponse->tests[1].numResults == 2);
        REQUIRE(destResponse->tests[1].resultIndices[0] == 0);
        REQUIRE(destResponse->tests[1].resultIndices[1] == 1);
        REQUIRE(destResponse->numResults == 2);
        REQUIRE(destResponse->results[0].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(destResponse->results[0].entity.entityId == 0);
        REQUIRE(destResponse->results[0].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(destResponse->results[0].testId == 1);
        REQUIRE(destResponse->results[1].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(destResponse->results[1].entity.entityId == 1);
        REQUIRE(destResponse->results[1].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(destResponse->results[1].testId == 1);
    }

    SECTION("Version 12: Merge aux")
    {
        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(srcResponse->tests[0].name, EUD_PLUGIN_NAME);
        srcResponse->tests[0].result = DCGM_DIAG_RESULT_PASS;
        SafeCopyTo(srcResponse->tests[0].auxData.data, "Hello Capoo!");
        srcResponse->tests[0].auxData.version = dcgmDiagTestAuxData_version1;
        srcResponse->numTests                 = 1;
        srcResponse->numErrors                = 0;
        srcResponse->numCategories            = 1;
        SafeCopyTo(srcResponse->categories[0], PLUGIN_CATEGORY_HW);
        src.SetVersion(srcResponse.get());

        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<dcgmDiagResponse_v12>();
        SafeCopyTo(destResponse->tests[0].name, MEMORY_PLUGIN_NAME);
        SafeCopyTo(destResponse->tests[1].name, EUD_PLUGIN_NAME);
        destResponse->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        destResponse->tests[1].numErrors       = 1;
        destResponse->tests[1].errorIndices[0] = 0;
        destResponse->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        destResponse->numErrors                = 1;
        destResponse->numTests                 = 2;
        dest.SetVersion(destResponse.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(destResponse->numTests == 2);
        REQUIRE(std::string_view(destResponse->tests[0].name) == MEMORY_PLUGIN_NAME);
        REQUIRE(std::string_view(destResponse->tests[1].name) == EUD_PLUGIN_NAME);
        REQUIRE(destResponse->tests[1].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(std::string_view(destResponse->tests[1].auxData.data) == "Hello Capoo!");
        REQUIRE(destResponse->tests[1].auxData.version == dcgmDiagTestAuxData_version1);
        REQUIRE(destResponse->tests[1].numErrors == 0);
    }
}

TEST_CASE("DcgmDiagResponseWrapper::MergeEudResponse::v11")
{
    SECTION("Version 11: Destination includes eud results with non-DCGM_FR_EUD_NON_ROOT_USER code")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result = DCGM_DIAG_RESULT_PASS;
        dr11Src->numTests        = 1;
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "eud");
        dr11Dest->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[0].numErrors       = 1;
        dr11Dest->tests[0].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_TEST_FAILED;
        dr11Dest->numTests                 = 1;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(dr11Dest->tests[0].result == DCGM_DIAG_RESULT_FAIL);
    }

    SECTION("Version 11: Category found")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result = DCGM_DIAG_RESULT_PASS;
        dr11Src->numTests        = 1;
        dr11Src->numCategories   = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[1].name, "eud");
        dr11Dest->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[1].numErrors       = 1;
        dr11Dest->tests[1].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                = 1;
        dr11Dest->numTests                 = 2;
        dr11Dest->numCategories            = 2;
        SafeCopyTo(dr11Dest->categories[0], "software");
        SafeCopyTo(dr11Dest->categories[1], "hardware");
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(dr11Dest->tests[1].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(dr11Dest->tests[1].categoryIndex == 1);
        REQUIRE(dr11Dest->tests[1].numErrors == 0);
    }

    SECTION("Version 11: Category not found")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result = DCGM_DIAG_RESULT_PASS;
        dr11Src->numTests        = 1;
        dr11Src->numCategories   = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "eud");
        dr11Dest->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[0].numErrors       = 1;
        dr11Dest->tests[0].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                = 1;
        dr11Dest->numTests                 = 1;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr11Dest->tests[0].name) == "eud");
        REQUIRE(dr11Dest->tests[0].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(dr11Dest->tests[0].categoryIndex == 0);
        REQUIRE(dr11Dest->tests[0].numErrors == 0);
    }

    SECTION("Version 11: Merge error")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Src->tests[0].errorIndices[0] = 0;
        dr11Src->tests[0].errorIndices[1] = 1;
        dr11Src->numTests                 = 1;
        dr11Src->numErrors                = 2;
        dr11Src->errors[0].code           = 0xc8763;
        dr11Src->errors[1].code           = 3345678;
        dr11Src->numCategories            = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "memory");
        SafeCopyTo(dr11Dest->tests[1].name, "eud");
        dr11Dest->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[1].numErrors       = 1;
        dr11Dest->tests[1].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                = 1;
        dr11Dest->numTests                 = 2;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr11Dest->tests[0].name) == "memory");
        REQUIRE(std::string_view(dr11Dest->tests[1].name) == "eud");
        REQUIRE(dr11Dest->numTests == 2);
        REQUIRE(dr11Dest->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr11Dest->tests[1].numErrors == 2);
        REQUIRE(dr11Dest->tests[1].errorIndices[0] == 0);
        REQUIRE(dr11Dest->tests[1].errorIndices[1] == 1);
        REQUIRE(dr11Dest->numErrors == 2);
        REQUIRE(dr11Dest->errors[0].code == 0xc8763);
        REQUIRE(dr11Dest->errors[0].testId == 1);
        REQUIRE(dr11Dest->errors[1].code == 3345678);
        REQUIRE(dr11Dest->errors[1].testId == 1);
    }

    SECTION("Version 11: Merge info")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result         = DCGM_DIAG_RESULT_FAIL;
        dr11Src->tests[0].infoIndices[0] = 0;
        dr11Src->tests[0].infoIndices[1] = 1;
        dr11Src->numTests                = 1;
        dr11Src->numInfo                 = 2;
        SafeCopyTo(dr11Src->info[0].msg, "Hello Capoo!");
        SafeCopyTo(dr11Src->info[1].msg, "Hello Dogdog!");
        dr11Src->numCategories = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "memory");
        SafeCopyTo(dr11Dest->tests[1].name, "eud");
        dr11Dest->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[1].numErrors       = 1;
        dr11Dest->tests[1].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                = 1;
        dr11Dest->numTests                 = 2;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr11Dest->tests[0].name) == "memory");
        REQUIRE(std::string_view(dr11Dest->tests[1].name) == "eud");
        REQUIRE(dr11Dest->numTests == 2);
        REQUIRE(dr11Dest->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr11Dest->tests[1].numInfo == 2);
        REQUIRE(dr11Dest->tests[1].infoIndices[0] == 0);
        REQUIRE(dr11Dest->tests[1].infoIndices[1] == 1);
        REQUIRE(dr11Dest->numInfo == 2);
        REQUIRE(std::string_view(dr11Dest->info[0].msg) == "Hello Capoo!");
        REQUIRE(dr11Dest->info[0].testId == 1);
        REQUIRE(std::string_view(dr11Dest->info[1].msg) == "Hello Dogdog!");
        REQUIRE(dr11Dest->info[1].testId == 1);
    }

    SECTION("Version 11: Merge empty results")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result           = DCGM_DIAG_RESULT_FAIL;
        dr11Src->tests[0].resultIndices[0] = 0;
        dr11Src->tests[0].resultIndices[1] = 1;
        dr11Src->numTests                  = 1;
        dr11Src->numResults                = 2;
        dr11Src->results[0].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        dr11Src->results[0].result         = DCGM_DIAG_RESULT_FAIL;
        dr11Src->results[1].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };
        dr11Src->results[1].result         = DCGM_DIAG_RESULT_PASS;
        dr11Src->numCategories             = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "memory");
        SafeCopyTo(dr11Dest->tests[1].name, "eud");
        dr11Dest->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[1].numErrors       = 1;
        dr11Dest->tests[1].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                = 1;
        dr11Dest->numTests                 = 2;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr11Dest->tests[0].name) == "memory");
        REQUIRE(std::string_view(dr11Dest->tests[1].name) == "eud");
        REQUIRE(dr11Dest->numTests == 2);
        REQUIRE(dr11Dest->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr11Dest->tests[1].numResults == 2);
        REQUIRE(dr11Dest->tests[1].resultIndices[0] == 0);
        REQUIRE(dr11Dest->tests[1].resultIndices[1] == 1);
        REQUIRE(dr11Dest->numResults == 2);
        REQUIRE(dr11Dest->results[0].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(dr11Dest->results[0].entity.entityId == 0);
        REQUIRE(dr11Dest->results[0].testId == 1);
        REQUIRE(dr11Dest->results[0].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr11Dest->results[1].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(dr11Dest->results[1].entity.entityId == 1);
        REQUIRE(dr11Dest->results[1].testId == 1);
        REQUIRE(dr11Dest->results[1].result == DCGM_DIAG_RESULT_PASS);
    }

    SECTION("Version 11: Merge non-empty results")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result           = DCGM_DIAG_RESULT_FAIL;
        dr11Src->tests[0].resultIndices[0] = 0;
        dr11Src->tests[0].resultIndices[1] = 1;
        dr11Src->tests[0].numResults       = 2;
        dr11Src->numTests                  = 1;
        dr11Src->numResults                = 2;
        dr11Src->results[0].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        dr11Src->results[0].result         = DCGM_DIAG_RESULT_FAIL;
        dr11Src->results[0].testId         = 0;
        dr11Src->results[1].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };
        dr11Src->results[1].result         = DCGM_DIAG_RESULT_PASS;
        dr11Src->results[1].testId         = 0;
        dr11Src->numCategories             = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "memory");
        SafeCopyTo(dr11Dest->tests[1].name, "eud");
        dr11Dest->tests[1].result           = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[1].numErrors        = 1;
        dr11Dest->tests[1].errorIndices[0]  = 0;
        dr11Dest->errors[0].code            = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                 = 1;
        dr11Dest->tests[1].resultIndices[0] = 0;
        dr11Dest->tests[1].resultIndices[1] = 1;
        dr11Dest->tests[1].numResults       = 2;
        dr11Dest->results[0].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        dr11Dest->results[0].result         = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->results[0].testId         = 1;
        dr11Dest->results[1].entity         = dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };
        dr11Dest->results[1].result         = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->results[1].testId         = 1;
        dr11Dest->numResults                = 2;
        dr11Dest->numTests                  = 2;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr11Dest->tests[0].name) == "memory");
        REQUIRE(std::string_view(dr11Dest->tests[1].name) == "eud");
        REQUIRE(dr11Dest->numTests == 2);
        REQUIRE(dr11Dest->tests[1].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr11Dest->tests[1].numResults == 2);
        REQUIRE(dr11Dest->tests[1].resultIndices[0] == 0);
        REQUIRE(dr11Dest->tests[1].resultIndices[1] == 1);
        REQUIRE(dr11Dest->numResults == 2);
        REQUIRE(dr11Dest->results[0].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(dr11Dest->results[0].entity.entityId == 0);
        REQUIRE(dr11Dest->results[0].result == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr11Dest->results[0].testId == 1);
        REQUIRE(dr11Dest->results[1].entity.entityGroupId == DCGM_FE_GPU);
        REQUIRE(dr11Dest->results[1].entity.entityId == 1);
        REQUIRE(dr11Dest->results[1].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(dr11Dest->results[1].testId == 1);
    }

    SECTION("Version 11: Merge aux")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Src = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Src.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Src->tests[0].name, "eud");
        dr11Src->tests[0].result = DCGM_DIAG_RESULT_PASS;
        SafeCopyTo(dr11Src->tests[0].auxData.data, "Hello Capoo!");
        dr11Src->tests[0].auxData.version = dcgmDiagTestAuxData_version1;
        dr11Src->numTests                 = 1;
        dr11Src->numErrors                = 0;
        dr11Src->numCategories            = 1;
        SafeCopyTo(dr11Src->categories[0], "hardware");
        src.SetVersion11(dr11Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v11> dr11Dest = std::make_unique<dcgmDiagResponse_v11>();
        memset(dr11Dest.get(), 0, sizeof(dcgmDiagResponse_v11));
        SafeCopyTo(dr11Dest->tests[0].name, "memory");
        SafeCopyTo(dr11Dest->tests[1].name, "eud");
        dr11Dest->tests[1].result          = DCGM_DIAG_RESULT_FAIL;
        dr11Dest->tests[1].numErrors       = 1;
        dr11Dest->tests[1].errorIndices[0] = 0;
        dr11Dest->errors[0].code           = DCGM_FR_EUD_NON_ROOT_USER;
        dr11Dest->numErrors                = 1;
        dr11Dest->numTests                 = 2;
        dest.SetVersion11(dr11Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(dr11Dest->numTests == 2);
        REQUIRE(std::string_view(dr11Dest->tests[0].name) == "memory");
        REQUIRE(std::string_view(dr11Dest->tests[1].name) == "eud");
        REQUIRE(dr11Dest->tests[1].result == DCGM_DIAG_RESULT_PASS);
        REQUIRE(std::string_view(dr11Dest->tests[1].auxData.data) == "Hello Capoo!");
        REQUIRE(dr11Dest->tests[1].auxData.version == dcgmDiagTestAuxData_version1);
        REQUIRE(dr11Dest->tests[1].numErrors == 0);
    }
}


TEST_CASE("DcgmDiagResponseWrapper::MergeEudResponse::v10")
{
    SECTION("Version 10: Merge aux")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Src = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Src.get(), 0, sizeof(dcgmDiagResponse_v10));
        SafeCopyTo(dr10Src->auxDataPerTest[DCGM_EUD_TEST_INDEX].data, "Hello Capoo!");
        dr10Src->gpuCount                                               = 1;
        dr10Src->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status = DCGM_DIAG_RESULT_PASS;
        dr10Src->auxDataPerTest[DCGM_EUD_TEST_INDEX].version            = dcgmDiagTestAuxData_version1;
        src.SetVersion10(dr10Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Dest = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Dest.get(), 0, sizeof(dcgmDiagResponse_v10));
        dr10Dest->gpuCount                                                      = 1;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status        = DCGM_DIAG_RESULT_FAIL;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code = DCGM_FR_EUD_NON_ROOT_USER;
        dest.SetVersion10(dr10Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr10Dest->auxDataPerTest[DCGM_EUD_TEST_INDEX].data) == "Hello Capoo!");
        REQUIRE(dr10Dest->auxDataPerTest[DCGM_EUD_TEST_INDEX].version == dcgmDiagTestAuxData_version1);
    }

    SECTION("Version 10: Skip merge")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Src = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Src.get(), 0, sizeof(dcgmDiagResponse_v10));
        SafeCopyTo(dr10Src->auxDataPerTest[DCGM_EUD_TEST_INDEX].data, "Hello Capoo!");
        dr10Src->gpuCount                                               = 1;
        dr10Src->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status = DCGM_DIAG_RESULT_PASS;
        dr10Src->auxDataPerTest[DCGM_EUD_TEST_INDEX].version            = dcgmDiagTestAuxData_version1;
        src.SetVersion10(dr10Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Dest = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Dest.get(), 0, sizeof(dcgmDiagResponse_v10));
        dr10Dest->gpuCount                                               = 1;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status = DCGM_DIAG_RESULT_PASS;
        dest.SetVersion10(dr10Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(std::string_view(dr10Dest->auxDataPerTest[DCGM_EUD_TEST_INDEX].data).empty());
        REQUIRE(dr10Dest->auxDataPerTest[DCGM_EUD_TEST_INDEX].version == 0);
    }

    SECTION("Version 10: Merge - Fail with NON_ROOT_USER case")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Src = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Src.get(), 0, sizeof(dcgmDiagResponse_v10));
        SafeCopyTo(dr10Src->auxDataPerTest[DCGM_EUD_TEST_INDEX].data, "Hello Capoo!");
        dr10Src->gpuCount                                                      = 1;
        dr10Src->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status        = DCGM_DIAG_RESULT_FAIL;
        dr10Src->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code = 0xc8763;
        src.SetVersion10(dr10Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Dest = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Dest.get(), 0, sizeof(dcgmDiagResponse_v10));
        dr10Dest->gpuCount                                                      = 1;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status        = DCGM_DIAG_RESULT_FAIL;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code = DCGM_FR_EUD_NON_ROOT_USER;
        dest.SetVersion10(dr10Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code == 0xc8763);
    }

    SECTION("Version 10: Merge - NOT_RUN case")
    {
        TestDcgmDiagResponseWrapper src;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Src = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Src.get(), 0, sizeof(dcgmDiagResponse_v10));
        SafeCopyTo(dr10Src->auxDataPerTest[DCGM_EUD_TEST_INDEX].data, "Hello Capoo!");
        dr10Src->gpuCount                                                      = 1;
        dr10Src->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status        = DCGM_DIAG_RESULT_FAIL;
        dr10Src->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code = 0xc8763;
        src.SetVersion10(dr10Src.get());

        TestDcgmDiagResponseWrapper dest;
        std::unique_ptr<dcgmDiagResponse_v10> dr10Dest = std::make_unique<dcgmDiagResponse_v10>();
        memset(dr10Dest.get(), 0, sizeof(dcgmDiagResponse_v10));
        dr10Dest->gpuCount                                                      = 1;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status        = DCGM_DIAG_RESULT_NOT_RUN;
        dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code = DCGM_FR_OK;
        dest.SetVersion10(dr10Dest.get());

        REQUIRE(dest.MergeEudResponse(src) == DCGM_ST_OK);
        REQUIRE(dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].status == DCGM_DIAG_RESULT_FAIL);
        REQUIRE(dr10Dest->perGpuResponses[0].results[DCGM_EUD_TEST_INDEX].error[0].code == 0xc8763);
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper::RecordSystemError",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11,
                   dcgmDiagResponse_v10,
                   dcgmDiagResponse_v9,
                   dcgmDiagResponse_v8,
                   dcgmDiagResponse_v7)
{
    using ResponseType = TestType;

    DYNAMIC_SECTION("Testing version " << DcgmNs::ResponseVersionTrait<ResponseType>::version)
    {
        TestDcgmDiagResponseWrapper wrapper;

        auto response = MakeUniqueZero<ResponseType>();
        wrapper.SetVersion(response.get());

        static const std::string horrible("You've Moash'ed things horribly");

        wrapper.RecordSystemError(horrible);

        if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v12>
                      || std::is_same_v<ResponseType, dcgmDiagResponse_v11>)
        {
            REQUIRE(wrapper.GetSystemErr() == horrible);
        }
        else
        {
            REQUIRE(response->systemError.msg == horrible);
        }
    }
}

TEST_CASE("DcgmDiagResponseWrapper::GetSystemErr")
{
    SECTION("uninitialized wrapper returns explanatory error")
    {
        TestDcgmDiagResponseWrapper wrapper;
        REQUIRE(wrapper.GetSystemErr() == "ERROR: Must initialize DcgmDiagResponseWrapper before using.");
    }

    SECTION("v12 concatenates all system errors")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();
        wrapper.SetVersion(response.get());

        wrapper.RecordSystemError("first");
        wrapper.RecordSystemError("second");

        REQUIRE(wrapper.GetSystemErr() == "first\nsecond");
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper: selects only system errors produced through this wrapper",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11,
                   dcgmDiagResponse_v10,
                   dcgmDiagResponse_v9,
                   dcgmDiagResponse_v8,
                   dcgmDiagResponse_v7)
{
    auto response = MakeUniqueZero<TestType>();
    DcgmDiagResponseWrapper previous;
    REQUIRE(previous.SetVersion(response.get()) == DCGM_ST_OK);
    previous.RecordSystemError("seeded error");

    TestDcgmDiagResponseWrapper current;
    REQUIRE(current.SetVersion(response.get()) == DCGM_ST_OK);
    CHECK(current.GetSystemErrors().empty());
    CHECK_FALSE(current.ReplaceSystemError("seeded error", "changed error"));

    SECTION("a new error is recorded without replacing the full response")
    {
        current.RecordSystemError("current error");
        CHECK(current.GetSystemErrors() == std::vector<std::string> { "current error" });
        if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v12> || std::is_same_v<TestType, dcgmDiagResponse_v11>)
        {
            CHECK_FALSE(current.ReplaceSystemError("seeded error", "changed error"));
            CHECK(current.GetSystemErr() == "seeded error\ncurrent error");
        }
    }
    SECTION("a duplicate seeded error does not prevent replacing the current error")
    {
        current.RecordSystemError("seeded error");
        REQUIRE(current.ReplaceSystemError("seeded error", "current error"));
        CHECK(current.GetSystemErrors() == std::vector<std::string> { "current error" });
        if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v12> || std::is_same_v<TestType, dcgmDiagResponse_v11>)
        {
            CHECK(current.GetSystemErr() == "seeded error\ncurrent error");
        }
    }
    SECTION("a full response is received")
    {
        auto incoming = MakeUniqueZero<TestType>();
        DcgmDiagResponseWrapper producer;
        REQUIRE(producer.SetVersion(incoming.get()) == DCGM_ST_OK);
        producer.RecordSystemError("current error");
        auto bytes = std::as_writable_bytes(std::span(incoming.get(), 1));
        REQUIRE(current.SetResult(bytes) == DCGM_ST_OK);
        CHECK(current.GetSystemErrors() == std::vector<std::string> { "current error" });
    }
    if constexpr (!std::is_same_v<TestType, dcgmDiagResponse_v7>)
    {
        SECTION("an EUD response is adopted")
        {
            auto incoming = MakeUniqueZero<TestType>();
            DcgmDiagResponseWrapper producer;
            REQUIRE(producer.SetVersion(incoming.get()) == DCGM_ST_OK);
            producer.RecordSystemError("current error");
            REQUIRE(current.AdoptEudResponse(producer) == DCGM_ST_OK);
            CHECK(current.GetSystemErrors() == std::vector<std::string> { "current error" });
        }
    }
    if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v12> || std::is_same_v<TestType, dcgmDiagResponse_v11>)
    {
        SECTION("an EUD system error is merged")
        {
            auto incoming = MakeUniqueZero<TestType>();
            DcgmDiagResponseWrapper producer;
            REQUIRE(producer.SetVersion(incoming.get()) == DCGM_ST_OK);
            producer.RecordSystemError("current error");
            REQUIRE(current.MergeEudResponse(producer) == DCGM_ST_OK);
            CHECK(current.GetSystemErrors() == std::vector<std::string> { "current error" });
            CHECK(current.GetSystemErr() == "seeded error\ncurrent error");
        }
    }
    if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v12> || std::is_same_v<TestType, dcgmDiagResponse_v11>
                  || std::is_same_v<TestType, dcgmDiagResponse_v10>)
    {
        SECTION("deprecated version binding starts another response")
        {
            current.RecordSystemError("current error");
            if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v12>)
            {
                REQUIRE(current.SetVersion12(response.get()) == DCGM_ST_OK);
            }
            else if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v11>)
            {
                REQUIRE(current.SetVersion11(response.get()) == DCGM_ST_OK);
            }
            else
            {
                REQUIRE(current.SetVersion10(response.get()) == DCGM_ST_OK);
            }
            CHECK(current.GetSystemErrors().empty());
            CHECK_FALSE(current.ReplaceSystemError("current error", "changed error"));
        }
    }
    SECTION("a truncated response is rejected")
    {
        auto bytes = std::as_writable_bytes(std::span(response.get(), 1));
        REQUIRE(current.SetResult(bytes.first(bytes.size() - 1)) == DCGM_ST_GENERIC_ERROR);
        CHECK(current.GetSystemErrors().empty());
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper replaces only the matching system error",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11,
                   dcgmDiagResponse_v10,
                   dcgmDiagResponse_v9,
                   dcgmDiagResponse_v8,
                   dcgmDiagResponse_v7)
{
    using ResponseType = TestType;
    auto response      = MakeUniqueZero<ResponseType>();
    DcgmDiagResponseWrapper wrapper;
    REQUIRE(wrapper.SetVersion(response.get()) == DCGM_ST_OK);

    std::string const original = "GPU 0's MIG configuration is incompatible with the diagnostic because it prevents "
                                 "access to the entire GPU.";
    std::string const updated  = original + " Available GPU instance profiles: MIG 7g.80gb.";
    wrapper.RecordSystemError(original);

    if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v12>
                  || std::is_same_v<ResponseType, dcgmDiagResponse_v11>)
    {
        wrapper.RecordSystemError("another error");
        CHECK(response->numErrors == 2);
    }

    CHECK_FALSE(wrapper.ReplaceSystemError("a different error", updated));
    CHECK_FALSE(wrapper.ReplaceSystemError(original, std::string(DCGM_ERR_MSG_LENGTH, 'x')));
    CHECK(wrapper.ReplaceSystemError(original, updated));

    if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v12>
                  || std::is_same_v<ResponseType, dcgmDiagResponse_v11>)
    {
        CHECK(wrapper.GetSystemErr() == updated + "\nanother error");
        CHECK(response->numErrors == 2);
        CHECK(response->errors[0].code == DCGM_FR_INTERNAL);
        CHECK(std::string_view(response->errors[1].msg) == "another error");
        response->numErrors = std::size(response->errors) + 1;
        CHECK_FALSE(wrapper.ReplaceSystemError(updated, original));
    }
    else
    {
        CHECK(wrapper.GetSystemErr() == updated);
        CHECK(response->systemError.code == DCGM_FR_INTERNAL);
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper ignores unterminated system errors",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11,
                   dcgmDiagResponse_v10,
                   dcgmDiagResponse_v9,
                   dcgmDiagResponse_v8,
                   dcgmDiagResponse_v7)
{
    auto response = MakeUniqueZero<TestType>();
    DcgmDiagResponseWrapper wrapper;
    REQUIRE(wrapper.SetVersion(response.get()) == DCGM_ST_OK);
    wrapper.RecordSystemError("original");
    if constexpr (std::is_same_v<TestType, dcgmDiagResponse_v12> || std::is_same_v<TestType, dcgmDiagResponse_v11>)
    {
        std::memset(response->errors[0].msg, 'x', sizeof(response->errors[0].msg));
    }
    else
    {
        std::memset(response->systemError.msg, 'x', sizeof(response->systemError.msg));
    }
    CHECK(wrapper.GetSystemErrors().empty());
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper::SetResult",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11,
                   dcgmDiagResponse_v10,
                   dcgmDiagResponse_v9,
                   dcgmDiagResponse_v8,
                   dcgmDiagResponse_v7)
{
    using ResponseType = TestType;

    DYNAMIC_SECTION("Testing version " << DcgmNs::ResponseVersionTrait<ResponseType>::version)
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<ResponseType>();
        REQUIRE(wrapper.SetVersion(response.get()) == DCGM_ST_OK);

        ResponseType src {};
        PopulateSetResultSource(src);
        auto data = std::as_writable_bytes(std::span(&src, 1));

        SECTION("copies a complete response blob")
        {
            REQUIRE(wrapper.SetResult(data) == DCGM_ST_OK);
            CheckSetResultCopied(*response);
        }

        SECTION("rejects response blobs with the wrong size")
        {
            REQUIRE(wrapper.SetResult(data.first(data.size() - 1)) == DCGM_ST_GENERIC_ERROR);
        }
    }
}

TEST_CASE("DcgmDiagResponseWrapper::SetResult rejects unset version")
{
    TestDcgmDiagResponseWrapper wrapper;
    dcgmDiagResponse_v12 src {};
    auto data = std::as_writable_bytes(std::span(&src, 1));

    REQUIRE(wrapper.SetResult(data) == DCGM_ST_GENERIC_ERROR);
}

TEST_CASE("DcgmDiagResponseWrapper::AddCpuSerials")
{
    SECTION("uninitialized wrapper is invalid")
    {
        TestDcgmDiagResponseWrapper wrapper;
        REQUIRE(wrapper.AddCpuSerials() == false);
    }

    SECTION("legacy versions are unsupported")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v10>();
        wrapper.SetVersion(response.get());

        REQUIRE(wrapper.AddCpuSerials() == false);
    }

    SECTION("v12 with no CPU entities succeeds without querying serials")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response                              = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->numEntities                      = 1;
        response->entities[0].entity.entityGroupId = DCGM_FE_GPU;
        response->entities[0].entity.entityId      = 0;
        wrapper.SetVersion(response.get());

        REQUIRE(wrapper.AddCpuSerials() == true);
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper::AdoptEudResponse",
                   "",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11,
                   dcgmDiagResponse_v10,
                   dcgmDiagResponse_v9,
                   dcgmDiagResponse_v8,
                   dcgmDiagResponse_v7)
{
    using ResponseType = TestType;

    DYNAMIC_SECTION("Testing version " << DcgmNs::ResponseVersionTrait<ResponseType>::version)
    {
        TestDcgmDiagResponseWrapper dest;
        auto destResponse = MakeUniqueZero<ResponseType>();

        // Set up destination response
        if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v7>)
        {
            destResponse->levelOneTestCount = 123;
        }
        else
        {
            SafeCopyTo(destResponse->dcgmVersion, "4.2.0");
        }
        dest.SetVersion(destResponse.get());

        TestDcgmDiagResponseWrapper src;
        auto srcResponse = MakeUniqueZero<ResponseType>();

        // Set up source response
        if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v7>)
        {
            srcResponse->levelOneTestCount = 456;
        }
        else
        {
            SafeCopyTo(srcResponse->dcgmVersion, "4.2.0");
        }

        src.SetVersion(srcResponse.get());

        REQUIRE(dest.AdoptEudResponse(src) == DCGM_ST_OK);

        // Verify results
        if constexpr (std::is_same_v<ResponseType, dcgmDiagResponse_v7>)
        {
            REQUIRE(destResponse->levelOneTestCount == 123);
        }
        else
        {
            REQUIRE(std::string_view(destResponse->dcgmVersion) == "4.2.0");
        }
    }
}

TEST_CASE("DcgmDiagResponseWrapper::AdoptEudResponse::Version mismatch")
{
    TestDcgmDiagResponseWrapper dest;
    auto destRv7 = MakeUniqueZero<dcgmDiagResponse_v7>();
    dest.SetVersion(destRv7.get());

    TestDcgmDiagResponseWrapper src;
    auto srcRv8 = MakeUniqueZero<dcgmDiagResponse_v8>();
    src.SetVersion(srcRv8.get());

    REQUIRE(dest.AdoptEudResponse(src) == DCGM_ST_VER_MISMATCH);
}

TEST_CASE("DcgmDiagResponseWrapper::AddGpuStatusToAllTests")
{
    SECTION("Returns error for uninitialized wrapper")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);
        REQUIRE(ret == DCGM_ST_UNINITIALIZED);
    }

    SECTION("Returns error for unsupported version")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v11>();
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);
        REQUIRE(ret == DCGM_ST_NOT_SUPPORTED);
    }

    SECTION("Adds entity and results to response")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        // With no tests: adds entity but no results
        response->numTests = 0;
        wrapper.SetVersion(response.get());
        wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);
        REQUIRE(response->numEntities == 1);
        REQUIRE(response->entities[0].entity.entityId == 0);
        REQUIRE(response->numResults == 0);

        // With one test: adds entity and NOT_RUN result
        response->numTests = 1;
        SafeCopyTo(response->tests[0].name, "memory");
        wrapper.AddGpuStatusToAllTests(1, DcgmEntityStatusDetached, "2336", "0987654321", false);
        REQUIRE(response->numEntities == 2);
        REQUIRE(response->numResults == 1);
        REQUIRE(response->results[0].result == DCGM_DIAG_RESULT_NOT_RUN);
    }

    SECTION("Always adds error message regardless of isFail flag")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        response->numTests = 1;
        SafeCopyTo(response->tests[0].name, "memory");
        wrapper.SetVersion(response.get());

        // When isFail=true, adds error message
        wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);
        REQUIRE(response->numErrors == 1);
        REQUIRE(response->numInfo == 0);

        // When isFail=false, also adds error message
        wrapper.AddGpuStatusToAllTests(1, DcgmEntityStatusDetached, "2336", "0987654321", false);
        REQUIRE(response->numErrors == 2); // Now 2 errors
        REQUIRE(response->numInfo == 0);   // Still no info
    }

    SECTION("Updates test result based on isFail flag")
    {
        // Test isFail=true: updates PASS to FAIL
        TestDcgmDiagResponseWrapper wrapper1;
        auto response1             = MakeUniqueZero<dcgmDiagResponse_v12>();
        response1->numTests        = 1;
        response1->tests[0].result = DCGM_DIAG_RESULT_PASS;
        wrapper1.SetVersion(response1.get());

        wrapper1.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);
        REQUIRE(response1->tests[0].result == DCGM_DIAG_RESULT_FAIL);

        // Test isFail=false: does not update result
        TestDcgmDiagResponseWrapper wrapper2;
        auto response2             = MakeUniqueZero<dcgmDiagResponse_v12>();
        response2->numTests        = 1;
        response2->tests[0].result = DCGM_DIAG_RESULT_PASS;
        wrapper2.SetVersion(response2.get());

        wrapper2.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", false);
        REQUIRE(response2->tests[0].result == DCGM_DIAG_RESULT_PASS);
    }

    SECTION("Adds result for each test")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        response->numTests = 3;
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", false);

        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(response->numResults == 3);
        REQUIRE(response->tests[0].numResults == 1);
        REQUIRE(response->tests[1].numResults == 1);
        REQUIRE(response->tests[2].numResults == 1);
    }

    SECTION("Manages entities correctly")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        response->numTests = 1;
        wrapper.SetVersion(response.get());

        // Can add multiple different GPUs
        wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", false);
        wrapper.AddGpuStatusToAllTests(1, DcgmEntityStatusDetached, "2336", "0987654321", false);
        REQUIRE(response->numEntities == 2);
        REQUIRE(response->numResults == 2);

        // Does not duplicate if entity already exists
        wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", false);
        REQUIRE(response->numEntities == 2); // Still 2, not 3
        REQUIRE(response->numResults == 3);  // But results increase
    }

    SECTION("Does not update test result if already FAIL")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        response->numTests        = 1;
        response->tests[0].result = DCGM_DIAG_RESULT_FAIL;
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);

        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(response->tests[0].result == DCGM_DIAG_RESULT_FAIL);
    }

    SECTION("Uses correct status strings")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        response->numTests = 1;
        wrapper.SetVersion(response.get());

        // Test Detached status (always adds error message)
        wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", false);
        REQUIRE(std::string_view(response->errors[0].msg).contains("detached"));

        // Test Inaccessible status
        wrapper.AddGpuStatusToAllTests(1, DcgmEntityStatusInaccessible, "2336", "0987654321", false);
        REQUIRE(std::string_view(response->errors[1].msg).contains("inaccessible"));

        // Test unknown status (defaults to "unavailable")
        wrapper.AddGpuStatusToAllTests(2, static_cast<DcgmEntityStatus_t>(999), "2337", "1111111111", false);
        REQUIRE(std::string_view(response->errors[2].msg).contains("unavailable"));
    }

    SECTION("Returns error when arrays are full")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response = MakeUniqueZero<dcgmDiagResponse_v12>();

        // Test entities array full
        response->numEntities = DCGM_DIAG_RESPONSE_ENTITIES_MAX;
        response->numTests    = 1;
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(999, DcgmEntityStatusDetached, "2999", "9999999999", false);
        REQUIRE(ret == DCGM_ST_INSUFFICIENT_SIZE);

        // Test results array full (reset entities first)
        response->numEntities = 0;
        response->numResults  = DCGM_DIAG_RESPONSE_RESULTS_MAX;

        ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", false);
        REQUIRE(ret == DCGM_ST_INSUFFICIENT_SIZE);
    }

    SECTION("Skips a test whose result index array is full")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response                 = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->numTests            = 1;
        response->tests[0].numResults = DCGM_DIAG_TEST_RUN_RESULTS_MAX;
        SafeCopyTo(response->tests[0].name, "memory");
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);

        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(response->numResults == 0);
        REQUIRE(response->numErrors == 0);
    }

    SECTION("Skips error details when response error storage is full")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response       = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->numTests  = 1;
        response->numErrors = DCGM_DIAG_RESPONSE_ERRORS_MAX;
        SafeCopyTo(response->tests[0].name, "memory");
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);

        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(response->numResults == 1);
        REQUIRE(response->numErrors == DCGM_DIAG_RESPONSE_ERRORS_MAX);
        REQUIRE(response->tests[0].numErrors == 0);
    }

    SECTION("Skips error details when a test error index array is full")
    {
        TestDcgmDiagResponseWrapper wrapper;
        auto response                = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->numTests           = 1;
        response->tests[0].numErrors = DCGM_DIAG_TEST_RUN_ERROR_INDICES_MAX;
        SafeCopyTo(response->tests[0].name, "memory");
        wrapper.SetVersion(response.get());

        auto ret = wrapper.AddGpuStatusToAllTests(0, DcgmEntityStatusDetached, "2335", "1234567890", true);

        REQUIRE(ret == DCGM_ST_OK);
        REQUIRE(response->numResults == 1);
        REQUIRE(response->numErrors == 0);
        REQUIRE(response->tests[0].numErrors == DCGM_DIAG_TEST_RUN_ERROR_INDICES_MAX);
    }
}

class DcgmDiagResponseWrapperTestFixture
{
protected:
    DcgmDiagResponseWrapper wrapper;
};

SCENARIO_METHOD(DcgmDiagResponseWrapperTestFixture,
                "DcgmDiagResponseWrapper: public state and message capacity paths are explicit",
                "[diag]")
{
    GIVEN("a freshly constructed wrapper")
    {
        WHEN("its public state is queried")
        {
            auto const version       = wrapper.GetVersion();
            auto const containsTests = wrapper.HasTest("memory");

            THEN("the wrapper reports its documented empty state")
            {
                CHECK(version == 0);
                CHECK_FALSE(containsTests);
            }
        }
    }

    GIVEN("a wrapper initialized with a v12 response")
    {
        auto response      = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->numTests = 1;
        SafeCopyTo(response->tests[0].name, "memory");
        REQUIRE(wrapper.SetVersion(response.get()) == DCGM_ST_OK);

        WHEN("a second public SetVersion request is made")
        {
            auto other     = MakeUniqueZero<dcgmDiagResponse_v12>();
            auto const ret = wrapper.SetVersion(other.get());

            THEN("the original response remains the active response")
            {
                CHECK(ret == DCGM_ST_NOT_SUPPORTED);
                CHECK(wrapper.GetVersion() == dcgmDiagResponse_version12);
                CHECK(wrapper.HasTest("memory"));
                CHECK_FALSE(wrapper.HasTest("pcie"));
            }
        }
    }

    GIVEN("a v12 response whose system-error storage is full")
    {
        auto response       = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->numErrors = DCGM_DIAG_RESPONSE_ERRORS_MAX;
        SafeCopyTo(response->errors[0].msg, "first error is preserved");
        response->errors[0].testId = DCGM_DIAG_RESPONSE_SYSTEM_ERROR;
        REQUIRE(wrapper.SetVersion(response.get()) == DCGM_ST_OK);

        WHEN("another system error is recorded")
        {
            wrapper.RecordSystemError("overflow error is skipped");

            THEN("the response does not write past capacity or change the existing error")
            {
                CHECK(response->numErrors == DCGM_DIAG_RESPONSE_ERRORS_MAX);
                CHECK(std::string_view(response->errors[0].msg) == "first error is preserved");
                CHECK_FALSE(wrapper.GetSystemErr().contains("overflow error is skipped"));
            }
        }
    }

    GIVEN("a v11 response with named tests")
    {
        auto response      = MakeUniqueZero<dcgmDiagResponse_v11>();
        response->numTests = 2;
        SafeCopyTo(response->tests[0].name, "diagnostic");
        SafeCopyTo(response->tests[1].name, "eud");
        REQUIRE(wrapper.SetVersion(response.get()) == DCGM_ST_OK);

        WHEN("the response version and named tests are queried")
        {
            auto const version       = wrapper.GetVersion();
            auto const hasDiagnostic = wrapper.HasTest("diagnostic");
            auto const hasEud        = wrapper.HasTest("eud");
            auto const hasMemory     = wrapper.HasTest("memory");

            THEN("HasTest uses the v11 test layout")
            {
                CHECK(version == dcgmDiagResponse_version11);
                CHECK(hasDiagnostic);
                CHECK(hasEud);
                CHECK_FALSE(hasMemory);
            }
        }
    }
}

TEMPLATE_TEST_CASE("DcgmDiagResponseWrapper: CPU and NIC EUD reruns preserve the thermal failure and GPU EUD skip",
                   "[diag]",
                   dcgmDiagResponse_v12,
                   dcgmDiagResponse_v11)
{
    auto const eudTest     = GENERATE(CPU_EUD_TEST_NAME, NIC_EUD_PLUGIN_NAME);
    auto const entityGroup = std::string_view(eudTest) == CPU_EUD_TEST_NAME ? DCGM_FE_CPU : DCGM_FE_CONNECTX;
    auto dest              = MakeUniqueZero<TestType>();
    dest->numTests         = 3;
    SafeCopyTo(dest->tests[0].name, "diagnostic");
    dest->tests[0].result          = DCGM_DIAG_RESULT_FAIL;
    dest->tests[0].numErrors       = 1;
    dest->tests[0].errorIndices[0] = 0;
    dest->errors[0].code           = DCGM_FR_TEMP_VIOLATION;
    dest->errors[0].testId         = 0;
    dest->errors[0].entity         = { DCGM_FE_GPU, 7 };
    SafeCopyTo(dest->tests[1].name, EUD_PLUGIN_NAME);
    dest->tests[1].result = DCGM_DIAG_RESULT_SKIP;
    SafeCopyTo(dest->tests[2].name, eudTest);
    dest->tests[2].result          = DCGM_DIAG_RESULT_FAIL;
    dest->tests[2].numErrors       = 1;
    dest->tests[2].errorIndices[0] = 1;
    dest->errors[1].code           = DCGM_FR_EUD_NON_ROOT_USER;
    dest->errors[1].testId         = 2;
    dest->numErrors                = 2;
    auto source                    = MakeUniqueZero<TestType>();
    source->numTests               = 1;
    SafeCopyTo(source->tests[0].name, eudTest);
    source->tests[0].result           = DCGM_DIAG_RESULT_PASS;
    source->tests[0].numResults       = 1;
    source->tests[0].resultIndices[0] = 0;
    source->numResults                = 1;
    source->results[0].entity         = { entityGroup, 4 };
    source->results[0].result         = DCGM_DIAG_RESULT_PASS;
    source->results[0].testId         = 0;
    DcgmDiagResponseWrapper response;
    DcgmDiagResponseWrapper eudResponse;
    REQUIRE(response.SetVersion(dest.get()) == DCGM_ST_OK);
    REQUIRE(eudResponse.SetVersion(source.get()) == DCGM_ST_OK);
    REQUIRE(response.MergeEudResponse(eudResponse) == DCGM_ST_OK);
    CHECK(dest->tests[0].result == DCGM_DIAG_RESULT_FAIL);
    CHECK(dest->tests[1].result == DCGM_DIAG_RESULT_SKIP);
    CHECK(dest->tests[2].result == DCGM_DIAG_RESULT_PASS);
    CHECK(dest->numErrors == 1);
    CHECK(dest->errors[0].code == DCGM_FR_TEMP_VIOLATION);
    CHECK(dest->errors[0].entity.entityId == 7);
    REQUIRE(dest->tests[2].numResults == 1);
    auto const &eudResult = dest->results[dest->tests[2].resultIndices[0]];
    CHECK(eudResult.entity.entityGroupId == entityGroup);
    CHECK(eudResult.entity.entityId == 4);
    CHECK(eudResult.result == DCGM_DIAG_RESULT_PASS);
}

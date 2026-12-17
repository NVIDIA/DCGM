/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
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
#include <catch2/catch_all.hpp>

#include <CerrCapture.hpp>
#include <CoutCapture.hpp>
#include <TempDir.hpp>
#include <TempFile.hpp>

#include <DcgmStringHelpers.h>
#include <Diag.h>
#include <MockDcgmOps.h>
#include <NvcmTCLAP.h>
#include <NvvsJsonStrings.h>
#include <PluginStrings.h>
#include <UniquePtrUtil.h>
#include <dcgm_errors.h>
#include <dcgm_structs.h>
#include <fmt/format.h>
#include <json/json.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string_view>

std::ifstream::pos_type filesize(const std::string &filename);

namespace
{
/**
 * Test adapter that exposes protected diagnostic display helpers and state.
 */
class TestDiag : public Diag
{
public:
    using Diag::Diag;
    using Diag::HelperBuildFailureMessage;
    using Diag::HelperDisplayAsCli;
    using Diag::HelperDisplayAsJson;
    using Diag::HelperDisplayCategory;
    using Diag::HelperDisplayCpuInfo;
    using Diag::HelperDisplayDiagResult;
    using Diag::HelperDisplayEntityResults;
    using Diag::HelperDisplayFailureMessage;
    using Diag::HelperDisplayGlobalResult;
    using Diag::HelperDisplayMetadata;
    using Diag::HelperDisplayTestVersions;
    using Diag::HelperDisplayVersionAndDevIds;
    using Diag::HelperJsonAddCategory;
    using Diag::HelperJsonAddMetadata;
    using Diag::HelperJsonAddTest;
    using Diag::HelperJsonAddTestSummary;
    using Diag::m_drd;
    using Diag::m_embeddedHostEngine;
    using Diag::m_hostname;
    using Diag::m_iterations;
    using Diag::m_jsonOutput;
    using Diag::m_jsonTmpValue;

    [[nodiscard]] std::string HelperDisplayDiagResultWarn(dcgmDiagResult_t val) const
    {
        return HelperDisplayDiagResult(val, DDR_DISPLAY_WARN);
    }
};

struct DiagTestFixture
{
    static Json::Value ParseJsonOutput(std::string const &jsonText)
    {
        Json::Value root;
        Json::Reader reader;
        INFO(jsonText);
        REQUIRE(reader.parse(jsonText, root));
        return root;
    }

    static Json::Value ParseSingleJsonDocument(std::string const &jsonText)
    {
        Json::CharReaderBuilder builder;
        builder["failIfExtra"] = true;

        Json::Value root;
        Json::String errors;
        std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
        REQUIRE(reader != nullptr);
        INFO(jsonText);
        bool const parsed = reader->parse(jsonText.data(), jsonText.data() + jsonText.size(), &root, &errors);
        INFO(errors);
        REQUIRE(parsed);
        return root;
    }

    [[nodiscard]] static size_t CountOccurrences(std::string_view haystack, std::string_view needle)
    {
        size_t count = 0;
        size_t pos   = 0;

        while ((pos = haystack.find(needle, pos)) != std::string_view::npos)
        {
            ++count;
            pos += needle.size();
        }

        return count;
    }

    static std::unique_ptr<dcgmDiagResponse_v12> MakeDiagResponse()
    {
        auto response     = MakeUniqueZero<dcgmDiagResponse_v12>();
        response->version = dcgmDiagResponse_version12;
        return response;
    }

    static void AddCategory(dcgmDiagResponse_v12 &response, unsigned int categoryIndex, char const *categoryName)
    {
        REQUIRE(categoryIndex < std::size(response.categories));
        SafeCopyTo(response.categories[categoryIndex], categoryName);
        response.numCategories
            = static_cast<unsigned char>(std::max<unsigned int>(response.numCategories, categoryIndex + 1));
    }

    static dcgmDiagTestRun_v2 &AddTest(dcgmDiagResponse_v12 &response,
                                       unsigned int testIndex,
                                       char const *testName,
                                       unsigned int categoryIndex,
                                       dcgmDiagResult_t result)
    {
        REQUIRE(testIndex < std::size(response.tests));

        dcgmDiagTestRun_v2 &test = response.tests[testIndex];
        SafeCopyTo(test.name, testName);
        test.categoryIndex = static_cast<unsigned char>(categoryIndex);
        test.result        = result;
        response.numTests  = static_cast<unsigned char>(std::max<unsigned int>(response.numTests, testIndex + 1));

        return test;
    }

    static dcgmDiagEntityResult_v1 &AddEntityResult(dcgmDiagResponse_v12 &response,
                                                    dcgmDiagTestRun_v2 &test,
                                                    unsigned int resultIndex,
                                                    dcgmGroupEntityPair_t entity,
                                                    dcgmDiagResult_t result)
    {
        REQUIRE(resultIndex < std::size(response.results));
        REQUIRE(test.numResults < std::size(test.resultIndices));

        dcgmDiagEntityResult_v1 &entityResult = response.results[resultIndex];
        entityResult.entity                   = entity;
        entityResult.result                   = result;
        test.resultIndices[test.numResults]   = static_cast<unsigned short>(resultIndex);
        test.numResults += 1;
        response.numResults = static_cast<unsigned short>(std::max<unsigned int>(response.numResults, resultIndex + 1));

        return entityResult;
    }

    static dcgmDiagError_v1 &AddError(dcgmDiagResponse_v12 &response,
                                      dcgmDiagTestRun_v2 &test,
                                      unsigned int errorIndex,
                                      dcgmGroupEntityPair_t entity,
                                      char const *message,
                                      unsigned int code = DCGM_FR_INTERNAL)
    {
        REQUIRE(errorIndex < std::size(response.errors));
        REQUIRE(test.numErrors < std::size(test.errorIndices));

        dcgmDiagError_v1 &error = response.errors[errorIndex];
        error.entity            = entity;
        error.code              = code;
        error.category          = 11;
        error.severity          = 22;
        SafeCopyTo(error.msg, message);
        test.errorIndices[test.numErrors] = static_cast<unsigned char>(errorIndex);
        test.numErrors += 1;
        response.numErrors = static_cast<unsigned char>(std::max<unsigned int>(response.numErrors, errorIndex + 1));

        return error;
    }

    static dcgmDiagInfo_v1 &AddInfo(dcgmDiagResponse_v12 &response,
                                    dcgmDiagTestRun_v2 &test,
                                    unsigned int infoIndex,
                                    dcgmGroupEntityPair_t entity,
                                    char const *message)
    {
        REQUIRE(infoIndex < std::size(response.info));
        REQUIRE(test.numInfo < std::size(test.infoIndices));

        dcgmDiagInfo_v1 &info = response.info[infoIndex];
        info.entity           = entity;
        SafeCopyTo(info.msg, message);
        test.infoIndices[test.numInfo] = static_cast<unsigned char>(infoIndex);
        test.numInfo += 1;
        response.numInfo = static_cast<unsigned char>(std::max<unsigned int>(response.numInfo, infoIndex + 1));

        return info;
    }

    static dcgmDiagEntity_v1 &AddEntity(dcgmDiagResponse_v12 &response,
                                        unsigned int entityIndex,
                                        dcgmGroupEntityPair_t entity,
                                        char const *skuDeviceId = "",
                                        char const *serialNum   = DCGM_STR_BLANK)
    {
        REQUIRE(entityIndex < std::size(response.entities));

        dcgmDiagEntity_v1 &diagEntity = response.entities[entityIndex];
        diagEntity.entity             = entity;
        SafeCopyTo(diagEntity.skuDeviceId, skuDeviceId);
        SafeCopyTo(diagEntity.serialNum, serialNum);
        response.numEntities
            = static_cast<unsigned short>(std::max<unsigned int>(response.numEntities, entityIndex + 1));

        return diagEntity;
    }

    DcgmNs::MockDcgmOps mockDcgmOps;
    DcgmNs::DcgmOpsAnyRef dcgmOps { mockDcgmOps };
};

} // namespace

TEST_CASE("Diag file helpers")
{
    SECTION("filesize reports existing file size")
    {
        auto tempFile = TempFile::Random("123456789");

        REQUIRE(filesize(tempFile.Path().string()) == static_cast<std::ifstream::pos_type>(9));
    }

    SECTION("filesize reports empty file size")
    {
        auto tempFile = TempFile::Random("");

        REQUIRE(filesize(tempFile.Path().string()) == static_cast<std::ifstream::pos_type>(0));
    }

    SECTION("filesize reports failure for missing file")
    {
        auto tempDir    = TempDir::Random("dcgmi-diagtests-missing-");
        auto const path = tempDir.Path() / "missing";
        REQUIRE_FALSE(std::filesystem::exists(path));

        REQUIRE(filesize(path.string()) == static_cast<std::ifstream::pos_type>(-1));
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag construction and setters")
{
    SECTION("Constructor initializes basic state")
    {
        TestDiag diag(3, "test-host", dcgmOps);

        REQUIRE(diag.m_iterations == 3);
        REQUIRE(diag.m_hostname == "test-host");
        REQUIRE(diag.m_jsonOutput == false);
        REQUIRE(diag.m_embeddedHostEngine == false);
        REQUIRE(diag.m_drd.version == 0);
        REQUIRE(diag.m_drd.flags == 0);
        REQUIRE(diag.m_drd.groupId == 0);
    }

    SECTION("Destructor handles default state")
    {
        REQUIRE_NOTHROW([this]() {
            TestDiag diag(1, "localhost", dcgmOps);
        }());
    }

    SECTION("setDcgmRunDiag copies the full run configuration")
    {
        dcgmRunDiag_v12 drd {};
        drd.version = dcgmRunDiag_version12;
        drd.flags   = DCGM_RUN_FLAGS_VERBOSE;
        drd.groupId = 42;
        SafeCopyTo(drd.entityIds, "0,1");
        SafeCopyTo(drd.fakeGpuList, "2,3");
        SafeCopyTo(drd.testNames[0], "memory");
        SafeCopyTo(drd.testParms[0], "memory.test_duration=30");

        TestDiag diag(1, "localhost", dcgmOps);
        diag.setDcgmRunDiag(&drd);

        REQUIRE(diag.m_drd.version == dcgmRunDiag_version12);
        REQUIRE(diag.m_drd.flags == DCGM_RUN_FLAGS_VERBOSE);
        REQUIRE(diag.m_drd.groupId == 42);
        REQUIRE(std::string(diag.m_drd.entityIds) == "0,1");
        REQUIRE(std::string(diag.m_drd.fakeGpuList) == "2,3");
        REQUIRE(std::string(diag.m_drd.testNames[0]) == "memory");
        REQUIRE(std::string(diag.m_drd.testParms[0]) == "memory.test_duration=30");

        drd.flags = 0;
        SafeCopyTo(drd.entityIds, "changed");
        REQUIRE(diag.m_drd.flags == DCGM_RUN_FLAGS_VERBOSE);
        REQUIRE(std::string(diag.m_drd.entityIds) == "0,1");
    }

    SECTION("setJsonOutput and SetEmbeddedHostEngine update flags")
    {
        TestDiag diag(1, "localhost", dcgmOps);

        diag.setJsonOutput(true);
        diag.SetEmbeddedHostEngine(true);
        REQUIRE(diag.m_jsonOutput == true);
        REQUIRE(diag.m_embeddedHostEngine == true);

        diag.setJsonOutput(false);
        diag.SetEmbeddedHostEngine(false);
        REQUIRE(diag.m_jsonOutput == false);
        REQUIRE(diag.m_embeddedHostEngine == false);
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::HelperDisplayDiagResult")
{
    TestDiag diag(1, "localhost", dcgmOps);

    REQUIRE(diag.HelperDisplayDiagResult(DCGM_DIAG_RESULT_PASS) == "Pass");
    REQUIRE(diag.HelperDisplayDiagResult(DCGM_DIAG_RESULT_SKIP) == "Skip");
    REQUIRE(diag.HelperDisplayDiagResult(DCGM_DIAG_RESULT_WARN) == "Fail");
    REQUIRE(diag.HelperDisplayDiagResultWarn(DCGM_DIAG_RESULT_WARN) == "Warn");
    REQUIRE(diag.HelperDisplayDiagResult(DCGM_DIAG_RESULT_FAIL) == "Fail");
    REQUIRE(diag.HelperDisplayDiagResult(DCGM_DIAG_RESULT_NOT_RUN) == "Not Run");
    REQUIRE(diag.HelperDisplayDiagResult(static_cast<dcgmDiagResult_t>(99)) == "");
}

TEST_CASE_METHOD(DiagTestFixture, "Diag JSON helper building blocks")
{
    TestDiag diag(1, "localhost", dcgmOps);

    SECTION("HelperJsonAddTest adds an entry at the requested index")
    {
        Json::Value category;
        Json::Value testEntry;
        testEntry[NVVS_TEST_NAME] = "memory";

        diag.HelperJsonAddTest(category, 2, testEntry);

        REQUIRE(category[NVVS_TESTS].size() == 3);
        REQUIRE(category[NVVS_TESTS][2][NVVS_TEST_NAME].asString() == "memory");
    }

    SECTION("HelperJsonAddCategory skips empty categories")
    {
        Json::Value output;
        Json::Value category;

        diag.HelperJsonAddCategory(output, category);

        REQUIRE(!output.isMember(NVVS_NAME));
    }

    SECTION("HelperJsonAddCategory appends populated categories")
    {
        Json::Value output;
        Json::Value category;
        category[NVVS_HEADER] = PLUGIN_CATEGORY_HW;

        diag.HelperJsonAddCategory(output, category);

        REQUIRE(output[NVVS_NAME][NVVS_HEADERS].size() == 1);
        REQUIRE(output[NVVS_NAME][NVVS_HEADERS][0][NVVS_HEADER].asString() == PLUGIN_CATEGORY_HW);
    }

    SECTION("HelperJsonAddMetadata emits versions only when present")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        SafeCopyTo(response.dcgmVersion, "4.2.0");
        SafeCopyTo(response.driverVersion, "555.44");

        dcgmDiagTestRun_v2 &gpuEud = AddTest(response, 0, EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        gpuEud.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(gpuEud.auxData.data, "{\"version\":\"gpu-test\",\"eudPackageVersion\":\"gpu-package\"}");

        dcgmDiagTestRun_v2 &cpuEud = AddTest(response, 1, CPU_EUD_TEST_NAME, 0, DCGM_DIAG_RESULT_PASS);
        cpuEud.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(cpuEud.auxData.data, "{\"version\":\"cpu-test\",\"eudPackageVersion\":\"cpu-package\"}");

        dcgmDiagTestRun_v2 &cpuSdc = AddTest(response, 2, CPU_SDC_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        cpuSdc.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(cpuSdc.auxData.data, "{\"version\":\"sdc-test\"}");

        Json::Value output;
        diag.HelperJsonAddMetadata(output, response);

        REQUIRE(output[NVVS_METADATA][NVVS_VERSION_STR].asString() == "4.2.0");
        REQUIRE(output[NVVS_METADATA][NVVS_DRIVER_VERSION].asString() == "555.44");
        REQUIRE(output[NVVS_METADATA]["EUD Test Version"].asString() == "gpu-test");
        REQUIRE(output[NVVS_METADATA]["EUD Package Version"].asString() == "gpu-package");
        REQUIRE(output[NVVS_METADATA]["CPU EUD Test Version"].asString() == "cpu-test");
        REQUIRE(output[NVVS_METADATA]["CPU EUD Package Version"].asString() == "cpu-package");
        REQUIRE(output[NVVS_METADATA]["CPU SDC Binary Version"].asString() == "sdc-test");
    }

    SECTION("HelperJsonAddMetadata leaves metadata absent when no fields are present")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        Json::Value output;

        diag.HelperJsonAddMetadata(output, response);

        REQUIRE(!output.isMember(NVVS_METADATA));
    }

    SECTION("HelperJsonAddTestSummary includes all test warnings")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_WARN);
        AddError(response, test, 0, { DCGM_FE_NONE, 0 }, "global warning");
        AddError(response, test, 1, { DCGM_FE_GPU, 0 }, "gpu warning");
        AddInfo(response, test, 0, { DCGM_FE_NONE, 0 }, "global info");
        AddInfo(response, test, 1, { DCGM_FE_NONE, 0 }, "Test runtime: 1.234 seconds");

        Json::Value category;
        diag.HelperJsonAddTestSummary(category, 0, test, response);

        Json::Value const &summary = category[NVVS_TESTS][0][NVVS_TEST_SUMMARY];
        REQUIRE(summary[NVVS_STATUS].asString() == "Fail");
        REQUIRE(summary[NVVS_WARNINGS].size() == 2);
        REQUIRE(summary[NVVS_WARNINGS][0][NVVS_WARNING].asString() == "global warning");
        REQUIRE(summary[NVVS_WARNINGS][1][NVVS_WARNING].asString() == "gpu warning");
        REQUIRE(summary[NVVS_INFO].size() == 2);
        REQUIRE(summary[NVVS_INFO][0].asString() == "global info");
        REQUIRE(summary[NVVS_INFO][1].asString() == "Test runtime: 1.234 seconds");
        REQUIRE_FALSE(summary.isMember(NVVS_ENTITY_GRP_ID));
    }

    SECTION("HelperJsonAddTestSummary skips NOT_RUN tests")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_NOT_RUN);
        Json::Value category;

        diag.HelperJsonAddTestSummary(category, 0, test, response);

        REQUIRE(!category[NVVS_TESTS][0].isMember(NVVS_TEST_SUMMARY));
    }
}

SCENARIO_METHOD(DiagTestFixture, "Diag::GetFailureResult")
{
    mockDcgmOps.SetErrorPriorityByCode(DCGM_FR_VOLATILE_DBE_DETECTED, DCGM_ERROR_ISOLATE);
    mockDcgmOps.SetErrorPriorityByCode(95, DCGM_ERROR_ISOLATE);
    TestDiag d(1, "localhost", dcgmOps);

    SECTION("Diag::GetFailureResult")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        // Initialized to all zeros won't pass as no test references Software

        CHECK(d.GetFailureResult(response) == DCGM_ST_NO_DATA);

        // Now the test is specified with 0 errors and will pass
        SafeCopyTo(response.tests[0].name, static_cast<char const *>(SW_PLUGIN_NAME));
        response.numTests += 1;
        response.numResults += 1;
        response.results[0] = { { DCGM_FE_GPU, 0 }, DCGM_DIAG_RESULT_PASS, 0 };
        CHECK(d.GetFailureResult(response) == DCGM_ST_OK);

        // Populate w/some non-ISOLATE errors
        response.numErrors = 5;
        for (unsigned int i = 0; i < response.numErrors; i++)
        {
            response.errors[i].code           = DCGM_FR_VOLATILE_SBE_DETECTED;
            response.errors[i].entity         = { DCGM_FE_GPU, 0 };
            response.tests[0].errorIndices[i] = i;
            response.tests[0].numErrors += 1;
        }

        CHECK(d.GetFailureResult(response) == DCGM_ST_NVVS_ERROR);

        // Ensure subsequent errors will return the worst failure
        SafeCopyTo(response.tests[1].name, static_cast<char const *>(SW_PLUGIN_NAME));
        response.numTests += 1;

        response.errors[response.numErrors].code       = DCGM_FR_VOLATILE_SBE_DETECTED;
        response.errors[response.numErrors].entity     = { DCGM_FE_GPU, 0 };
        response.errors[response.numErrors + 1].code   = DCGM_FR_VOLATILE_DBE_DETECTED;
        response.errors[response.numErrors + 1].entity = { DCGM_FE_GPU, 0 };
        response.tests[1].errorIndices[0]              = response.numErrors;
        response.tests[1].errorIndices[1]              = response.numErrors + 1;
        response.numErrors += 2;
        response.tests[1].numErrors += 2;

        CHECK(d.GetFailureResult(response) == DCGM_ST_NVVS_ISOLATE_ERROR);

        // Ensure invalid responses are not referenced (the ISOLATE error will be skipped)
        response.tests[1].errorIndices[1] = DCGM_DIAG_RESPONSE_ERRORS_MAX;
        CHECK(d.GetFailureResult(response) == DCGM_ST_NVVS_ERROR);

        // Ensure invalid responses are not referenced (the ISOLATE error will be skipped)
        response.tests[1].errorIndices[1] = response.tests[1].numErrors;
        CHECK(d.GetFailureResult(response) == DCGM_ST_NVVS_ERROR);

        // Test errors with DCGM_FE_NONE entity
        // Reset errors
        response.numErrors          = 0;
        response.tests[0].numErrors = 0;
        response.tests[1].numErrors = 0;

        // Add an error with DCGM_FE_NONE entity but code == 0
        response.errors[0].code           = 0;
        response.errors[0].entity         = { DCGM_FE_NONE, 0 };
        response.tests[0].errorIndices[0] = 0;
        response.numErrors += 1;
        response.tests[0].numErrors += 1;

        // Code == 0 with DCGM_FE_NONE entity - default
        CHECK(d.GetFailureResult(response) == DCGM_ST_OK);

        // Add an error with DCGM_FE_NONE entity and non-zero error code
        response.errors[1].code           = 1;
        response.errors[1].entity         = { DCGM_FE_NONE, 0 };
        response.tests[0].errorIndices[1] = 1;
        response.numErrors += 1;
        response.tests[0].numErrors += 1;

        // DCGM_FE_NONE entity with non-zero error code - Unknown device type with test failure
        CHECK(d.GetFailureResult(response) == DCGM_ST_NVVS_ERROR);

        // DCGM_FE_NONE entity and ISOLATE error code - Unknown device type with test failure
        response.errors[2].code           = 95;
        response.errors[2].entity         = { DCGM_FE_NONE, 0 };
        response.tests[0].errorIndices[2] = 2;
        response.numErrors += 1;
        response.tests[0].numErrors += 1;

        // Should return ISOLATE error
        CHECK(d.GetFailureResult(response) == DCGM_ST_NVVS_ISOLATE_ERROR);
    }

    SECTION("NIC EUD succeeds without DCGM entity results")
    {
        auto responseUptr = MakeDiagResponse();
        auto &response    = *responseUptr;
        auto const result = GENERATE(DCGM_DIAG_RESULT_PASS, DCGM_DIAG_RESULT_SKIP);
        CAPTURE(result);
        auto &test           = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, result);
        test.auxData.version = dcgmDiagTestAuxData_version;
        if (result == DCGM_DIAG_RESULT_PASS)
        {
            SafeCopyTo(
                test.auxData.data,
                R"({"result":"PASS","deviceResultsTruncated":false,"devices":[{"PciBusIds":["0000:98:00.0"],"result":"PASS"}]})");
        }
        else
        {
            SafeCopyTo(test.auxData.data, R"({"result":"SKIP","deviceResultsTruncated":false,"devices":[]})");
        }

        CHECK(d.GetFailureResult(response) == DCGM_ST_OK);

        SECTION("Reported failures still take precedence")
        {
            auto const errorCode = GENERATE(DCGM_FR_VOLATILE_SBE_DETECTED, DCGM_FR_VOLATILE_DBE_DETECTED);
            CAPTURE(errorCode);
            AddError(response, test, 0, { DCGM_FE_NONE, 0 }, "NIC EUD failed", errorCode);
            CHECK(d.GetFailureResult(response)
                  == (errorCode == DCGM_FR_VOLATILE_DBE_DETECTED ? DCGM_ST_NVVS_ISOLATE_ERROR : DCGM_ST_NVVS_ERROR));
        }

        SECTION("Auxiliary data for other tests does not replace entity results")
        {
            SafeCopyTo(test.name, SW_PLUGIN_NAME);
            CHECK(d.GetFailureResult(response) == DCGM_ST_NO_DATA);
        }

        SECTION("Tests that did not run still have no data")
        {
            test.result = DCGM_DIAG_RESULT_NOT_RUN;
            CHECK(d.GetFailureResult(response) == DCGM_ST_NO_DATA);
        }
    }

    SECTION("NIC EUD without a valid auxiliary outcome still has no data")
    {
        auto responseUptr    = MakeDiagResponse();
        auto &response       = *responseUptr;
        auto &test           = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        test.auxData.version = dcgmDiagTestAuxData_version;
        auto const auxData   = GENERATE("",
                                        "{",
                                        "[]",
                                        "{}",
                                        R"({"result":0})",
                                        R"({"result":"UNKNOWN"})",
                                        R"({"result":"FAIL"})",
                                        R"({"result":"SKIP"})");
        CAPTURE(auxData);
        SafeCopyTo(test.auxData.data, auxData);

        CHECK(d.GetFailureResult(response) == DCGM_ST_NO_DATA);
    }

    SECTION("NIC EUD auxiliary data requires a supported version and null termination")
    {
        auto responseUptr = MakeDiagResponse();
        auto &response    = *responseUptr;
        auto &test        = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        SafeCopyTo(test.auxData.data, R"({"result":"PASS"})");
        CHECK(d.GetFailureResult(response) == DCGM_ST_NO_DATA);

        test.auxData.version = dcgmDiagTestAuxData_version;
        std::fill(std::begin(test.auxData.data), std::end(test.auxData.data), ' ');
        CHECK(d.GetFailureResult(response) == DCGM_ST_NO_DATA);
    }

    SECTION("Diag::Sanitize")
    {
        CHECK(Sanitize("") == "");
        CHECK(Sanitize(" ") == "");
        CHECK(Sanitize("  ") == "");
        CHECK(Sanitize(" \n\t\r\v\f ") == "");

        CHECK(Sanitize("***") == "");
        CHECK(Sanitize(" *** ") == "");
        CHECK(Sanitize("   ***   ") == "");
        CHECK(Sanitize("*** ") == "");
        CHECK(Sanitize("***  ") == "");

        CHECK(Sanitize("*****") == "**");
        CHECK(Sanitize("****") == "*");
        CHECK(Sanitize("**") == "**");

        CHECK(Sanitize("A") == "A");
        CHECK(Sanitize(" A") == "A");
        CHECK(Sanitize("  A") == "A");
        CHECK(Sanitize("A ") == "A");
        CHECK(Sanitize("A  ") == "A");

        CHECK(Sanitize("Some      garbage     ") == "Some      garbage");
        CHECK(Sanitize("Houdini***") == "");
        CHECK(Sanitize("Remove***     Before flight     ") == "Before flight");
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::HelperJsonBuildOutput")
{
    SECTION("Default Output")
    {
        auto responseUptr                    = MakeDiagResponse();
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());

        TestDiag d(1, "localhost", dcgmOps);
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        REQUIRE(!output.isMember(NVVS_NAME));
        REQUIRE(!output.isMember(NVVS_METADATA));
    }

    SECTION("Has EUD, CPU EUD and CPU SDC version")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            SafeCopyTo(response.tests[0].name, "cpu_eud");
            response.tests[0].auxData.version = dcgmDiagTestAuxData_version;
            SafeCopyTo(response.tests[0].auxData.data, "{\"version\": \"cpu_eud_version\"}");
            response.numTests += 1;

            SafeCopyTo(response.tests[1].name, "eud");
            response.tests[1].auxData.version = dcgmDiagTestAuxData_version;
            SafeCopyTo(response.tests[1].auxData.data, "{\"version\": \"eud_version\"}");
            response.numTests += 1;

            SafeCopyTo(response.tests[2].name, "cpu_sdc");
            response.tests[2].auxData.version = dcgmDiagTestAuxData_version;
            SafeCopyTo(response.tests[2].auxData.data, "{\"version\": \"sdc_version\"}");
            response.numTests += 1;
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);

        REQUIRE(output.isMember(NVVS_METADATA));
        REQUIRE(output[NVVS_METADATA].isMember("EUD Test Version"));
        REQUIRE(output[NVVS_METADATA]["EUD Test Version"].asString() == "eud_version");
        REQUIRE(output[NVVS_METADATA].isMember("CPU EUD Test Version"));
        REQUIRE(output[NVVS_METADATA]["CPU EUD Test Version"].asString() == "cpu_eud_version");
        REQUIRE(output[NVVS_METADATA].isMember("CPU SDC Binary Version"));
        REQUIRE(output[NVVS_METADATA]["CPU SDC Binary Version"].asString() == "sdc_version");
    }

    SECTION("No EUD versions")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            SafeCopyTo(response.tests[0].name, "cpu_eud");
            response.numTests += 1;
            SafeCopyTo(response.tests[1].name, "eud");
            response.numTests += 1;

            SafeCopyTo(response.dcgmVersion, "4.0.0");
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        REQUIRE(output.isMember(NVVS_METADATA));
        REQUIRE(!output[NVVS_METADATA].isMember("EUD Test Version"));
        REQUIRE(!output[NVVS_METADATA].isMember("CPU EUD Test Version"));
    }

    SECTION("Has DCGM version")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());
            SafeCopyTo(response.dcgmVersion, "4.0.0");
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        REQUIRE(output.isMember(NVVS_METADATA));
        REQUIRE(output[NVVS_METADATA].isMember(NVVS_VERSION_STR));
        REQUIRE(output[NVVS_METADATA][NVVS_VERSION_STR] == "4.0.0");
        REQUIRE(!output[NVVS_METADATA].isMember(NVVS_DRIVER_VERSION));
    }

    SECTION("Has driver version")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());
            SafeCopyTo(response.driverVersion, "545.29.06");
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        REQUIRE(output.isMember(NVVS_METADATA));
        REQUIRE(output[NVVS_METADATA].isMember(NVVS_DRIVER_VERSION));
        REQUIRE(output[NVVS_METADATA][NVVS_DRIVER_VERSION] == "545.29.06");
        REQUIRE(!output[NVVS_METADATA].isMember(NVVS_VERSION_STR));
    }

    SECTION("No driver version")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());
            SafeCopyTo(response.dcgmVersion, "4.2.0");
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        REQUIRE(output.isMember(NVVS_METADATA));
        REQUIRE(!output[NVVS_METADATA].isMember(NVVS_DRIVER_VERSION));
    }

    SECTION("Malformed EUD aux data is ignored")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            SafeCopyTo(response.tests[0].name, "eud");
            response.tests[0].auxData.version = dcgmDiagTestAuxData_version;
            SafeCopyTo(response.tests[0].auxData.data, "{invalid json");
            response.numTests += 1;

            SafeCopyTo(response.tests[1].name, "cpu_eud");
            response.tests[1].auxData.version = dcgmDiagTestAuxData_version - 1;
            SafeCopyTo(response.tests[1].auxData.data, "{\"version\": \"ignored\"}");
            response.numTests += 1;
        }

        TestDiag d(1, "localhost", dcgmOps);
        Json::Value output;

        d.HelperJsonBuildOutput(output, *responseUptr);

        REQUIRE(!output.isMember(NVVS_METADATA));
    }

    SECTION("NIC EUD data uses standard metadata and result fields")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_FAIL);
        test.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(
            test.auxData.data,
            R"({"result":"FAIL","deviceResultsTruncated":false,"version":"nic-test","eudPackageVersion":"nic-package","devices":[{"PciBusIds":["0000:98:00.0","0000:98:00.1"],"result":"FAIL","errors":[{"code":95,"message":"NIC test failed"}],"info":["NIC detail"]}]})");
        AddEntityResult(response, test, 0, { DCGM_FE_CONNECTX, 42 }, DCGM_DIAG_RESULT_PASS);

        TestDiag diag(1, "localhost", dcgmOps);
        Json::Value output;
        diag.HelperJsonBuildOutput(output, response);

        Json::Value const &testEntry = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0];
        REQUIRE(testEntry[NVVS_TEST_NAME].asString() == NIC_EUD_PLUGIN_NAME);
        CHECK_FALSE(testEntry.isMember(NVVS_AUX_DATA));
        REQUIRE(testEntry[NVVS_RESULTS].size() == 2);
        CHECK(testEntry[NVVS_RESULTS][0][NVVS_ENTITY_GRP_ID].asUInt() == DCGM_FE_CONNECTX);
        CHECK(testEntry[NVVS_RESULTS][0][NVVS_ENTITY_ID].asUInt() == 42);
        CHECK(testEntry[NVVS_RESULTS][0][NVVS_STATUS].asString() == "Pass");
        Json::Value const &nicOnlyResult = testEntry[NVVS_RESULTS][1];
        CHECK_FALSE(nicOnlyResult.isMember(NVVS_ENTITY_GRP_ID));
        CHECK_FALSE(nicOnlyResult.isMember(NVVS_ENTITY_ID));
        CHECK(nicOnlyResult[NVVS_PCI_BUS_IDS][0].asString() == "0000:98:00.0");
        CHECK(nicOnlyResult[NVVS_PCI_BUS_IDS][1].asString() == "0000:98:00.1");
        CHECK(nicOnlyResult[NVVS_STATUS].asString() == "Fail");
        REQUIRE(nicOnlyResult[NVVS_WARNINGS].size() == 1);
        CHECK(nicOnlyResult[NVVS_WARNINGS][0][NVVS_WARNING].asString() == "NIC test failed");
        CHECK(nicOnlyResult[NVVS_WARNINGS][0][NVVS_ERROR_ID].asUInt() == DCGM_FR_EUD_TEST_FAILED);
        CHECK(nicOnlyResult[NVVS_WARNINGS][0][NVVS_ERROR_CATEGORY].asUInt() == DCGM_FR_EC_SOFTWARE_EUD);
        CHECK(nicOnlyResult[NVVS_WARNINGS][0][NVVS_ERROR_SEVERITY].asUInt() == DCGM_ERROR_ISOLATE);
        REQUIRE(nicOnlyResult[NVVS_INFO].size() == 1);
        CHECK(nicOnlyResult[NVVS_INFO][0].asString() == "NIC detail");
        CHECK(output[NVVS_METADATA]["NIC EUD Test Version"].asString() == "nic-test");
        CHECK(output[NVVS_METADATA]["NIC EUD Package Version"].asString() == "nic-package");
    }

    SECTION("Address-less NIC EUD data is preserved in the test summary")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_FAIL);
        test.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(
            test.auxData.data,
            R"({"result":"FAIL","deviceResultsTruncated":false,"devices":[{"device_type":"nic","PciBusIds":[],"result":"FAIL","errors":[{"code":95,"message":"Anonymous NIC failed"}],"info":["Anonymous NIC detail"]}]})");

        TestDiag diag(1, "localhost", dcgmOps);
        Json::Value output;
        diag.HelperJsonBuildOutput(output, response);

        Json::Value const &testEntry = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0];
        CHECK_FALSE(testEntry.isMember(NVVS_AUX_DATA));
        REQUIRE(testEntry[NVVS_RESULTS].isArray());
        CHECK(testEntry[NVVS_RESULTS].empty());

        Json::Value const &testSummary = testEntry[NVVS_TEST_SUMMARY];
        CHECK(testSummary[NVVS_STATUS].asString() == "Fail");
        REQUIRE(testSummary[NVVS_WARNINGS].size() == 1);
        CHECK(testSummary[NVVS_WARNINGS][0][NVVS_WARNING].asString() == "Unknown NIC: Anonymous NIC failed");
        CHECK(testSummary[NVVS_WARNINGS][0][NVVS_ERROR_ID].asUInt() == DCGM_FR_EUD_TEST_FAILED);
        CHECK(testSummary[NVVS_WARNINGS][0][NVVS_ERROR_CATEGORY].asUInt() == DCGM_FR_EC_SOFTWARE_EUD);
        CHECK(testSummary[NVVS_WARNINGS][0][NVVS_ERROR_SEVERITY].asUInt() == DCGM_ERROR_ISOLATE);
        REQUIRE(testSummary[NVVS_INFO].size() == 2);
        CHECK(testSummary[NVVS_INFO][0].asString() == "Unknown NIC: Fail");
        CHECK(testSummary[NVVS_INFO][1].asString() == "Unknown NIC: Anonymous NIC detail");
    }

    SECTION("NIC EUD JSON output preserves the device type")
    {
        auto const [deviceType, displayType]
            = GENERATE(table<std::string, std::string>({ { "nic", "NIC" },
                                                         { "NiC", "NIC" },
                                                         { "NIC", "NIC" },
                                                         { "dpu", "DPU" },
                                                         { "DpU", "DPU" },
                                                         { "DPU", "DPU" },
                                                         { "customDevice", "customDevice" },
                                                         { "other type", "other type" },
                                                         { "", "Unknown device" },
                                                         { "  ", "Unknown device" },
                                                         { "unknown", "Unknown device" } }));
        CAPTURE(deviceType);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_FAIL);
        test.auxData.version     = dcgmDiagTestAuxData_version;
        std::string const aux    = fmt::format(
            R"({{"result":"FAIL","deviceResultsTruncated":false,"devices":[{{"device_type":"{0}","PciBusIds":["0000:98:00.0"],"result":"PASS"}},{{"device_type":"{0}","PciBusIds":[],"result":"FAIL","errors":[{{"code":95,"message":"Device failed"}}],"info":["Device detail"]}}]}})",
            deviceType);
        SafeCopyTo(test.auxData.data, aux.c_str());

        TestDiag diag(1, "localhost", dcgmOps);
        Json::Value output;
        diag.HelperJsonBuildOutput(output, response);

        Json::Value const &testEntry = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0];
        REQUIRE(testEntry[NVVS_RESULTS].size() == 1);
        std::string const expectedType
            = deviceType.find_first_not_of(' ') == std::string::npos ? "unknown" : deviceType;
        std::string const anonymousName
            = displayType == "Unknown device" ? displayType : fmt::format("Unknown {}", displayType);
        CHECK(testEntry[NVVS_RESULTS][0]["device_type"].asString() == expectedType);
        Json::Value const &summary = testEntry[NVVS_TEST_SUMMARY];
        CHECK(summary[NVVS_INFO][0].asString() == fmt::format("{}: Fail", anonymousName));
        CHECK(summary[NVVS_INFO][1].asString() == fmt::format("{}: Device detail", anonymousName));
        CHECK(summary[NVVS_WARNINGS][0][NVVS_WARNING].asString() == fmt::format("{}: Device failed", anonymousName));
    }

    SECTION("NIC EUD truncation is reported in the standard test summary")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        test.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(test.auxData.data, R"({"result":"PASS","deviceResultsTruncated":true})");

        TestDiag diag(1, "localhost", dcgmOps);
        Json::Value output;
        diag.HelperJsonBuildOutput(output, response);

        Json::Value const &testEntry = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0];
        CHECK_FALSE(testEntry.isMember(NVVS_AUX_DATA));
        REQUIRE(testEntry[NVVS_TEST_SUMMARY][NVVS_INFO].size() == 1);
        CHECK(testEntry[NVVS_TEST_SUMMARY][NVVS_INFO][0].asString()
              == "NIC EUD device results were truncated to fit the diagnostic response.");
    }

    SECTION("NIC EUD truncation is not reported when the test itself was not run")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_NOT_RUN);
        test.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(test.auxData.data, R"({"result":"PASS","deviceResultsTruncated":true})");

        TestDiag diag(1, "localhost", dcgmOps);
        Json::Value output;
        diag.HelperJsonBuildOutput(output, response);

        Json::Value const &testEntry = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0];
        CHECK_FALSE(testEntry.isMember(NVVS_AUX_DATA));
        CHECK_FALSE(testEntry.isMember(NVVS_TEST_SUMMARY));
    }

    SECTION("Aux data is not emitted for NIC EUD or other tests")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);

        dcgmDiagTestRun_v2 &nicEud = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        nicEud.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(nicEud.auxData.data, R"({"result":"PASS","deviceResultsTruncated":false})");

        dcgmDiagTestRun_v2 &memory = AddTest(response, 1, "memory", 0, DCGM_DIAG_RESULT_PASS);
        memory.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(memory.auxData.data, R"({"result":"PASS"})");

        TestDiag diag(1, "localhost", dcgmOps);
        Json::Value output;
        diag.HelperJsonBuildOutput(output, response);

        Json::Value const &tests = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS];
        REQUIRE(tests.size() == 2);
        CHECK_FALSE(tests[0].isMember(NVVS_AUX_DATA));
        CHECK_FALSE(tests[1].isMember(NVVS_AUX_DATA));
    }

    SECTION("Package versions are emitted independently of test versions")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            SafeCopyTo(response.tests[0].name, "eud");
            response.tests[0].auxData.version = dcgmDiagTestAuxData_version;
            SafeCopyTo(response.tests[0].auxData.data, "{\"eudPackageVersion\": \"gpu-package\"}");
            response.numTests += 1;

            SafeCopyTo(response.tests[1].name, "cpu_eud");
            response.tests[1].auxData.version = dcgmDiagTestAuxData_version;
            SafeCopyTo(response.tests[1].auxData.data, "{\"eudPackageVersion\": \"cpu-package\"}");
            response.numTests += 1;
        }

        TestDiag d(1, "localhost", dcgmOps);
        Json::Value output;

        d.HelperJsonBuildOutput(output, *responseUptr);

        REQUIRE(output.isMember(NVVS_METADATA));
        REQUIRE(output[NVVS_METADATA]["EUD Package Version"].asString() == "gpu-package");
        REQUIRE(output[NVVS_METADATA]["CPU EUD Package Version"].asString() == "cpu-package");
        REQUIRE(!output[NVVS_METADATA].isMember("EUD Test Version"));
        REQUIRE(!output[NVVS_METADATA].isMember("CPU EUD Test Version"));
    }

    // DCGM-4396: JSON output: multiple 'null' entity groups in output
    SECTION("Non-first Entity Group")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            response.entities[0]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_CPU, 0 }, .serialNum = "", .skuDeviceId = "" });
            response.entities[1]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_CPU, 1 }, .serialNum = "", .skuDeviceId = "" });
            response.numEntities = 2;
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        CHECK(output.isMember(NVVS_ENTITY_GROUPS));

        CHECK(output[NVVS_ENTITY_GROUPS].size() == 1);
        CHECK(output[NVVS_ENTITY_GROUPS][0].isMember(NVVS_ENTITY_GRP_ID));
        CHECK(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITY_GRP_ID] == static_cast<Json::Value::UInt>(DCGM_FE_CPU));
        CHECK(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITIES].size() == 2);
    }

    // DCGM-4396: JSON output: multiple 'null' entity groups in output
    SECTION("Non-adjacent entity groups")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            response.entities[0]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_GPU, 0 }, .serialNum = "", .skuDeviceId = "" });
            response.entities[1]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_SWITCH, 0 }, .serialNum = "", .skuDeviceId = "" });
            response.numEntities = 2;
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        CHECK(output.isMember(NVVS_ENTITY_GROUPS));

        CHECK(output[NVVS_ENTITY_GROUPS].size() == 2);

        CHECK(output[NVVS_ENTITY_GROUPS][0].isMember(NVVS_ENTITY_GRP_ID));
        CHECK(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITY_GRP_ID] == static_cast<Json::Value::UInt>(DCGM_FE_GPU));
        CHECK(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITIES].size() == 1);

        CHECK(output[NVVS_ENTITY_GROUPS][1].isMember(NVVS_ENTITY_GRP_ID));
        CHECK(output[NVVS_ENTITY_GROUPS][1][NVVS_ENTITY_GRP_ID] == static_cast<Json::Value::UInt>(DCGM_FE_SWITCH));
        CHECK(output[NVVS_ENTITY_GROUPS][1][NVVS_ENTITIES].size() == 1);
    }

    // DCGM-4396: JSON output: multiple 'null' entity groups in output
    SECTION("No entity groups in output when all entities are in group NONE")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            response.entities[0]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_NONE, 42 }, .serialNum = "", .skuDeviceId = "" });
            response.numEntities = 1;
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        CHECK(!output.isMember(NVVS_ENTITY_GROUPS));

        CHECK(output[NVVS_ENTITY_GROUPS].size() == 0);
    }

    // DCGM-4396: JSON output: multiple 'null' entity groups in output
    SECTION("Entities in group NONE excluded from output")
    {
        auto responseUptr = MakeDiagResponse();
        {
            dcgmDiagResponse_v12 &response = *(responseUptr.get());

            response.entities[0]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_NONE, 42 }, .serialNum = "", .skuDeviceId = "" });
            response.entities[1]
                = dcgmDiagEntity_v1({ .entity = { DCGM_FE_GPU, 0 }, .serialNum = "", .skuDeviceId = "" });
            response.numEntities = 2;
        }

        TestDiag d(1, "localhost", dcgmOps);
        dcgmDiagResponse_v12 const &response = *(responseUptr.get());
        Json::Value output;

        d.HelperJsonBuildOutput(output, response);
        CHECK(output.isMember(NVVS_ENTITY_GROUPS));

        CHECK(output[NVVS_ENTITY_GROUPS].size() == 1);
        CHECK(output[NVVS_ENTITY_GROUPS][0].isMember(NVVS_ENTITY_GRP_ID));
        CHECK(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITY_GRP_ID] == static_cast<Json::Value::UInt>(DCGM_FE_GPU));
        CHECK(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITIES].size() == 1);
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::InitializeDiagResponse")
{
    TestDiag diag(1, "localhost", dcgmOps);

    SECTION("Response is properly initialized")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());

        // Fill with garbage to ensure initialization works
        memset(&response, 0xFF, sizeof(response));

        diag.InitializeDiagResponse(response);

        // Verify version is set correctly
        REQUIRE(response.version == dcgmDiagResponse_version12);

        // Verify all counters are zeroed
        REQUIRE(response.numTests == 0);
        REQUIRE(response.numResults == 0);
        REQUIRE(response.numErrors == 0);
        REQUIRE(response.numInfo == 0);
        REQUIRE(response.numEntities == 0);
        REQUIRE(response.numCategories == 0);

        // Verify key string fields are empty
        REQUIRE(response.dcgmVersion[0] == '\0');
        REQUIRE(response.driverVersion[0] == '\0');
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::HelperJsonAddResult")
{
    TestDiag diag(1, "localhost", dcgmOps);
    auto responseUptr              = MakeDiagResponse();
    dcgmDiagResponse_v12 &response = *(responseUptr.get());
    dcgmDiagTestRun_v2 test        = {};
    dcgmDiagEntityResult_v1 result = {};
    Json::Value resultEntry;

    response.version            = dcgmDiagResponse_version12;
    result.entity.entityId      = 0;
    result.entity.entityGroupId = DCGM_FE_GPU;
    SafeCopyTo(test.name, "memory");

    SECTION("NOT_RUN result should not be added")
    {
        result.result = DCGM_DIAG_RESULT_NOT_RUN;

        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);

        REQUIRE(added == false);
        REQUIRE(resultEntry.empty());
    }

    SECTION("PASS result is added correctly")
    {
        result.result = DCGM_DIAG_RESULT_PASS;

        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);

        REQUIRE(added == true);
        REQUIRE_FALSE(resultEntry.empty());
        REQUIRE(resultEntry[NVVS_STATUS].asString() == "Pass");
    }

    SECTION("FAIL result with error is added correctly")
    {
        result.result        = DCGM_DIAG_RESULT_FAIL;
        test.errorIndices[0] = 0;
        test.numErrors       = 1;

        dcgmDiagError_v1 error = {};
        error.entity           = result.entity; // Must match result entity for includeAllErrors=false
        SafeCopyTo(error.msg, "GPU temperature exceeded threshold");
        error.code         = DCGM_FR_INTERNAL;
        response.errors[0] = error;
        response.numErrors = 1;

        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);

        REQUIRE(added == true);
        REQUIRE(resultEntry[NVVS_STATUS].asString() == "Fail");
        REQUIRE(resultEntry[NVVS_WARNINGS][0][NVVS_WARNING].asString().contains("GPU temperature"));
    }

    SECTION("Multiple errors - includeAllErrors flag behavior")
    {
        result.result        = DCGM_DIAG_RESULT_FAIL;
        test.errorIndices[0] = 0;
        test.errorIndices[1] = 1;
        test.numErrors       = 2;

        dcgmDiagError_v1 error1 = {}, error2 = {};
        error1.entity               = result.entity; // Matches result entity
        error2.entity.entityGroupId = DCGM_FE_GPU;
        error2.entity.entityId      = 1; // Different entity (GPU 1 vs GPU 0)
        SafeCopyTo(error1.msg, "First error message");
        SafeCopyTo(error2.msg, "Second error message");
        error1.code        = DCGM_FR_INTERNAL;
        error2.code        = DCGM_FR_INTERNAL;
        response.errors[0] = error1;
        response.errors[1] = error2;
        response.numErrors = 2;

        // Test with includeAllErrors=false: only errors matching result entity
        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);
        REQUIRE(added == true);
        REQUIRE(resultEntry[NVVS_WARNINGS].size() == 1);
        REQUIRE(resultEntry[NVVS_WARNINGS][0][NVVS_WARNING].asString().contains("First error"));

        // Test with includeAllErrors=true: all errors regardless of entity
        resultEntry.clear();
        added = diag.HelperJsonAddResult(response, test, result, resultEntry, true);
        REQUIRE(added == true);
        REQUIRE(resultEntry[NVVS_WARNINGS].size() == 2);
        REQUIRE(resultEntry[NVVS_WARNINGS][0][NVVS_WARNING].asString().contains("First error"));
        REQUIRE(resultEntry[NVVS_WARNINGS][1][NVVS_WARNING].asString().contains("Second error"));
    }

    SECTION("Result with info messages is added correctly")
    {
        result.result       = DCGM_DIAG_RESULT_PASS;
        test.infoIndices[0] = 0;
        test.numInfo        = 1;

        dcgmDiagInfo_v1 info = {};
        SafeCopyTo(info.msg, "Test completed successfully in 10 seconds");
        info.entity      = result.entity;
        response.info[0] = info;
        response.numInfo = 1;

        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);

        REQUIRE(added == true);
        REQUIRE(resultEntry[NVVS_INFO][0].asString().contains("10 seconds"));
    }

    SECTION("Entity-specific errors for detached GPUs")
    {
        result.result        = DCGM_DIAG_RESULT_FAIL;
        test.errorIndices[0] = 0;
        test.errorIndices[1] = 1;
        test.numErrors       = 2;

        // Error for GPU 0 (detached)
        dcgmDiagError_v1 error1     = {};
        error1.entity.entityGroupId = DCGM_FE_GPU;
        error1.entity.entityId      = 0;
        SafeCopyTo(error1.msg, "GPU 0 is detached.");
        error1.code = DCGM_FR_INTERNAL;

        // Error for GPU 1 (detached)
        dcgmDiagError_v1 error2     = {};
        error2.entity.entityGroupId = DCGM_FE_GPU;
        error2.entity.entityId      = 1;
        SafeCopyTo(error2.msg, "GPU 1 is detached.");
        error2.code = DCGM_FR_INTERNAL;

        response.errors[0] = error1;
        response.errors[1] = error2;
        response.numErrors = 2;

        // With includeAllErrors=true, both GPU warnings should appear (test summary case)
        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, true);
        REQUIRE(added == true);
        REQUIRE(resultEntry[NVVS_WARNINGS].size() == 2);
        REQUIRE(resultEntry[NVVS_WARNINGS][0][NVVS_WARNING].asString().contains("GPU 0 is detached"));
        REQUIRE(resultEntry[NVVS_WARNINGS][1][NVVS_WARNING].asString().contains("GPU 1 is detached"));
    }

    SECTION("Global summary omits entity fields and only includes matching global info")
    {
        result.result               = DCGM_DIAG_RESULT_WARN;
        result.entity.entityId      = 0;
        result.entity.entityGroupId = DCGM_FE_NONE;

        test.errorIndices[0] = 0;
        test.errorIndices[1] = 1;
        test.numErrors       = 2;
        test.infoIndices[0]  = 0;
        test.infoIndices[1]  = 1;
        test.numInfo         = 2;

        response.errors[0].entity = { DCGM_FE_NONE, 0 };
        SafeCopyTo(response.errors[0].msg, "Global warning");
        response.errors[0].code = DCGM_FR_INTERNAL;

        response.errors[1].entity = { DCGM_FE_GPU, 7 };
        SafeCopyTo(response.errors[1].msg, "GPU warning should be excluded");
        response.errors[1].code = DCGM_FR_INTERNAL;
        response.numErrors      = 2;

        response.info[0].entity = { DCGM_FE_NONE, 0 };
        SafeCopyTo(response.info[0].msg, "Global info");

        response.info[1].entity = { DCGM_FE_GPU, 7 };
        SafeCopyTo(response.info[1].msg, "GPU info should be excluded");
        response.numInfo = 2;

        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);

        REQUIRE(added == true);
        REQUIRE_FALSE(resultEntry.isMember(NVVS_ENTITY_GRP_ID));
        REQUIRE_FALSE(resultEntry.isMember(NVVS_ENTITY_GRP));
        REQUIRE_FALSE(resultEntry.isMember(NVVS_ENTITY_ID));
        REQUIRE(resultEntry[NVVS_STATUS].asString() == "Fail");
        REQUIRE(resultEntry[NVVS_WARNINGS].size() == 1);
        REQUIRE(resultEntry[NVVS_WARNINGS][0][NVVS_WARNING].asString() == "Global warning");
        REQUIRE(resultEntry[NVVS_INFO].size() == 1);
        REQUIRE(resultEntry[NVVS_INFO][0].asString() == "Global info");
    }

    SECTION("Out-of-range error and info indices are ignored")
    {
        result.result        = DCGM_DIAG_RESULT_PASS;
        test.errorIndices[0] = DCGM_DIAG_RESPONSE_ERRORS_MAX;
        test.numErrors       = 1;
        test.infoIndices[0]  = DCGM_DIAG_RESPONSE_INFO_MAX_V2;
        test.numInfo         = 1;

        bool added = diag.HelperJsonAddResult(response, test, result, resultEntry, false);

        REQUIRE(added == true);
        REQUIRE(resultEntry[NVVS_STATUS].asString() == "Pass");
        REQUIRE(!resultEntry.isMember(NVVS_WARNINGS));
        REQUIRE(!resultEntry.isMember(NVVS_INFO));
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::HelperJsonAddEntities")
{
    TestDiag diag(1, "localhost", dcgmOps);

    SECTION("Entity serials are only emitted when present")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        Json::Value output;

        response.entities[0].entity = { DCGM_FE_GPU, 0 };
        SafeCopyTo(response.entities[0].serialNum, "SER123");
        SafeCopyTo(response.entities[0].skuDeviceId, "SKU0");

        response.entities[1].entity = { DCGM_FE_GPU, 1 };
        SafeCopyTo(response.entities[1].serialNum, DCGM_STR_BLANK);
        SafeCopyTo(response.entities[1].skuDeviceId, "SKU1");
        response.numEntities = 2;

        diag.HelperJsonAddEntities(output, response);

        REQUIRE(output[NVVS_ENTITY_GROUPS].size() == 1);
        REQUIRE(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITIES].size() == 2);
        REQUIRE(output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITIES][0][NVVS_ENTITY_SERIAL].asString() == "SER123");
        REQUIRE(!output[NVVS_ENTITY_GROUPS][0][NVVS_ENTITIES][1].isMember(NVVS_ENTITY_SERIAL));
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::HelperDisplayFailureMessage")
{
    SECTION("Text output writes the plain failure message")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        CoutCapture redirect;

        diag.HelperDisplayFailureMessage("plain failure", DCGM_ST_OK);

        REQUIRE(redirect.GetOutput() == "plain failure\n");
    }

    SECTION("JSON output writes runtime_error")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        diag.setJsonOutput(true);
        CoutCapture redirect;

        diag.HelperDisplayFailureMessage("json failure", DCGM_ST_BADPARAM);

        Json::Value output = ParseJsonOutput(redirect.GetOutput());
        REQUIRE(output[NVVS_NAME][NVVS_RUNTIME_ERROR].asString() == "json failure");
        REQUIRE(output[NVVS_NAME].isMember(NVVS_VERSION_STR));
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag::HelperBuildFailureMessage")
{
    TestDiag diag(1, "localhost", dcgmOps);

    dcgmRunDiag_v12 drd {};
    drd.version = dcgmRunDiag_version12;
    drd.groupId = DCGM_GROUP_NULL;
    SafeCopyTo(drd.entityIds, "*,cpu:*");
    diag.setDcgmRunDiag(&drd);

    SECTION("system errors follow generic bad parameter text and return code")
    {
        auto responseUptr         = MakeDiagResponse();
        auto &response            = *(responseUptr.get());
        response.numErrors        = 1;
        response.errors[0].testId = DCGM_DIAG_RESPONSE_SYSTEM_ERROR;
        SafeCopyTo(response.errors[0].msg, "Expected 2 GPUs, but found 1 GPU selected for the diagnostic.");

        auto const output = diag.HelperBuildFailureMessage(response, DCGM_ST_BADPARAM);

        CHECK(output.find("Unable to complete diagnostic for entities *,cpu:*") != std::string::npos);
        CHECK(output.find("Bad parameter passed to function") != std::string::npos);
        CHECK(output.find("Expected 2 GPUs, but found 1 GPU selected for the diagnostic.") != std::string::npos);
        // system error must come after the return-code line
        CHECK(output.find("Bad parameter passed to function") < output.find("Expected 2 GPUs"));
    }

    SECTION("generic text remains the fallback without system errors")
    {
        auto responseUptr = MakeDiagResponse();
        auto &response    = *(responseUptr.get());

        auto const output = diag.HelperBuildFailureMessage(response, DCGM_ST_BADPARAM);

        CHECK(output.find("Unable to complete diagnostic for entities *,cpu:*") != std::string::npos);
        CHECK(output.find("Bad parameter passed to function") != std::string::npos);
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag metadata display helpers")
{
    TestDiag diag(1, "localhost", dcgmOps);

    SECTION("HelperDisplayVersionAndDevIds emits DCGM, driver, and entity device ids")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        SafeCopyTo(response.dcgmVersion, "4.2.0");
        SafeCopyTo(response.driverVersion, "555.44");
        AddEntity(response, 0, { DCGM_FE_GPU, 0 }, "G0");
        AddEntity(response, 1, { DCGM_FE_GPU, 1 }, "G1");
        AddEntity(response, 2, { DCGM_FE_CPU, 0 }, "C0");

        CoutCapture redirect;
        diag.HelperDisplayVersionAndDevIds(response);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("DCGM Version"));
        REQUIRE(output.contains("4.2.0"));
        REQUIRE(output.contains("Driver Version Detected"));
        REQUIRE(output.contains("555.44"));
        REQUIRE(output.contains("GPU Device IDs Detected"));
        REQUIRE(output.contains("G0, G1"));
        REQUIRE(output.contains("CPU Device IDs Detected"));
        REQUIRE(output.contains("C0"));
    }

    SECTION("HelperDisplayCpuInfo emits nothing when no CPUs are present")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        AddEntity(response, 0, { DCGM_FE_GPU, 0 });

        CoutCapture redirect;
        diag.HelperDisplayCpuInfo(response);

        REQUIRE(redirect.GetOutput().empty());
    }

    SECTION("HelperDisplayCpuInfo emits CPU count")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        AddEntity(response, 0, { DCGM_FE_CPU, 0 });
        AddEntity(response, 1, { DCGM_FE_CPU, 1 });
        AddEntity(response, 2, { DCGM_FE_GPU, 0 });

        CoutCapture redirect;
        diag.HelperDisplayCpuInfo(response);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("Number of CPUs Detected"));
        REQUIRE(output.contains("2"));
    }

    SECTION("HelperDisplayTestVersions emits GPU EUD, CPU EUD, and CPU SDC metadata")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &gpuEud     = AddTest(response, 0, EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        gpuEud.auxData.version         = dcgmDiagTestAuxData_version;
        SafeCopyTo(gpuEud.auxData.data, "{\"version\":\"gpu-test\",\"eudPackageVersion\":\"gpu-package\"}");

        dcgmDiagTestRun_v2 &cpuEud = AddTest(response, 1, CPU_EUD_TEST_NAME, 0, DCGM_DIAG_RESULT_PASS);
        cpuEud.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(cpuEud.auxData.data, "{\"version\":\"cpu-test\",\"eudPackageVersion\":\"cpu-package\"}");

        dcgmDiagTestRun_v2 &cpuSdc = AddTest(response, 2, CPU_SDC_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        cpuSdc.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(cpuSdc.auxData.data, "{\"version\":\"sdc-test\"}");

        CoutCapture redirect;
        diag.HelperDisplayTestVersions(response);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("EUD Test Version"));
        REQUIRE(output.contains("gpu-test"));
        REQUIRE(output.contains("EUD Package Version"));
        REQUIRE(output.contains("gpu-package"));
        REQUIRE(output.contains("CPU EUD Test Version"));
        REQUIRE(output.contains("cpu-test"));
        REQUIRE(output.contains("CPU EUD Package Version"));
        REQUIRE(output.contains("cpu-package"));
        REQUIRE(output.contains("CPU SDC Binary Version"));
        REQUIRE(output.contains("sdc-test"));
    }

    SECTION("HelperDisplayMetadata combines version, CPU, and EUD sections")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        SafeCopyTo(response.dcgmVersion, "4.2.0");
        AddEntity(response, 0, { DCGM_FE_CPU, 0 });
        dcgmDiagTestRun_v2 &gpuEud = AddTest(response, 0, EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        gpuEud.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(gpuEud.auxData.data, "{\"version\":\"gpu-test\"}");

        CoutCapture redirect;
        diag.HelperDisplayMetadata(response);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("Metadata"));
        REQUIRE(output.contains("DCGM Version"));
        REQUIRE(output.contains("4.2.0"));
        REQUIRE(output.contains("Number of CPUs Detected"));
        REQUIRE(output.contains("EUD Test Version"));
        REQUIRE(output.contains("gpu-test"));
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag result display helpers")
{
    TestDiag diag(1, "localhost", dcgmOps);

    SECTION("HelperDisplayGlobalResult emits global warnings and hides info when not verbose")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_WARN);
        AddError(response, test, 0, { DCGM_FE_NONE, 0 }, "global warning");
        AddError(response, test, 1, { DCGM_FE_GPU, 0 }, "gpu warning should be hidden");
        AddInfo(response, test, 0, { DCGM_FE_NONE, 0 }, "global info should be hidden");
        AddInfo(response, test, 1, { DCGM_FE_NONE, 0 }, "Test runtime: 1.234 seconds");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayGlobalResult(view, response, test, false);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("memory"));
        REQUIRE(output.contains("Warn"));
        REQUIRE(output.contains("global warning"));
        REQUIRE_FALSE(output.contains("gpu warning should be hidden"));
        REQUIRE_FALSE(output.contains("global info should be hidden"));
        REQUIRE_FALSE(output.contains("Test runtime: 1.234 seconds"));
    }

    SECTION("Skipped tests show their global reason without verbose output")
    {
        auto responseUptr             = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        dcgmDiagTestRun_v2 &test        = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_SKIP);
        AddInfo(response, test, 0, { DCGM_FE_NONE, 0 }, "Memory unavailable");
        AddInfo(response, test, 1, { DCGM_FE_NONE, 0 }, "Test runtime: 1.234 seconds");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayGlobalResult(view, response, test, false);

        auto const output = redirect.GetOutput();
        REQUIRE(output.contains("Memory unavailable"));
        REQUIRE_FALSE(output.contains("Test runtime:"));
    }

    SECTION("HelperDisplayGlobalResult emits global info when verbose")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);
        AddInfo(response, test, 0, { DCGM_FE_NONE, 0 }, "global info");
        AddInfo(response, test, 1, { DCGM_FE_NONE, 0 }, "Test runtime: 1.234 seconds");
        AddInfo(response, test, 2, { DCGM_FE_GPU, 0 }, "gpu info should be hidden");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayGlobalResult(view, response, test, true);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("memory"));
        REQUIRE(output.contains("Pass"));
        REQUIRE(output.contains("global info"));
        REQUIRE(output.contains("Test runtime: 1.234 seconds"));
        REQUIRE_FALSE(output.contains("gpu info should be hidden"));
    }

    SECTION("HelperDisplayEntityResults emits entity-specific warnings and hides info when not verbose")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_FAIL);
        AddEntityResult(response, test, 0, { DCGM_FE_GPU, 0 }, DCGM_DIAG_RESULT_FAIL);
        AddEntityResult(response, test, 1, { DCGM_FE_GPU, 1 }, DCGM_DIAG_RESULT_PASS);
        AddError(response, test, 0, { DCGM_FE_GPU, 0 }, "gpu0 warning");
        AddError(response, test, 1, { DCGM_FE_GPU, 1 }, "gpu1 warning");
        AddInfo(response, test, 0, { DCGM_FE_GPU, 0 }, "gpu0 info should be hidden");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, false);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("GPU0: Fail"));
        REQUIRE(output.contains("GPU1: Pass"));
        REQUIRE(output.contains("gpu0 warning"));
        REQUIRE(output.contains("gpu1 warning"));
        REQUIRE_FALSE(output.contains("gpu0 info should be hidden"));
    }

    SECTION("Only a skipped GPU shows its reason without verbose output")
    {
        auto responseUptr             = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        dcgmDiagTestRun_v2 &test        = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);
        AddEntityResult(response, test, 0, { DCGM_FE_GPU, 0 }, DCGM_DIAG_RESULT_SKIP);
        AddEntityResult(response, test, 1, { DCGM_FE_GPU, 1 }, DCGM_DIAG_RESULT_PASS);
        AddInfo(response, test, 0, { DCGM_FE_GPU, 0 }, "Insufficient free memory");
        AddInfo(response, test, 1, { DCGM_FE_GPU, 1 }, "Hidden info");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, false);

        auto const output = redirect.GetOutput();
        REQUIRE(output.contains("GPU0: Skip"));
        REQUIRE(output.contains("Insufficient free memory"));
        REQUIRE(output.contains("GPU1: Pass"));
        REQUIRE_FALSE(output.contains("Hidden info"));
    }

    SECTION("HelperDisplayEntityResults emits entity-specific info when verbose")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);
        AddEntityResult(response, test, 0, { DCGM_FE_GPU, 0 }, DCGM_DIAG_RESULT_PASS);
        AddInfo(response, test, 0, { DCGM_FE_GPU, 0 }, "gpu0 info");
        AddInfo(response, test, 1, { DCGM_FE_GPU, 1 }, "gpu1 info should be hidden");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, true);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("GPU0: Pass"));
        REQUIRE(output.contains("gpu0 info"));
        REQUIRE_FALSE(output.contains("gpu1 info should be hidden"));
    }

    SECTION("HelperDisplayEntityResults hides NIC EUD device info when not verbose")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        test.auxData.version           = dcgmDiagTestAuxData_version;
        SafeCopyTo(
            test.auxData.data,
            R"({"result":"PASS","deviceResultsTruncated":false,"devices":[{"device_type":"nic","PciBusIds":["0000:98:00.0"],"result":"PASS","info":["NIC detail should be hidden"]}]})");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, false);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("NIC [0000:98:00.0]: Pass"));
        REQUIRE_FALSE(output.contains("NIC detail should be hidden"));
    }

    SECTION("HelperDisplayEntityResults emits NIC EUD device info when verbose")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        test.auxData.version           = dcgmDiagTestAuxData_version;
        SafeCopyTo(
            test.auxData.data,
            R"({"result":"PASS","deviceResultsTruncated":false,"devices":[{"device_type":"nic","PciBusIds":["0000:98:00.0"],"result":"PASS","info":["NIC detail"]}]})");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, true);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("NIC [0000:98:00.0]: Pass"));
        REQUIRE(output.contains("Info"));
        REQUIRE(output.contains("NIC [0000:98:00.0]: NIC detail"));
    }

    SECTION("HelperDisplayEntityResults treats a missing NIC EUD device type as unknown")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_PASS);
        test.auxData.version           = dcgmDiagTestAuxData_version;
        SafeCopyTo(
            test.auxData.data,
            R"({"result":"PASS","deviceResultsTruncated":false,"devices":[{"PciBusIds":["0000:98:00.0"],"result":"PASS"}]})");

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, false);

        REQUIRE(redirect.GetOutput().contains("Unknown device [0000:98:00.0]: Pass"));
    }

    SECTION("HelperDisplayEntityResults uses the NIC EUD device type")
    {
        auto const [deviceType, displayType]
            = GENERATE(table<std::string, std::string>({ { "nic", "NIC" },
                                                         { "NiC", "NIC" },
                                                         { "NIC", "NIC" },
                                                         { "dpu", "DPU" },
                                                         { "DpU", "DPU" },
                                                         { "DPU", "DPU" },
                                                         { "customDevice", "customDevice" },
                                                         { "other type", "other type" },
                                                         { "", "Unknown device" },
                                                         { "  ", "Unknown device" },
                                                         { "unknown", "Unknown device" } }));
        bool const hasAddress = GENERATE(true, false);
        CAPTURE(deviceType, hasAddress);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_FAIL);
        test.auxData.version           = dcgmDiagTestAuxData_version;
        std::string const aux          = fmt::format(
            R"({{"result":"FAIL","deviceResultsTruncated":false,"devices":[{{"device_type":"{}","PciBusIds":{},"result":"FAIL","errors":[{{"code":95,"message":"Device failed"}}],"info":["Device detail"]}}]}})",
            deviceType,
            hasAddress ? R"(["0000:98:00.0"])" : "[]");
        SafeCopyTo(test.auxData.data, aux.c_str());

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayEntityResults(view, response, test, true);

        std::string const deviceName
            = hasAddress ? fmt::format("{} [0000:98:00.0]", displayType)
                         : (displayType == "Unknown device" ? displayType : fmt::format("Unknown {}", displayType));
        std::string const output = redirect.GetOutput();
        CHECK(output.contains(fmt::format("{}: Fail", deviceName)));
        CHECK(output.contains(fmt::format("{}: Device failed", deviceName)));
        CHECK(output.contains(fmt::format("{}: Device detail", deviceName)));
    }

    SECTION("HelperDisplayGlobalResult and HelperDisplayEntityResults ignore out-of-range indices")
    {
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        dcgmDiagTestRun_v2 &test       = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);
        test.errorIndices[0]           = DCGM_DIAG_RESPONSE_ERRORS_MAX;
        test.numErrors                 = 1;
        test.infoIndices[0]            = DCGM_DIAG_RESPONSE_INFO_MAX_V2;
        test.numInfo                   = 1;
        test.resultIndices[0]          = DCGM_DIAG_RESPONSE_RESULTS_MAX;
        test.numResults                = 1;

        CommandOutputController view;
        CoutCapture redirect;
        diag.HelperDisplayGlobalResult(view, response, test, true);
        diag.HelperDisplayEntityResults(view, response, test, true);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("memory"));
        REQUIRE(output.contains("Pass"));
        REQUIRE_FALSE(output.contains("Warning"));
        REQUIRE_FALSE(output.contains("Info"));
    }
}

TEST_CASE_METHOD(DiagTestFixture, "Diag category and top-level display helpers")
{
    SECTION("HelperDisplayCategory emits matching category header once")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);
        AddTest(response, 1, "diagnostic", 0, DCGM_DIAG_RESULT_SKIP);

        CoutCapture redirect;
        diag.HelperDisplayCategory(PLUGIN_CATEGORY_HW, "Category Header\n", response);

        std::string const output = redirect.GetOutput();
        REQUIRE(CountOccurrences(output, "Category Header") == 1);
        REQUIRE(output.contains("memory"));
        REQUIRE(output.contains("diagnostic"));
        REQUIRE(output.contains("Pass"));
        REQUIRE(output.contains("Skip"));
    }

    SECTION("HelperDisplayCategory emits nothing for non-matching category")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);

        CoutCapture redirect;
        diag.HelperDisplayCategory(PLUGIN_CATEGORY_STRESS, "Category Header\n", response);

        REQUIRE(redirect.GetOutput().empty());
    }

    SECTION("HelperDisplayAsCli emits complete CLI output")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        SafeCopyTo(response.dcgmVersion, "4.2.0");
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);

        CoutCapture redirect;
        dcgmReturn_t result = diag.HelperDisplayAsCli(response);

        std::string const output = redirect.GetOutput();
        REQUIRE(result == DCGM_ST_OK);
        REQUIRE(output.contains("Successfully ran diagnostic for group."));
        REQUIRE(output.contains("Metadata"));
        REQUIRE(output.contains("Hardware"));
        REQUIRE(output.contains("memory"));
        REQUIRE(output.contains("Pass"));
    }

    SECTION("HelperDisplayAsJson writes JSON for a single iteration")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);
        AddEntityResult(response, test, 0, { DCGM_FE_GPU, 0 }, DCGM_DIAG_RESULT_PASS);

        CoutCapture redirect;
        dcgmReturn_t result = diag.HelperDisplayAsJson(response);

        Json::Value output = ParseJsonOutput(redirect.GetOutput());
        REQUIRE(result == DCGM_ST_OK);
        REQUIRE(output[NVVS_NAME][NVVS_HEADERS].size() == 1);
        REQUIRE(output[NVVS_NAME][NVVS_HEADERS][0][NVVS_HEADER].asString() == PLUGIN_CATEGORY_HW);
        REQUIRE(output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0][NVVS_TEST_NAME].asString() == "memory");
        REQUIRE(output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0][NVVS_RESULTS][0][NVVS_STATUS].asString() == "Pass");
    }

    SECTION("HelperDisplayAsJson emits NIC EUD data as one standard JSON document")
    {
        TestDiag diag(1, "localhost", dcgmOps);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *responseUptr;
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        dcgmDiagTestRun_v2 &test = AddTest(response, 0, NIC_EUD_PLUGIN_NAME, 0, DCGM_DIAG_RESULT_FAIL);
        test.auxData.version     = dcgmDiagTestAuxData_version;
        SafeCopyTo(
            test.auxData.data,
            R"({"result":"FAIL","deviceResultsTruncated":false,"version":"nic-test","eudPackageVersion":"nic-package","devices":[{"PciBusIds":["0000:98:00.0"],"result":"FAIL","errors":[{"code":95,"message":"NIC test failed"}],"info":["NIC detail"]}]})");
        AddEntityResult(response, test, 0, { DCGM_FE_CONNECTX, 42 }, DCGM_DIAG_RESULT_PASS);

        CoutCapture redirect;
        dcgmReturn_t result = diag.HelperDisplayAsJson(response);

        Json::Value output           = ParseSingleJsonDocument(redirect.GetOutput());
        Json::Value const &testEntry = output[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0];
        CHECK(result == DCGM_ST_OK);
        CHECK_FALSE(testEntry.isMember(NVVS_AUX_DATA));
        REQUIRE(testEntry[NVVS_RESULTS].size() == 2);
        CHECK(testEntry[NVVS_RESULTS][0][NVVS_ENTITY_GRP_ID].asUInt() == DCGM_FE_CONNECTX);
        CHECK(testEntry[NVVS_RESULTS][0][NVVS_ENTITY_ID].asUInt() == 42);
        CHECK(testEntry[NVVS_RESULTS][0][NVVS_STATUS].asString() == "Pass");
        Json::Value const &nicOnlyResult = testEntry[NVVS_RESULTS][1];
        CHECK(nicOnlyResult[NVVS_PCI_BUS_IDS][0].asString() == "0000:98:00.0");
        CHECK(nicOnlyResult[NVVS_STATUS].asString() == "Fail");
        CHECK(nicOnlyResult[NVVS_WARNINGS][0][NVVS_WARNING].asString() == "NIC test failed");
        CHECK(nicOnlyResult[NVVS_INFO][0].asString() == "NIC detail");
        CHECK(output[NVVS_METADATA]["NIC EUD Test Version"].asString() == "nic-test");
        CHECK(output[NVVS_METADATA]["NIC EUD Package Version"].asString() == "nic-package");
    }

    SECTION("HelperDisplayAsJson stores JSON for iterative output")
    {
        TestDiag diag(2, "localhost", dcgmOps);
        auto responseUptr              = MakeDiagResponse();
        dcgmDiagResponse_v12 &response = *(responseUptr.get());
        AddCategory(response, 0, PLUGIN_CATEGORY_HW);
        AddTest(response, 0, "memory", 0, DCGM_DIAG_RESULT_PASS);

        CoutCapture redirect;
        dcgmReturn_t result = diag.HelperDisplayAsJson(response);

        REQUIRE(result == DCGM_ST_OK);
        REQUIRE(redirect.GetOutput().empty());
        REQUIRE(diag.m_jsonTmpValue[NVVS_NAME][NVVS_HEADERS].size() == 1);
        REQUIRE(diag.m_jsonTmpValue[NVVS_NAME][NVVS_HEADERS][0][NVVS_TESTS][0][NVVS_TEST_NAME].asString() == "memory");
    }
}

TEST_CASE("Diag::DisplayVerboseInfo")
{
    CommandOutputController cmdView;
    cmdView.setDisplayStencil("| <DATA_NAME              > | <DATA_INFO                                   > |\n");

    SECTION("Whitespace-only content produces no output")
    {
        CoutCapture redirect;

        Diag::DisplayVerboseInfo(cmdView, "Info", " \n\t\r ");

        REQUIRE(redirect.GetOutput().empty());
    }

    SECTION("Long content is sanitized and wrapped across multiple rows")
    {
        CoutCapture redirect;
        std::string const rawMessage = "prefix*** 01234567890123456789012345678901234567890123456789 ";

        Diag::DisplayVerboseInfo(cmdView, "Warning", rawMessage);

        std::string const output = redirect.GetOutput();
        REQUIRE(output.contains("Warning"));
        REQUIRE(output.contains("012345678901234567890123456789012345678901234"));
        REQUIRE(output.contains("56789"));
        REQUIRE(output.find("prefix") == std::string::npos);
    }
}

SCENARIO_METHOD(DiagTestFixture, "StartDiag constructor: config file is populated when both -p and -c are provided")
{
    constexpr std::string_view c_configContents = "globals:\n  logfile: /tmp/nvvs.log\n";
    constexpr std::string_view c_validParms     = "memory.test_duration=30";

    GIVEN("both a valid params string and a config file")
    {
        auto configFile = TempFile::Random(c_configContents, "dcgmi-test-startdiag-config-");
        dcgmRunDiag_v12 drd {};

        WHEN("StartDiag is constructed")
        {
            REQUIRE_NOTHROW(StartDiag(
                "localhost", false, std::string(c_validParms), configFile.Path().string(), false, drd, 1, dcgmOps));
            THEN("configFileContents is populated")
            {
                CHECK(std::string(drd.configFileContents) == c_configContents);
            }
        }
    }
}


SCENARIO_METHOD(DiagTestFixture, "StartDiag constructor validates parameter and configuration inputs")
{
    GIVEN("a default diagnostic run configuration")
    {
        dcgmRunDiag_v12 drd {};

        WHEN("parameters are missing an assignment operator")
        {
            THEN("construction reports the malformed parameter string")
            {
                REQUIRE_THROWS_MATCHES(StartDiag("localhost", true, "memory.test_duration", "", false, drd, 1, dcgmOps),
                                       TCLAP::CmdLineParseException,
                                       Catch::Matchers::MessageMatches(
                                           Catch::Matchers::ContainsSubstring("Improperly formatted parameters")));
            }
        }

        WHEN("one entry in a semicolon-separated parameter list is malformed")
        {
            THEN("construction rejects the complete parameter expression")
            {
                REQUIRE_THROWS_MATCHES(
                    StartDiag("localhost",
                              true,
                              "memory.test_duration=30;pcie.h2d_d2h_single_pinned",
                              "",
                              false,
                              drd,
                              1,
                              dcgmOps),
                    TCLAP::CmdLineParseException,
                    Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("pcie.h2d_d2h_single_pinned")));
            }
        }

        WHEN("the requested config file does not exist")
        {
            auto tempDir                 = TempDir::Random("dcgmi-test-missing-config-");
            auto const missingConfigPath = tempDir.Path() / "missing.yaml";
            REQUIRE_FALSE(std::filesystem::exists(missingConfigPath));

            THEN("construction reports the missing file")
            {
                REQUIRE_THROWS_MATCHES(
                    StartDiag("localhost", true, "", missingConfigPath.string(), false, drd, 1, dcgmOps),
                    TCLAP::CmdLineParseException,
                    Catch::Matchers::MessageMatches(
                        Catch::Matchers::ContainsSubstring("Could not open configuration file")));
            }
        }
    }
}

SCENARIO_METHOD(DiagTestFixture, "StartDiag initializes or preserves the current diagnostic request version")
{
    dcgmRunDiag_v12 drd {};
    auto const version = GENERATE(0U, dcgmRunDiag_version12);
    CAPTURE(version);
    drd.version                                            = version;
    drd.validate                                           = DCGM_POLICY_VALID_SV_SHORT;
    mockDcgmOps.m_actionValidateState.actionValidateReturn = DCGM_ST_NVVS_NO_AVAILABLE_TEST;

    StartDiag command("localhost", false, "", "", false, drd, 1, dcgmOps);

    CHECK(command.Execute() == DCGM_ST_NVVS_NO_AVAILABLE_TEST);
    CHECK(mockDcgmOps.m_actionValidateState.actionValidateCallCount == 1);
    CHECK(mockDcgmOps.m_actionValidateState.lastRunVersion == dcgmRunDiag_version12);
}

TEST_CASE_METHOD(DiagTestFixture, "StartDiag connection policy is observable through command execution")
{
    dcgmRunDiag_v12 drd {};
    mockDcgmOps.m_connectionState.connectV3Return = DCGM_ST_CONNECTION_NOT_VALID;

    SECTION("the default host suppresses the initial connection error before embedded fallback")
    {
        StartDiag command("localhost", false, "", "", false, drd, 1, dcgmOps);
        CoutCapture capture;

        CHECK(command.Execute() == DCGM_ST_NOT_SUPPORTED);
        auto const output = capture.str();

        CHECK(mockDcgmOps.m_connectionState.connectV3CallCount == 1);
        CHECK(mockDcgmOps.m_connectionState.lastConnectionString == "localhost");
        CHECK(output.find("unable to establish a connection") == std::string::npos);
        CHECK(output.find("Unable to start an embedded host engine") != std::string::npos);
    }

    SECTION("an explicit host reports the initial connection error before embedded fallback")
    {
        StartDiag command("remote-host", true, "", "", false, drd, 1, dcgmOps);
        CoutCapture capture;

        CHECK(command.Execute() == DCGM_ST_NOT_SUPPORTED);
        auto const output = capture.str();

        CHECK(mockDcgmOps.m_connectionState.connectV3CallCount == 1);
        CHECK(mockDcgmOps.m_connectionState.lastConnectionString == "remote-host");
        CHECK(output.find("unable to establish a connection to the specified host: remote-host") != std::string::npos);
        CHECK(output.find("Unable to start an embedded host engine") != std::string::npos);
    }
}

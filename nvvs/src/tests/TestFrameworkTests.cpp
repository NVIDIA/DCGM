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

#include <DcgmStringHelpers.h>
#include <Defer.hpp>
#include <MockDcgmOps.h>
#include <MockDynamicLibraryLoader.h>
#include <PluginInterface.h>
#include <ScopedAtomic.hpp>
#include <ScopedFd.hpp>
#include <sys/mman.h>

#include "MockPluginLib.h"
#include "MockSoftwarePluginFramework.h"

#include <MockFileSystemOperator.h>
#include <ScopedFd.hpp>

#include <cstdint>
#include <cstdio>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <TestFramework.h>
#include <TestFramework.inl>

namespace impl
{

template class TestFramework<MockPluginLib,
                             MockDynamicLibraryLoader,
                             MockSoftwarePluginFramework,
                             MockFileSystemOperator>;

} // namespace impl

#include <catch2/catch_all.hpp>
#include <cstring>
#include <dcgm_errors.h>
#include <string_view>
#include <sys/stat.h>

#include <CpuSet.h>
#include <DcgmDiagRuntimeInfo.hpp>
#include <DcgmHandle.h>
#include <DcgmLogging.h>
#include <DcgmSystem.h>
#include <EntitySet.h>
#include <Gpu.h>
#include <GpuSet.h>
#include <NvvsCommon.h>
#include <PluginStrings.h>
#include <Test.h>
#include <TestParameters.h>

#include <limits>
#include <memory>

class MockTestFramework
    : public impl::
          TestFramework<MockPluginLib, MockDynamicLibraryLoader, MockSoftwarePluginFramework, MockFileSystemOperator>
{
public:
    using Base = impl::
        TestFramework<MockPluginLib, MockDynamicLibraryLoader, MockSoftwarePluginFramework, MockFileSystemOperator>;

    MockTestFramework(DcgmNs::DcgmOpsAnyRef dcgmOps,
                      NvvsCommon &nvvsCommon,
                      DcgmHandle &dcgmHandle,
                      DcgmSystem &dcgmSystem);
    MockTestFramework(std::vector<std::unique_ptr<EntitySet>> &entitySet,
                      DcgmNs::DcgmOpsAnyRef dcgmOps,
                      NvvsCommon &nvvsCommon,
                      DcgmHandle &dcgmHandle,
                      DcgmSystem &dcgmSystem);
    using Base::m_diagResponse;
    using Base::m_dynamicLibrary;
    using Base::m_fileSystem;
    using Base::m_softwarePluginFrameworks;
    using Base::PushPlugin;

    using Base::GetPluginBaseDir;
    using Base::GetPluginCudalessDir;
};

namespace
{
class DiscoverableMockPluginLib : public MockPluginLib
{
public:
    using MockPluginLib::MockPluginLib;

    dcgmReturn_t LoadPlugin(std::string const &path, std::string const &name)
    {
        dcgmReturn_t const ret = MockPluginLib::LoadPlugin(path, name);
        if (ret != DCGM_ST_OK)
        {
            return ret;
        }

        dcgmDiagPluginTest_t pluginTest {};
        SafeCopyTo(pluginTest.testName, "loaded_plugin");
        SafeCopyTo(pluginTest.description, "Loaded plugin");
        SafeCopyTo(pluginTest.testCategory, "test");
        pluginTest.targetEntityGroup = DCGM_FE_GPU;
        AddSupportedTest(pluginTest);
        return DCGM_ST_OK;
    }
};

class LibraryDiscoveryTestFramework
    : public impl::TestFramework<DiscoverableMockPluginLib,
                                 MockDynamicLibraryLoader,
                                 MockSoftwarePluginFramework,
                                 MockFileSystemOperator>
{
public:
    using Base = impl::TestFramework<DiscoverableMockPluginLib,
                                     MockDynamicLibraryLoader,
                                     MockSoftwarePluginFramework,
                                     MockFileSystemOperator>;
    using Base::Base;
    using Base::m_dynamicLibrary;
    using Base::m_fileSystem;
};

class Cuda12DcgmSystem : public DcgmSystemBase
{
public:
    unsigned int GetCudaMajorVersion() override
    {
        return 12;
    }

    unsigned int GetCudaMinorVersion() override
    {
        return 0;
    }
};

struct TestFrameworkTestFixture
{
    TestFrameworkTestFixture()
        : dcgmHandle(dcgmOps)
        , dcgmSystem(dcgmOps, 0)
    {}

    DcgmNs::MockDcgmOps dcgmOps;
    NvvsCommon nvvsCommon;
    DcgmHandle dcgmHandle;
    DcgmSystem dcgmSystem;

    std::unique_ptr<GpuSet> MakeGpuSetWithFakeGpus(std::vector<unsigned int> const &gpuIds,
                                                   std::string const &driverVersion = "545.29.06")
    {
        auto gpuSet = std::make_unique<GpuSet>();
        std::vector<Gpu *> gpuObjs;
        gpuObjs.reserve(gpuIds.size());

        for (auto const gpuId : gpuIds)
        {
            gpuSet->AddEntityId(gpuId);
            gpuObjs.emplace_back(new Gpu(gpuId, dcgmOps, dcgmHandle, dcgmSystem));

            dcgmDeviceAttributes_v4 attr {};
            attr.identifiers.pciDeviceId = 1234;
            SafeCopyTo(attr.identifiers.uuid, fmt::format("GPU-12345678-0000-0000-0000-00000000000{}", gpuId).c_str());
            SafeCopyTo(attr.identifiers.serial, fmt::format("GPU-Serial-{}", gpuId).c_str());
            SafeCopyTo(attr.identifiers.driverVersion, driverVersion.c_str());
            gpuObjs.back()->SetAttributes(attr);
        }

        gpuSet->SetGpuObjs(std::move(gpuObjs));
        return gpuSet;
    }

    void ReleaseEntitySets(std::vector<std::unique_ptr<EntitySet>> &entitySets)
    {
        for (auto &entitySet : entitySets)
        {
            if (entitySet->GetEntityGroup() != DCGM_FE_GPU)
            {
                continue;
            }

            auto *gpuSet  = ToGpuSet(entitySet.get());
            auto &gpuObjs = gpuSet->GetGpuObjs();
            for (auto &gpu : gpuObjs)
            {
                delete gpu;
            }
            gpuSet->SetGpuObjs({});
        }
    }

    static std::vector<std::unique_ptr<EntitySet>> &EmptyEntitySets()
    {
        static std::vector<std::unique_ptr<EntitySet>> entitySets;
        return entitySets;
    }
};
} // namespace

MockTestFramework::MockTestFramework(DcgmNs::DcgmOpsAnyRef dcgmOps,
                                     NvvsCommon &nvvsCommon,
                                     DcgmHandle &dcgmHandle,
                                     DcgmSystem &dcgmSystem)
    : Base(TestFrameworkTestFixture::EmptyEntitySets(), dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem)
{}

MockTestFramework::MockTestFramework(std::vector<std::unique_ptr<EntitySet>> &entitySet,
                                     DcgmNs::DcgmOpsAnyRef dcgmOps,
                                     NvvsCommon &nvvsCommon,
                                     DcgmHandle &dcgmHandle,
                                     DcgmSystem &dcgmSystem)
    : Base(entitySet, dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem)
{}

SCENARIO_METHOD(TestFrameworkTestFixture,
                "GetPluginBaseDir returns plugin directory relative to current process's location")
{
    nvvsCommon.pluginPath.clear();

    // Mock filesystem: GetPluginBaseDir uses m_fileSystem.ReadLink/Stat/Access, not the real
    // /proc/<pid>/exe or plugin directories (which are unavailable or racy in some CI setups).
    std::string const fakeBinary     = "/fake/nvvs_exe";
    std::string const pluginDir      = "/fake/plugins";
    std::string const libexecPlugins = std::string("/fake/../libexec/datacenter-gpu-manager-4/plugins");

    INFO("pluginDir: " << pluginDir);

    std::vector<std::unique_ptr<EntitySet>> entitySet;
    MockTestFramework tf(entitySet, dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);

    char procExe[64];
    snprintf(procExe, sizeof(procExe), "/proc/%d/exe", getpid());
    tf.m_fileSystem.MockReadLink(procExe, fakeBinary);
    struct stat binSt = {};
    binSt.st_uid      = 0;
    binSt.st_gid      = 0;
    binSt.st_mode     = S_IFREG | 0755;
    tf.m_fileSystem.MockStat(fakeBinary, binSt);

    tf.m_fileSystem.MockAccess(pluginDir, -1);
    tf.m_fileSystem.MockAccess(libexecPlugins, -1);
    CHECK_THROWS(tf.GetPluginBaseDir());

    struct stat dirSt = {};
    dirSt.st_mode     = S_IFDIR | 0755;
    tf.m_fileSystem.MockAccess(pluginDir, 0);
    tf.m_fileSystem.MockStat(pluginDir, dirSt);

    CHECK(tf.GetPluginBaseDir() == pluginDir);
}

SCENARIO_METHOD(TestFrameworkTestFixture, "GetPluginCudalessDir returns cudaless directory in plugin directory")
{
    nvvsCommon.pluginPath.clear();

    std::string const fakeBinary = "/fake/nvvs_exe";
    std::string const pluginDir  = "/fake/plugins";
    INFO("pluginDir: " << pluginDir);

    std::vector<std::unique_ptr<EntitySet>> entitySet;
    MockTestFramework tf(entitySet, dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);

    char procExe[64];
    snprintf(procExe, sizeof(procExe), "/proc/%d/exe", getpid());
    tf.m_fileSystem.MockReadLink(procExe, fakeBinary);
    struct stat binSt = {};
    binSt.st_uid      = 0;
    binSt.st_gid      = 0;
    binSt.st_mode     = S_IFREG | 0755;
    tf.m_fileSystem.MockStat(fakeBinary, binSt);
    struct stat dirSt = {};
    dirSt.st_mode     = S_IFDIR | 0755;
    tf.m_fileSystem.MockAccess(pluginDir, 0);
    tf.m_fileSystem.MockStat(pluginDir, dirSt);

    std::string const reference = pluginDir + "/cudaless/";

    CHECK(tf.GetPluginCudalessDir() == reference);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go skips RunTest when plugin index is invalid")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });

    Test test(0, "plugin_a", "hardware_test", "d", DCGM_FE_GPU, "category");
    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, "plugin_a");
    test.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &test) == 0);

    entitySets.push_back(std::move(gpu));

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    auto const &diag = tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>();
    REQUIRE(diag.numErrors == 1);
    CHECK(diag.errors[0].testId == DCGM_DIAG_RESPONSE_SYSTEM_ERROR);
    CHECK(diag.errors[0].code == static_cast<unsigned int>(DCGM_ST_GENERIC_ERROR));
    CHECK(std::string_view(diag.errors[0].msg) == "Invalid index 0 or too many tests");
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go invokes plugin RunTest when plugin index is valid")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    auto const testName     = GENERATE("hardware_test", "diagnostic");
    auto const testClass    = GENERATE(Test::NVVS_CLASS_HARDWARE, Test::NVVS_CLASS_CUSTOM);
    auto const explicitSeed = GENERATE(false, true);
    nvvsCommon.matrixSeed   = GENERATE(0U,
                                       1U,
                                       10U,
                                       20U,
                                       30U,
                                       40U,
                                       std::numeric_limits<unsigned int>::max() - 1,
                                       std::numeric_limits<unsigned int>::max());
    CAPTURE(testName, testClass, explicitSeed, nvvsCommon.matrixSeed);
    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });

    Test test(0, "plugin_a", testName, "d", DCGM_FE_GPU, "category");
    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, "plugin_a");
    if (explicitSeed)
    {
        tp.AddString(DIAGNOSTIC_STR_MATRIX_SEED, "1234");
    }
    test.pushArgVectorElement(testClass, &tp);
    REQUIRE(gpu->AddTestObject(testClass == Test::NVVS_CLASS_CUSTOM ? CUSTOM_TEST_OBJS : HARDWARE_TEST_OBJS, &test)
            == 0);

    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetPassResult(testName);
    MockPluginLib *const pluginLib = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(pluginLib->RunCount(testName) == 1);
    auto const &response = tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>();
    REQUIRE(response.numInfo == 1);
    CHECK(DcgmNs::IsDiagTestRuntimeInfo(response.info[0]));
    CHECK(response.info[0].testId == 0);
    if (explicitSeed || std::string_view(testName) == DIAGNOSTIC_PLUGIN_NAME)
    {
        CHECK(tp.GetString(DIAGNOSTIC_STR_MATRIX_SEED)
              == (explicitSeed ? "1234" : std::to_string(nvvsCommon.matrixSeed)));
    }
    else
    {
        CHECK_FALSE(tp.HasKey(DIAGNOSTIC_STR_MATRIX_SEED));
    }
}

SCENARIO_METHOD(TestFrameworkTestFixture, "TestFramework: publishes NIC EUD failures without standard errors")
{
    auto const [testName, result, errorCode, expectedCode]
        = GENERATE(table<std::string, nvvsPluginResult_t, unsigned int, unsigned int>(
            { { NIC_EUD_PLUGIN_NAME, NVVS_RESULT_FAIL, DCGM_FR_OK, DCGM_FR_EUD_TEST_FAILED },
              { NIC_EUD_PLUGIN_NAME, NVVS_RESULT_PASS, DCGM_FR_OK, DCGM_FR_OK },
              { NIC_EUD_PLUGIN_NAME, NVVS_RESULT_SKIP, DCGM_FR_OK, DCGM_FR_TEST_SKIPPED },
              { NIC_EUD_PLUGIN_NAME, NVVS_RESULT_FAIL, DCGM_FR_EUD_TIMEOUT, DCGM_FR_EUD_TIMEOUT },
              { "other_test", NVVS_RESULT_FAIL, DCGM_FR_OK, DCGM_FR_OK } }));
    CAPTURE(testName, result, errorCode);

    ScopedFd channelFd(memfd_create("nic-eud-status", MFD_CLOEXEC));
    nvvsCommon.channelFd = channelFd.Get();

    auto entitySet = std::make_unique<EntitySet>(DCGM_FE_CONNECTX);
    Test test(0, NIC_EUD_PLUGIN_NAME, testName, "d", DCGM_FE_CONNECTX, "category");
    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, NIC_EUD_PLUGIN_NAME);
    test.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp);
    REQUIRE(entitySet->AddTestObject(HARDWARE_TEST_OBJS, &test) == 0);
    std::vector<std::unique_ptr<EntitySet>> entitySets;
    entitySets.push_back(std::move(entitySet));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    std::vector<dcgmDiagErrorDetail_v2> errors;
    if (errorCode != DCGM_FR_OK)
    {
        dcgmDiagErrorDetail_v2 error {};
        error.code = errorCode;
        errors.push_back(error);
    }
    mock->SetResult(testName, result, std::move(errors));

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));
    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    REQUIRE(lseek(channelFd.Get(), 0, SEEK_SET) == 0);
    dcgmDiagStatus_v1 status {};
    std::uint32_t frameSize {};
    REQUIRE(read(channelFd.Get(), &frameSize, sizeof(frameSize)) == static_cast<ssize_t>(sizeof(frameSize)));
    REQUIRE(frameSize == sizeof(status));
    REQUIRE(read(channelFd.Get(), &status, sizeof(status)) == static_cast<ssize_t>(sizeof(status)));
    CHECK(std::string_view(status.testName) == testName);
    CHECK(status.errorCode == expectedCode);
    CHECK(status.totalTests == 1);
    CHECK(status.completedTests == 1);

    std::uint32_t finalFrameSize {};
    REQUIRE(read(channelFd.Get(), &finalFrameSize, sizeof(finalFrameSize))
            == static_cast<ssize_t>(sizeof(finalFrameSize)));
    CHECK(finalFrameSize == sizeof(dcgmDiagResponse_v12));
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go omits skipped entities from later RunTest entity lists")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd  = -1;
    nvvsCommon.failEarly  = false;
    nvvsCommon.configless = true;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0, 1 });

    Test testFirst(0, "plugin_a", "skip_seed_test", "d", DCGM_FE_GPU, "category");
    TestParameters tpFirst;
    tpFirst.AddString(PS_PLUGIN_NAME, "plugin_a");
    testFirst.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpFirst);

    Test testSecond(0, "plugin_a", "after_skip_test", "d", DCGM_FE_GPU, "category");
    TestParameters tpSecond;
    tpSecond.AddString(PS_PLUGIN_NAME, "plugin_a");
    testSecond.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpSecond);

    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testFirst) == 0);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testSecond) == 0);

    GpuSet *gpuPtr = gpu.get();
    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetFailWithSkipsFromRowRemap("skip_seed_test", { 0 });
    mock->SetPassResult("after_skip_test");
    MockPluginLib *mockPtr = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    REQUIRE(mockPtr->GetRunEntityIdSnapshots("skip_seed_test").size() == 1);
    CHECK(mockPtr->GetRunEntityIdSnapshots("skip_seed_test")[0] == std::vector<dcgm_field_eid_t> { 0, 1 });

    REQUIRE(mockPtr->GetRunEntityIdSnapshots("after_skip_test").size() == 1);
    CHECK(mockPtr->GetRunEntityIdSnapshots("after_skip_test")[0] == std::vector<dcgm_field_eid_t> { 1 });

    REQUIRE(gpuPtr->GetSkippedEntities().contains(0));
    CHECK_FALSE(gpuPtr->GetSkippedEntities().contains(1));
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::Go does not call RunTest when all entities were skipped by a prior test")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd  = -1;
    nvvsCommon.failEarly  = false;
    nvvsCommon.configless = true;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0, 1 });

    Test testFirst(0, "plugin_a", "skip_all_test", "d", DCGM_FE_GPU, "category");
    TestParameters tpFirst;
    tpFirst.AddString(PS_PLUGIN_NAME, "plugin_a");
    testFirst.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpFirst);

    Test testSecond(0, "plugin_a", "no_entities_left_test", "d", DCGM_FE_GPU, "category");
    TestParameters tpSecond;
    tpSecond.AddString(PS_PLUGIN_NAME, "plugin_a");
    testSecond.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpSecond);

    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testFirst) == 0);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testSecond) == 0);

    GpuSet *gpuPtr = gpu.get();
    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetFailWithSkipsFromRowRemap("skip_all_test", { 0, 1 });
    mock->SetPassResult("no_entities_left_test");
    MockPluginLib *mockPtr = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(mockPtr->RunCount("skip_all_test") == 1);
    CHECK(mockPtr->RunCount("no_entities_left_test") == 0);
    CHECK(mockPtr->GetRunEntityIdSnapshots("no_entities_left_test").empty());
    CHECK(gpuPtr->GetSkippedEntities().size() == 2);
    auto const &response = tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>();
    auto runtimeInfos    = std::span(response.info, std::min<size_t>(response.numInfo, std::size(response.info)))
                           | std::views::filter(DcgmNs::IsDiagTestRuntimeInfo);
    REQUIRE(std::ranges::distance(runtimeInfos) == 1);
    auto const &runtimeInfo = *runtimeInfos.begin();
    CHECK(std::string_view(response.tests[runtimeInfo.testId].name) == "skip_all_test");
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go runs eud when row remap failure and EUD-only is true")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd  = -1;
    nvvsCommon.failEarly  = false;
    nvvsCommon.configless = true;
    nvvsCommon.isEudOnly  = true;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0, 1 });

    Test testFirst(0, "plugin_a", "row_remap_failure_seed", "d", DCGM_FE_GPU, "category");
    TestParameters tpFirst;
    tpFirst.AddString(PS_PLUGIN_NAME, "plugin_a");
    testFirst.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpFirst);

    Test testEud(0, EUD_PLUGIN_NAME, EUD_PLUGIN_NAME, "d", DCGM_FE_GPU, "category");
    TestParameters tpEud;
    tpEud.AddString(PS_PLUGIN_NAME, EUD_PLUGIN_NAME);
    testEud.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpEud);

    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testFirst) == 0);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testEud) == 0);

    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetFailWithSkipsFromRowRemap("row_remap_failure_seed", { 0, 1 }, DCGM_FE_GPU, DCGM_FR_ROW_REMAP_FAILURE);
    mock->SetPassResult(EUD_PLUGIN_NAME);
    MockPluginLib *mockPtr = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(mockPtr->RunCount("row_remap_failure_seed") == 1);
    CHECK(mockPtr->RunCount(EUD_PLUGIN_NAME) == 1);
    REQUIRE(mockPtr->GetRunEntityIdSnapshots(EUD_PLUGIN_NAME).size() == 1);
    CHECK(mockPtr->GetRunEntityIdSnapshots(EUD_PLUGIN_NAME)[0] == std::vector<dcgm_field_eid_t> { 0, 1 });
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::Go does not run eud when row remap failure and EUD-only is false")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd  = -1;
    nvvsCommon.failEarly  = false;
    nvvsCommon.configless = true;
    nvvsCommon.isEudOnly  = false;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0, 1 });

    Test testFirst(0, "plugin_a", "row_remap_failure_seed", "d", DCGM_FE_GPU, "category");
    TestParameters tpFirst;
    tpFirst.AddString(PS_PLUGIN_NAME, "plugin_a");
    testFirst.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpFirst);

    Test testEud(0, EUD_PLUGIN_NAME, EUD_PLUGIN_NAME, "d", DCGM_FE_GPU, "category");
    TestParameters tpEud;
    tpEud.AddString(PS_PLUGIN_NAME, EUD_PLUGIN_NAME);
    testEud.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpEud);

    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testFirst) == 0);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testEud) == 0);

    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetFailWithSkipsFromRowRemap("row_remap_failure_seed", { 0, 1 }, DCGM_FE_GPU, DCGM_FR_ROW_REMAP_FAILURE);
    mock->SetPassResult(EUD_PLUGIN_NAME);
    MockPluginLib *mockPtr = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(mockPtr->RunCount("row_remap_failure_seed") == 1);
    CHECK(mockPtr->RunCount(EUD_PLUGIN_NAME) == 0);
    CHECK(mockPtr->GetRunEntityIdSnapshots(EUD_PLUGIN_NAME).empty());
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::getTests and GetTestCategories are empty before loadPlugins")
{
    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    CHECK(tf.getTests().empty());
    CHECK(tf.GetTestCategories().empty());
}

SCENARIO_METHOD(TestFrameworkTestFixture, "TestFramework: skips versioned runtime libraries during plugin discovery")
{
    std::string const savedPluginPath = nvvsCommon.pluginPath;
    DcgmNs::Defer restorePluginPath([&] { nvvsCommon.pluginPath = savedPluginPath; });
    nvvsCommon.pluginPath = "/mock/plugins";

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    Cuda12DcgmSystem cuda12DcgmSystem;
    LibraryDiscoveryTestFramework tf(entitySets, dcgmOps, nvvsCommon, dcgmHandle, cuda12DcgmSystem);

    std::string const cudalessDir = "/mock/plugins/cudaless/";
    std::string const cuda12Dir   = "/mock/plugins/cuda12/";
    std::vector<std::string> const libraryNames {
        "libcublas.so.12",    "libcublas.so.12.9.2.10",
        "libcublasLt.so.12",  "libcublasLt.so.12.9.2.10",
        "libcurand.so.10",    "libcurand.so.10.3.10.19",
        "libcusparseLt.so.0", "libcusparseLt.so.0.8.1.1",
        "libcupti.so.12",     "libnccl.so.2",
        "libnccl.so.2.30.7",  "libDiagnostic.so.4",
    };

    char procExe[64];
    snprintf(procExe, sizeof(procExe), "/proc/%d/exe", getpid());
    tf.m_fileSystem.MockReadLink(procExe, "/fake/nvvs");

    struct stat secureFile = {};
    secureFile.st_uid      = 0;
    secureFile.st_gid      = 0;
    secureFile.st_mode     = S_IFREG | 0555;
    tf.m_fileSystem.MockStat("/fake/nvvs", secureFile);
    for (auto const &libraryName : libraryNames)
    {
        tf.m_fileSystem.MockStat("./" + libraryName, secureFile);
    }

    tf.m_fileSystem.MockIsDirectory("/mock/plugins", true);
    tf.m_fileSystem.MockListDirectory(cudalessDir, {});
    tf.m_fileSystem.MockListDirectory(cuda12Dir, libraryNames);
    tf.m_fileSystem.MockGetCurrentWorkingDirectory("/tmp/original");
    tf.m_fileSystem.MockChangeDirectory("/tmp/original", 0);
    tf.m_fileSystem.MockChangeDirectory(cudalessDir, 0);
    tf.m_fileSystem.MockChangeDirectory(cuda12Dir, 0);

    std::string const pluginCommonPath = cudalessDir + "libpluginCommon.so.4";
    static int dummyCommonHandle;
    tf.m_dynamicLibrary.MockOpenReturns(pluginCommonPath, &dummyCommonHandle);

    WHEN("the plugin directories are scanned")
    {
        tf.loadPlugins(nullptr);

        THEN("only the diagnostic plugin is registered")
        {
            auto const tests = tf.getTests();
            REQUIRE(tests.size() == 1);
            CHECK(tests[0]->GetPluginName() == "libDiagnostic.so.4");
        }
    }
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::loadPlugins registers tests from PushPlugin with mocked filesystem and dl loader")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.pluginPath = "/mock/plugins";

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);

    char procExe[64];
    snprintf(procExe, sizeof(procExe), "/proc/%d/exe", getpid());
    tf.m_fileSystem.MockReadLink(procExe, "/fake/nvvs");
    struct stat binSt = {};
    binSt.st_uid      = 0;
    binSt.st_gid      = 0;
    binSt.st_mode     = S_IFREG | 0755;
    tf.m_fileSystem.MockStat("/fake/nvvs", binSt);
    tf.m_fileSystem.MockIsDirectory("/mock/plugins", true);
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cudaless/", {});
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cuda11/", {});
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cuda12/", {});
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cuda13/", {});

    std::string const cudalessDir = std::string("/mock/plugins") + "/cudaless/";
    tf.m_fileSystem.MockGetCurrentWorkingDirectory("/tmp/original");
    tf.m_fileSystem.MockChangeDirectory("/tmp/original", 0);
    tf.m_fileSystem.MockChangeDirectory(cudalessDir, 0);

    std::string const pluginCommonPath = cudalessDir + "/libpluginCommon.so.4";
    static int dummyCommonHandle;
    tf.m_dynamicLibrary.MockOpenReturns(pluginCommonPath, &dummyCommonHandle);

    dcgmDiagPluginTest_t pt {};
    SafeCopyTo(pt.testName, "my_subtest");
    SafeCopyTo(pt.description, "desc");
    SafeCopyTo(pt.testCategory, "cat_a");
    pt.targetEntityGroup  = DCGM_FE_GPU;
    pt.numValidParameters = 0;

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->AddSupportedTest(pt);
    tf.PushPlugin(std::move(mock));

    tf.loadPlugins(nullptr);

    auto const tests = tf.getTests();
    REQUIRE(tests.size() == 1);
    CHECK(tests[0]->GetTestName() == "my_subtest");
    CHECK(tests[0]->GetPluginName() == "mock_plugin");

    auto const cats = tf.GetTestCategories();
    REQUIRE(cats.count("cat_a") == 1);
    CHECK(cats.at("cat_a").size() == 1);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::loadPlugins registers tests from multiple PushPlugin mocks")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.pluginPath = "/mock/plugins";

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);

    char procExe[64];
    snprintf(procExe, sizeof(procExe), "/proc/%d/exe", getpid());
    tf.m_fileSystem.MockReadLink(procExe, "/fake/nvvs");
    struct stat binSt = {};
    binSt.st_uid      = 0;
    binSt.st_gid      = 0;
    binSt.st_mode     = S_IFREG | 0755;
    tf.m_fileSystem.MockStat("/fake/nvvs", binSt);
    tf.m_fileSystem.MockIsDirectory("/mock/plugins", true);
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cudaless/", {});
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cuda11/", {});
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cuda12/", {});
    tf.m_fileSystem.MockListDirectory("/mock/plugins/cuda13/", {});

    std::string const cudalessDir = std::string("/mock/plugins") + "/cudaless/";
    tf.m_fileSystem.MockGetCurrentWorkingDirectory("/tmp/original");
    tf.m_fileSystem.MockChangeDirectory("/tmp/original", 0);
    tf.m_fileSystem.MockChangeDirectory(cudalessDir, 0);

    std::string const pluginCommonPath = cudalessDir + "/libpluginCommon.so.4";
    static int dummyCommonHandle;
    tf.m_dynamicLibrary.MockOpenReturns(pluginCommonPath, &dummyCommonHandle);

    dcgmDiagPluginTest_t ptA {};
    SafeCopyTo(ptA.testName, "alpha_subtest");
    SafeCopyTo(ptA.description, "a");
    SafeCopyTo(ptA.testCategory, "cat_a");
    ptA.targetEntityGroup  = DCGM_FE_GPU;
    ptA.numValidParameters = 0;

    dcgmDiagPluginTest_t ptB {};
    SafeCopyTo(ptB.testName, "beta_subtest");
    SafeCopyTo(ptB.description, "b");
    SafeCopyTo(ptB.testCategory, "cat_b");
    ptB.targetEntityGroup  = DCGM_FE_GPU;
    ptB.numValidParameters = 0;

    auto mockA = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mockA->SetPluginName("alpha_plugin");
    mockA->AddSupportedTest(ptA);

    auto mockB = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mockB->SetPluginName("beta_plugin");
    mockB->AddSupportedTest(ptB);

    tf.PushPlugin(std::move(mockA));
    tf.PushPlugin(std::move(mockB));

    tf.loadPlugins(nullptr);

    auto const tests = tf.getTests();
    REQUIRE(tests.size() == 2);

    Test *alphaTest = nullptr;
    Test *betaTest  = nullptr;
    for (auto *t : tests)
    {
        if (t->GetTestName() == "alpha_subtest")
        {
            alphaTest = t;
        }
        if (t->GetTestName() == "beta_subtest")
        {
            betaTest = t;
        }
    }
    REQUIRE(alphaTest != nullptr);
    REQUIRE(betaTest != nullptr);
    CHECK(alphaTest->GetPluginIndex() == 0);
    CHECK(betaTest->GetPluginIndex() == 1);
    CHECK(alphaTest->GetPluginName() == "alpha_plugin");
    CHECK(betaTest->GetPluginName() == "beta_plugin");

    auto const cats = tf.GetTestCategories();
    REQUIRE(cats.count("cat_a") == 1);
    REQUIRE(cats.count("cat_b") == 1);
    CHECK(cats.at("cat_a").size() == 1);
    CHECK(cats.at("cat_b").size() == 1);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go invokes the correct mock plugin by plugin index")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });

    Test test0(0, "alpha_plugin", "run_on_first", "d", DCGM_FE_GPU, "category");
    TestParameters tp0;
    tp0.AddString(PS_PLUGIN_NAME, "alpha_plugin");
    test0.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp0);

    Test test1(1, "beta_plugin", "run_on_second", "d", DCGM_FE_GPU, "category");
    TestParameters tp1;
    tp1.AddString(PS_PLUGIN_NAME, "beta_plugin");
    test1.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp1);

    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &test0) == 0);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &test1) == 0);

    entitySets.push_back(std::move(gpu));

    auto mockA = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mockA->SetPluginName("alpha_plugin");
    mockA->SetPassResult("run_on_first");
    MockPluginLib *const ptrA = mockA.get();

    auto mockB = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mockB->SetPluginName("beta_plugin");
    mockB->SetPassResult("run_on_second");
    MockPluginLib *const ptrB = mockB.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mockA));
    tf.PushPlugin(std::move(mockB));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(ptrA->RunCount("run_on_first") == 1);
    CHECK(ptrA->RunCount("run_on_second") == 0);
    CHECK(ptrB->RunCount("run_on_second") == 1);
    CHECK(ptrB->RunCount("run_on_first") == 0);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go rejects plugin index past the last PushPlugin mock")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });

    Test test(2, "beta_plugin", "out_of_range", "d", DCGM_FE_GPU, "category");
    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, "beta_plugin");
    test.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &test) == 0);

    entitySets.push_back(std::move(gpu));

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    auto mockA = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    auto mockB = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mockA->SetPluginName("alpha_plugin");
    mockB->SetPluginName("beta_plugin");
    tf.PushPlugin(std::move(mockA));
    tf.PushPlugin(std::move(mockB));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    auto const &diag = tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>();
    REQUIRE(diag.numErrors == 1);
    CHECK(diag.errors[0].testId == DCGM_DIAG_RESPONSE_SYSTEM_ERROR);
    CHECK(diag.errors[0].code == static_cast<unsigned int>(DCGM_ST_GENERIC_ERROR));
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::GetCompareName normalizes spaces and case")
{
    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    CHECK(tf.GetCompareName("My Test_Name", false) == "my_test_name");
    CHECK(tf.GetCompareName("MY_TEST_NAME", true) == "my test name");
    CHECK(tf.GetCompareName("AlreadyLower", false) == "alreadylower");
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::GetSubtestParameters includes software entry with common parameters")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    std::map<std::string, std::vector<dcgmDiagPluginParameterInfo_t>> const parms = tf.GetSubtestParameters();
    REQUIRE(parms.count("software") == 1);

    auto const &sw = parms.at("software");
    REQUIRE_FALSE(sw.empty());

    bool foundPersistence = false;
    bool foundSuiteLevel  = false;
    for (auto const &p : sw)
    {
        if (std::string_view(p.parameterName) == SW_STR_REQUIRE_PERSISTENCE)
        {
            foundPersistence = true;
        }
        if (std::string_view(p.parameterName) == PS_SUITE_LEVEL)
        {
            foundSuiteLevel = true;
        }
    }
    CHECK(foundPersistence);
    CHECK(foundSuiteLevel);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::SetDiagResponseVersion rejects unknown version")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    CHECK(tf.SetDiagResponseVersion(0x55665566u) == DCGM_ST_GENERIC_ERROR);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::SetDiagResponseVersion cannot be set twice")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    CHECK(tf.SetDiagResponseVersion(dcgmDiagResponse_version11) == DCGM_ST_GENERIC_ERROR);
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::Go with empty entity sets completes without invoking hardware plugins")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    std::unique_ptr<FILE, decltype(&std::fclose)> channel(std::tmpfile(), &std::fclose);
    if (channel == nullptr)
    {
        SKIP("Unable to create a temporary file for the diagnostic channel.");
    }
    nvvsCommon.channelFd = fileno(channel.get());

    auto mock                      = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    MockPluginLib *const pluginLib = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    tf.CreateSoftwarePluginFrameworks(entitySets);
    CHECK_NOTHROW(tf.Go(entitySets));

    CHECK(pluginLib->TotalRunCalls() == 0);
    CHECK(tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>().numTests == 0);

    std::rewind(channel.get());
    std::uint32_t firstFrameSize = 0;
    REQUIRE(std::fread(&firstFrameSize, sizeof(firstFrameSize), 1, channel.get()) == 1);
    CHECK(firstFrameSize == sizeof(dcgmDiagResponse_v12));
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::Go runs hardware tests on CpuSet without GPU software plugin path")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    std::unique_ptr<FILE, decltype(&std::fclose)> channel(std::tmpfile(), &std::fclose);
    if (channel == nullptr)
    {
        SKIP("Unable to create a temporary file for the diagnostic channel.");
    }
    nvvsCommon.channelFd = fileno(channel.get());

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    auto cpu = std::make_unique<CpuSet>();
    cpu->AddEntityId(0);

    Test test(0, "plugin_a", "cpu_hw_test", "d", DCGM_FE_CPU, "category");
    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, "plugin_a");
    test.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp);
    REQUIRE(cpu->AddTestObject(HARDWARE_TEST_OBJS, &test) == 0);

    entitySets.push_back(std::move(cpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetPassResult("cpu_hw_test");
    MockPluginLib *const pluginLib = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(pluginLib->RunCount("cpu_hw_test") == 1);
    CHECK(tf.m_softwarePluginFrameworks.empty());

    auto const &diag = tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>();
    CHECK(diag.numTests == 1);
    for (unsigned int i = 0; i < diag.numTests; ++i)
    {
        CHECK(std::string_view(diag.tests[i].name) != SW_PLUGIN_NAME);
    }

    std::rewind(channel.get());
    std::uint32_t firstFrameSize = 0;
    REQUIRE(std::fread(&firstFrameSize, sizeof(firstFrameSize), 1, channel.get()) == 1);
    REQUIRE(firstFrameSize == sizeof(dcgmDiagStatus_v1));
    dcgmDiagStatus_v1 status {};
    REQUIRE(std::fread(&status, sizeof(status), 1, channel.get()) == 1);
    CHECK(std::string_view(status.testName) == "cpu_hw_test");
    CHECK(status.totalTests == 1);
    CHECK(status.completedTests == 1);

    std::uint32_t finalFrameSize = 0;
    REQUIRE(std::fread(&finalFrameSize, sizeof(finalFrameSize), 1, channel.get()) == 1);
    CHECK(finalFrameSize == sizeof(dcgmDiagResponse_v12));
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go runs software stack and hardware on GpuSet")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    std::unique_ptr<FILE, decltype(&std::fclose)> channel(std::tmpfile(), &std::fclose);
    if (channel == nullptr)
    {
        SKIP("Unable to create a temporary file for the diagnostic channel.");
    }
    nvvsCommon.channelFd = fileno(channel.get());

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });

    Test test(0, "plugin_a", "gpu_hw_only", "d", DCGM_FE_GPU, "category");
    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, "plugin_a");
    test.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &test) == 0);

    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetPassResult("gpu_hw_only");
    MockPluginLib *const pluginLib = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(pluginLib->RunCount("gpu_hw_only") == 1);
    REQUIRE(tf.m_softwarePluginFrameworks.size() == 1);
    CHECK(tf.m_softwarePluginFrameworks[0]->GetRunCount() == 1);

    std::rewind(channel.get());
    std::uint32_t firstFrameSize = 0;
    REQUIRE(std::fread(&firstFrameSize, sizeof(firstFrameSize), 1, channel.get()) == 1);
    REQUIRE(firstFrameSize == sizeof(dcgmDiagStatus_v1));
    dcgmDiagStatus_v1 status {};
    REQUIRE(std::fread(&status, sizeof(status), 1, channel.get()) == 1);
    CHECK(std::string_view(status.testName) == SW_PLUGIN_NAME);
    CHECK(status.totalTests == 2);
    CHECK(status.completedTests == 1);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go runs hardware and integration tests on GpuSet")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });

    TestParameters tp;
    tp.AddString(PS_PLUGIN_NAME, "plugin_a");

    Test testHw(0, "plugin_a", "gpu_hw_multi", "d", DCGM_FE_GPU, "category");
    testHw.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tp);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testHw) == 0);

    Test testInt(0, "plugin_a", "gpu_integ_multi", "d", DCGM_FE_GPU, "category");
    testInt.pushArgVectorElement(Test::NVVS_CLASS_INTEGRATION, &tp);
    REQUIRE(gpu->AddTestObject(INTEGRATION_TEST_OBJS, &testInt) == 0);

    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetPassResult("gpu_hw_multi");
    mock->SetPassResult("gpu_integ_multi");
    MockPluginLib *const pluginLib = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(pluginLib->RunCount("gpu_hw_multi") == 1);
    CHECK(pluginLib->RunCount("gpu_integ_multi") == 1);
    CHECK(pluginLib->TotalRunCalls() == 2);
    REQUIRE(tf.m_softwarePluginFrameworks.size() == 1);
    CHECK(tf.m_softwarePluginFrameworks[0]->GetRunCount() == 1);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go runs software on GpuSet without hardware tests")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });
    entitySets.push_back(std::move(gpu));

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    REQUIRE(tf.m_softwarePluginFrameworks.size() == 1);
    CHECK(tf.m_softwarePluginFrameworks[0]->GetRunCount() == 1);
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::Go aggregates tests across CpuSet and GpuSet entity sets")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });

    auto cpu = std::make_unique<CpuSet>();
    cpu->AddEntityId(0);
    Test testCpu(0, "plugin_a", "cpu_agg", "d", DCGM_FE_CPU, "category");
    TestParameters tpCpu;
    tpCpu.AddString(PS_PLUGIN_NAME, "plugin_a");
    testCpu.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpCpu);
    REQUIRE(cpu->AddTestObject(HARDWARE_TEST_OBJS, &testCpu) == 0);
    entitySets.push_back(std::move(cpu));

    auto gpu = MakeGpuSetWithFakeGpus({ 1 });
    Test testGpu(0, "plugin_a", "gpu_agg", "d", DCGM_FE_GPU, "category");
    TestParameters tpGpu;
    tpGpu.AddString(PS_PLUGIN_NAME, "plugin_a");
    testGpu.pushArgVectorElement(Test::NVVS_CLASS_HARDWARE, &tpGpu);
    REQUIRE(gpu->AddTestObject(HARDWARE_TEST_OBJS, &testGpu) == 0);
    entitySets.push_back(std::move(gpu));

    auto mock = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    mock->SetPassResult("cpu_agg");
    mock->SetPassResult("gpu_agg");
    MockPluginLib *const pluginLib = mock.get();

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    tf.PushPlugin(std::move(mock));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.Go(entitySets);

    CHECK(pluginLib->RunCount("cpu_agg") == 1);
    CHECK(pluginLib->RunCount("gpu_agg") == 1);
    CHECK(pluginLib->TotalRunCalls() == 2);
    REQUIRE(tf.m_softwarePluginFrameworks.size() == 1);
    CHECK(tf.m_softwarePluginFrameworks[0]->GetRunCount() == 1);
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::RunSoftwarePlugin does not invoke SoftwarePluginFramework when no GPU entity sets")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    dcgmDiagPluginAttr_v1 const pluginAttr { .pluginId = 7 };

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.RunSoftwarePlugin(entitySets, &pluginAttr);

    CHECK(tf.m_softwarePluginFrameworks.empty());
}

TEST_CASE_METHOD(TestFrameworkTestFixture, "TestFramework::RunSoftwarePlugin skips non-GPU entity sets")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    entitySets.push_back(std::make_unique<CpuSet>());

    dcgmDiagPluginAttr_v1 const pluginAttr { .pluginId = 8 };
    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.RunSoftwarePlugin(entitySets, &pluginAttr);

    CHECK(tf.m_softwarePluginFrameworks.empty());
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::RunSoftwarePlugin runs software stack once per GPU entity set")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpuA = MakeGpuSetWithFakeGpus({ 0 });
    entitySets.push_back(std::move(gpuA));

    auto gpuB = MakeGpuSetWithFakeGpus({ 1 });
    entitySets.push_back(std::move(gpuB));

    dcgmDiagPluginAttr_v1 const pluginAttr { .pluginId = 99 };
    dcgmDiagEntityResults_v2 entityResults {};
    REQUIRE(tf.m_diagResponse.SetSoftwareTestResult("Denylist", NVVS_RESULT_PASS, entityResults) == DCGM_ST_OK);
    tf.m_diagResponse.IncreaseNumTests();
    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.RunSoftwarePlugin(entitySets, &pluginAttr);

    auto const &created = tf.m_softwarePluginFrameworks;
    REQUIRE(created.size() == 2);
    CHECK(created[0]->GetRunCount() == 1);
    CHECK(created[1]->GetRunCount() == 1);
    REQUIRE(created[1]->GetLastPluginId().has_value());
    CHECK(created[1]->GetLastPluginId().value() == 99);
    auto const &response = tf.m_diagResponse.ConstResponse<dcgmDiagResponse_v12>();
    REQUIRE(response.numInfo == 1);
    CHECK(DcgmNs::IsDiagTestRuntimeInfo(response.info[0]));
    CHECK(std::string_view(response.tests[response.info[0].testId].name) == SW_PLUGIN_NAME);
}

TEST_CASE_METHOD(TestFrameworkTestFixture,
                 "TestFramework::RunSoftwarePlugin completes when mock software stack reports errors")
{
    DcgmLoggingInit("-", DcgmLoggingSeverityError, DcgmLoggingSeverityNone);

    nvvsCommon.channelFd = -1;

    dcgmDiagError_v1 err {};
    err.code = 42;

    MockTestFramework tf(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(tf.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpu = MakeGpuSetWithFakeGpus({ 0 });
    entitySets.push_back(std::move(gpu));

    tf.CreateSoftwarePluginFrameworks(entitySets);
    tf.m_softwarePluginFrameworks[0]->SetInjectedErrors({ err });

    dcgmDiagPluginAttr_v1 const pluginAttr { .pluginId = 0 };
    tf.RunSoftwarePlugin(entitySets, &pluginAttr);

    auto const &created = tf.m_softwarePluginFrameworks;
    REQUIRE(created.size() == 1);
    CHECK(created[0]->GetRunCount() == 1);
    REQUIRE(created[0]->GetErrors().size() == 1);
    CHECK(created[0]->GetErrors()[0].code == 42);
}

SCENARIO_METHOD(TestFrameworkTestFixture, "TestFramework: a failed thermal status suppresses the final response")
{
    using namespace DcgmNs::Nvvs;
    ScopedAtomic stopGuard(main_should_stop, 0);
    bool const thermalStop = GENERATE(false, true);
    bool const failStatus  = GENERATE(false, true);
    CAPTURE(thermalStop, failStatus);
    struct RecordingChannel
    {
        bool failStatus;
        std::vector<unsigned int> attemptedVersions;
        std::vector<unsigned int> deliveredVersions;

        bool Write(std::span<char const> bytes)
        {
            unsigned int version = 0;
            REQUIRE(bytes.size() >= sizeof(version));
            std::memcpy(&version, bytes.data(), sizeof(version));
            attemptedVersions.push_back(version);
            if (failStatus && version == c_runStatusVersion1)
            {
                // Later writes would succeed, so the test detects a response sent after the failure.
                return false;
            }
            deliveredVersions.push_back(version);
            return true;
        }
    } channel { failStatus, {}, {} };
    std::vector<std::unique_ptr<EntitySet>> entitySets;
    nvvsCommon.channelFd = 42;
    MockTestFramework framework(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(framework.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    if (thermalStop)
    {
        RequestStop(StopReason::GpuTemperature);
    }

    framework.Go(entitySets, channel);

    std::vector<unsigned int> expectedAttempts;
    std::vector<unsigned int> expectedDelivered;
    if (thermalStop)
    {
        expectedAttempts.push_back(c_runStatusVersion1);
        if (!failStatus)
        {
            expectedDelivered.push_back(c_runStatusVersion1);
        }
    }
    if (!thermalStop || !failStatus)
    {
        expectedAttempts.push_back(dcgmDiagResponse_version12);
        expectedDelivered.push_back(dcgmDiagResponse_version12);
    }
    CHECK(channel.attemptedVersions == expectedAttempts);
    CHECK(channel.deliveredVersions == expectedDelivered);
}

SCENARIO_METHOD(TestFrameworkTestFixture,
                "TestFramework: GPU temperature exemptions run only requested CPU and NIC tests")
{
    using namespace DcgmNs::Nvvs;
    ScopedAtomic stopGuard(main_should_stop, 0);
    bool const configless         = GENERATE(false, true);
    bool const failEarly          = GENERATE(false, true);
    bool const thermalStop        = GENERATE(false, true);
    bool const externalStop       = GENERATE(false, true);
    bool const includeExemptTests = GENERATE(false, true);
    bool const emptyNicEntityList = GENERATE(false, true);
    bool const failCpuEud         = GENERATE(false, true);
    CAPTURE(configless, failEarly, thermalStop, externalStop, includeExemptTests, emptyNicEntityList, failCpuEud);
    ScopedFd channel(memfd_create("nvvs-thermal-status", MFD_CLOEXEC));
    nvvsCommon.channelFd  = channel.Get();
    nvvsCommon.configless = configless;
    nvvsCommon.failEarly  = failEarly;

    std::vector<std::unique_ptr<EntitySet>> entitySets;
    DcgmNs::Defer release([&] { ReleaseEntitySets(entitySets); });
    auto gpuSet = MakeGpuSetWithFakeGpus({ 0, 1 });
    auto cpuSet = std::make_unique<CpuSet>();
    cpuSet->AddEntityId(4);
    auto nicSet = std::make_unique<EntitySet>(DCGM_FE_CONNECTX);
    if (!emptyNicEntityList)
    {
        nicSet->AddEntityId(17);
    }
    Test first(0, "plugin", "first", "d", DCGM_FE_GPU, "category");
    Test laterGpu(0, "plugin", "later_gpu", "d", DCGM_FE_GPU, "category");
    Test gpuEud(0, EUD_PLUGIN_NAME, EUD_PLUGIN_NAME, "d", DCGM_FE_GPU, "category");
    Test cpuEud(0, EUD_PLUGIN_NAME, CPU_EUD_TEST_NAME, "d", DCGM_FE_CPU, "category");
    Test cpuSdc(0, CPU_SDC_PLUGIN_NAME, CPU_SDC_PLUGIN_NAME, "d", DCGM_FE_CPU, "category");
    Test nicEud(0, NIC_EUD_PLUGIN_NAME, NIC_EUD_PLUGIN_NAME, "d", DCGM_FE_CONNECTX, "category");
    Test laterCpu(0, "other_cpu_plugin", "other_cpu_test", "d", DCGM_FE_CPU, "category");
    std::array<TestParameters, 7> parameters;
    std::array<Test *, 7> tests { &first, &laterGpu, &gpuEud, &cpuEud, &cpuSdc, &nicEud, &laterCpu };
    for (size_t i = 0; i < tests.size(); ++i)
    {
        parameters[i].AddString(PS_PLUGIN_NAME, tests[i]->GetPluginName());
        tests[i]->pushArgVectorElement(i == 1 ? Test::NVVS_CLASS_INTEGRATION : Test::NVVS_CLASS_HARDWARE,
                                       &parameters[i]);
    }
    REQUIRE(gpuSet->AddTestObject(HARDWARE_TEST_OBJS, &first) == 0);
    REQUIRE(gpuSet->AddTestObject(INTEGRATION_TEST_OBJS, &laterGpu) == 0);
    REQUIRE(gpuSet->AddTestObject(HARDWARE_TEST_OBJS, &gpuEud) == 0);
    if (includeExemptTests)
    {
        REQUIRE(cpuSet->AddTestObject(HARDWARE_TEST_OBJS, &cpuEud) == 0);
        REQUIRE(cpuSet->AddTestObject(HARDWARE_TEST_OBJS, &cpuSdc) == 0);
        REQUIRE(nicSet->AddTestObject(HARDWARE_TEST_OBJS, &nicEud) == 0);
    }
    REQUIRE(cpuSet->AddTestObject(HARDWARE_TEST_OBJS, &laterCpu) == 0);
    entitySets.push_back(std::move(gpuSet));
    entitySets.push_back(std::move(cpuSet));
    entitySets.push_back(std::move(nicSet));

    auto plugin = std::make_unique<MockPluginLib>(dcgmOps, nvvsCommon);
    auto *mock  = plugin.get();
    dcgmDiagEntityResults_v2 firstResults {};
    firstResults.numResults        = 1;
    firstResults.results[0].entity = { DCGM_FE_GPU, 0 };
    firstResults.results[0].result = DCGM_DIAG_RESULT_FAIL;
    firstResults.numErrors         = 1;
    firstResults.errors[0].entity  = { DCGM_FE_GPU, 0 };
    firstResults.errors[0].code    = thermalStop ? DCGM_FR_TEMP_VIOLATION : DCGM_FR_INTERNAL;
    mock->SetFailResult("first");
    mock->SetEntityResults("first", firstResults);
    mock->SetRunCallback("first", [=] {
        if (thermalStop)
        {
            RequestStop(StopReason::GpuTemperature);
        }
        if (externalStop)
        {
            RequestStop(StopReason::ExternalCancellation);
        }
    });
    for (auto const *test : { &laterGpu, &gpuEud, &cpuEud, &cpuSdc, &nicEud, &laterCpu })
    {
        dcgmDiagEntityResults_v2 results {};
        results.numResults        = 1;
        auto const group          = test->GetTargetEntityGroup();
        auto const entityId       = group == DCGM_FE_CPU ? 4U : group == DCGM_FE_CONNECTX ? 17U : 0U;
        results.results[0].entity = { group, entityId };
        bool const shouldFail     = failCpuEud && test == &cpuEud;
        results.results[0].result = shouldFail ? DCGM_DIAG_RESULT_FAIL : DCGM_DIAG_RESULT_PASS;
        mock->SetEntityResults(test->GetTestName(), results);
        if (shouldFail)
        {
            mock->SetFailResult(test->GetTestName());
        }
        else
        {
            mock->SetPassResult(test->GetTestName());
        }
    }
    MockTestFramework framework(dcgmOps, nvvsCommon, dcgmHandle, dcgmSystem);
    REQUIRE(framework.SetDiagResponseVersion(dcgmDiagResponse_version12) == DCGM_ST_OK);
    framework.PushPlugin(std::move(plugin));
    framework.CreateSoftwarePluginFrameworks(entitySets);
    framework.Go(entitySets);
    bool const runOthers      = !thermalStop && !externalStop && configless && !failEarly;
    bool const runExemptTests = includeExemptTests && !externalStop && (thermalStop || runOthers);
    bool const runAfterCpuEud = runExemptTests && !(failCpuEud && (!configless || failEarly));
    CHECK(mock->RunCount("first") == 1);
    CHECK(mock->RunCount("later_gpu") == static_cast<unsigned>(runOthers));
    CHECK(mock->RunCount(EUD_PLUGIN_NAME) == static_cast<unsigned>(runOthers));
    CHECK(mock->RunCount(CPU_EUD_TEST_NAME) == static_cast<unsigned>(runExemptTests));
    CHECK(mock->RunCount(CPU_SDC_PLUGIN_NAME) == static_cast<unsigned>(runAfterCpuEud));
    CHECK(mock->RunCount(NIC_EUD_PLUGIN_NAME) == static_cast<unsigned>(runAfterCpuEud));
    CHECK(mock->RunCount("other_cpu_test")
          == static_cast<unsigned>(runOthers && (!includeExemptTests || runAfterCpuEud)));
    if (runAfterCpuEud)
    {
        auto const &nicEntities = mock->GetRunEntityIdSnapshots(NIC_EUD_PLUGIN_NAME);
        REQUIRE(nicEntities.size() == 1);
        auto const expectedEntities
            = emptyNicEntityList ? std::vector<dcgm_field_eid_t> {} : std::vector<dcgm_field_eid_t> { 17 };
        CHECK(nicEntities.front() == expectedEntities);
    }


    auto response   = std::make_unique<dcgmDiagResponse_v12>();
    auto const blob = framework.m_diagResponse.RawBinaryBlob();
    REQUIRE(blob.size() == sizeof(*response));
    std::memcpy(response.get(), blob.data(), blob.size());
    auto const channelSize = lseek(channel.Get(), 0, SEEK_END);
    REQUIRE(channelSize > 0);
    REQUIRE(lseek(channel.Get(), 0, SEEK_SET) == 0);
    std::vector<char> channelData(static_cast<size_t>(channelSize));
    REQUIRE(read(channel.Get(), channelData.data(), channelData.size()) == channelSize);
    std::span<char const> frames(channelData);
    unsigned runStatusFrames = 0;
    unsigned responseFrames  = 0;
    unsigned completedTests  = 0;
    while (!frames.empty())
    {
        unsigned frameSize = 0;
        REQUIRE(frames.size() >= sizeof(frameSize));
        std::memcpy(&frameSize, frames.data(), sizeof(frameSize));
        frames = frames.subspan(sizeof(frameSize));
        REQUIRE(frames.size() >= frameSize);
        REQUIRE(frameSize >= sizeof(unsigned));
        auto const frame = frames.first(frameSize);
        unsigned version = 0;
        std::memcpy(&version, frame.data(), sizeof(version));
        if (version == c_runStatusVersion1)
        {
            REQUIRE(frameSize == sizeof(RunStatus_v1));
            RunStatus_v1 status {};
            std::memcpy(&status, frame.data(), sizeof(status));
            CHECK(status.gpuTemperatureStop == 1);
            ++runStatusFrames;
        }
        else if (version == dcgmDiagStatus_version1)
        {
            REQUIRE(frameSize == sizeof(dcgmDiagStatus_v1));
            dcgmDiagStatus_v1 status {};
            std::memcpy(&status, frame.data(), sizeof(status));
            CHECK(status.completedTests > completedTests);
            CHECK(status.completedTests <= status.totalTests);
            completedTests = status.completedTests;
            std::string_view const name(status.testName);
            if ((name == "later_gpu" || name == EUD_PLUGIN_NAME || name == "other_cpu_test") && !runOthers)
            {
                CHECK(status.errorCode == DCGM_FR_TEST_SKIPPED);
            }
            if (CanRunAfterGpuTemperatureStop(name) && !(name == CPU_EUD_TEST_NAME ? runExemptTests : runAfterCpuEud))
            {
                CHECK(status.errorCode == DCGM_FR_TEST_SKIPPED);
            }
        }
        else
        {
            CHECK(version == dcgmDiagResponse_version12);
            REQUIRE(frameSize == blob.size());
            CHECK(std::memcmp(frame.data(), blob.data(), blob.size()) == 0);
            ++responseFrames;
        }
        frames = frames.subspan(frameSize);
    }
    CHECK(runStatusFrames == static_cast<unsigned>(thermalStop));
    CHECK(responseFrames == 1);

    for (unsigned i = 0; i < response->numTests; ++i)
    {
        auto const &test = response->tests[i];
        std::string_view const name(test.name);
        if (name == "first")
        {
            CHECK(test.result == DCGM_DIAG_RESULT_FAIL);
            REQUIRE(test.numErrors == 1);
            CHECK(response->errors[test.errorIndices[0]].code == firstResults.errors[0].code);
            CHECK(response->errors[test.errorIndices[0]].entity.entityId == 0);
        }
        else if (name == "later_gpu" || name == EUD_PLUGIN_NAME || name == "other_cpu_test")
        {
            bool const ran = runOthers && (name != "other_cpu_test" || !includeExemptTests || runAfterCpuEud);
            CHECK(test.result == (ran ? DCGM_DIAG_RESULT_PASS : DCGM_DIAG_RESULT_SKIP));
        }
        else if (CanRunAfterGpuTemperatureStop(name))
        {
            bool const ran    = name == CPU_EUD_TEST_NAME ? runExemptTests : runAfterCpuEud;
            auto const result = name == CPU_EUD_TEST_NAME && failCpuEud ? DCGM_DIAG_RESULT_FAIL : DCGM_DIAG_RESULT_PASS;
            CHECK(test.result == (ran ? result : DCGM_DIAG_RESULT_SKIP));
        }
    }
}

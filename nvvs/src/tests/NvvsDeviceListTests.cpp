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

#include <catch2/catch_all.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <MockDcgmOps.h>
#include <NvvsDeviceList.h>

#include <DcgmError.h>
#include <DcgmOpsAnyUniquePtr.hpp>
#include <Plugin.h>
#include <dcgm_structs.h>

class UnitTestPlugin : public Plugin
{
public:
    explicit UnitTestPlugin(DcgmNs::DcgmOpsAnyUniquePtr dcgmOps)
        : Plugin(dcgmOps.AsAnyRef())
        , m_dcgmOpsUnique(std::move(dcgmOps))
    {}

    void Go(std::string const & /* testName */,
            dcgmDiagPluginEntityList_v1 const * /* entityInfo */,
            unsigned int /* numParameters */,
            dcgmDiagPluginTestParameter_t const * /* testParameters */) override
    {}

private:
    DcgmNs::DcgmOpsAnyUniquePtr m_dcgmOpsUnique;
};

class NvvsDeviceMock : public NvvsDeviceBase
{
public:
    explicit NvvsDeviceMock(int restoreResult = 1)
        : m_restoreResult(restoreResult)
    {}

    int Init(std::string const & /* testName */, unsigned int gpuId) override
    {
        m_gpuId = gpuId;
        return 0;
    }

    int RestoreState(std::string const & /* testName */) override
    {
        return m_restoreResult;
    }

    unsigned int GetGpuId() override
    {
        return m_gpuId;
    }

private:
    unsigned int m_gpuId {};
    int m_restoreResult {};
};

class NvvsDeviceListTest : public NvvsDeviceList
{
public:
    NvvsDeviceListTest(Plugin *plugin, DcgmNs::DcgmOpsAnyRef dcgmOps, dcgmHandle_t handle)
        : NvvsDeviceList(plugin, dcgmOps, handle)
    {}

    void AddMockedDevice(std::string const &testName, unsigned int gpuId, int restoreResult = 1)
    {
        std::unique_ptr<NvvsDeviceMock> nvvsDeviceMock = std::make_unique<NvvsDeviceMock>(restoreResult);
        nvvsDeviceMock->Init(testName, gpuId);
        m_devices.push_back(std::move(nvvsDeviceMock));
    }
};

struct NvvsDeviceListTestFixture
{
    NvvsDeviceListTestFixture()
        : mockDcgmOpsUnique(std::make_unique<DcgmNs::MockDcgmOps>())
        , mockDcgmOps(mockDcgmOpsUnique.get())
        , dcgmOps(*mockDcgmOps)
        , plugin(std::move(mockDcgmOpsUnique))
    {}

    std::unique_ptr<DcgmNs::MockDcgmOps> mockDcgmOpsUnique;
    DcgmNs::MockDcgmOps *mockDcgmOps;
    DcgmNs::DcgmOpsAnyRef dcgmOps;
    UnitTestPlugin plugin;
};

TEST_CASE_METHOD(NvvsDeviceListTestFixture,
                 "NvvsDeviceList: RestoreState, negative test for DCGM_FR_HAD_TO_RESTORE_STATE")
{
    NvvsDeviceListTest ndl(&plugin, dcgmOps, mockDcgmOps->m_handleId);

    std::string testName = "NvvsDeviceList_Negative_Test";

    auto pEntityList = std::make_unique<dcgmDiagPluginEntityList_v1>();

    dcgmDiagPluginEntityList_v1 &entityList = *(pEntityList.get());

    dcgmGroupEntityPair_t entity0 = { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
    dcgmGroupEntityPair_t entity1 = { .entityGroupId = DCGM_FE_GPU, .entityId = 1 };

    entityList.numEntities        = 2;
    entityList.entities[0].entity = entity0;
    entityList.entities[1].entity = entity1;

    plugin.InitializeForEntityList(testName, entityList);

    std::stringstream ss;
    size_t numEntities = pEntityList->numEntities;
    if (numEntities > std::size(pEntityList->entities))
        numEntities = std::size(pEntityList->entities);
    for (size_t i = 0; i < numEntities; i++)
    {
        ndl.AddMockedDevice(testName, pEntityList->entities[i].entity.entityId);
        if (i > 0)
            ss << ",";
        ss << " " << pEntityList->entities[i].entity.entityId;
    }

    int ret = ndl.RestoreState(testName, true);

    REQUIRE(ret == 1);

    DcgmError expectedError { DcgmError::GpuIdTag::Unknown };

    DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_HAD_TO_RESTORE_STATE, expectedError, ss.str().c_str());

    // The error is not entity specific
    nvvsPluginEntityErrors_t errorsPerEntity = plugin.GetEntityErrors(testName);

    unsigned int count { 0 };
    for (auto const &[entityPair, diagErrors] : errorsPerEntity)
    {
        // Make sure the error is not entity specific
        if (entityPair.entityGroupId == DCGM_FE_NONE)
        {
            REQUIRE(diagErrors.size() == 1);
            REQUIRE(diagErrors[0].entity.entityGroupId == DCGM_FE_NONE);
            REQUIRE(std::string(diagErrors[0].msg) == expectedError.GetMessage());
            count++;
        }
        else
        {
            REQUIRE(diagErrors.size() == 0);
        }
    }
    // Make sure the map has only one entity with entityGroupId == DCGM_FE_NONE
    REQUIRE(count == 1);
}

TEST_CASE_METHOD(NvvsDeviceListTestFixture, "NvvsDeviceList: RestoreState and reporting edge cases")
{
    std::string const testName = "NvvsDeviceList_Edge_Test";

    SECTION("RestoreState ignores changed devices when failOnRestore is false")
    {
        NvvsDeviceListTest ndl(nullptr, dcgmOps, mockDcgmOps->m_handleId);
        ndl.AddMockedDevice(testName, 0, 1);
        ndl.AddMockedDevice(testName, 1, 0);

        REQUIRE(ndl.RestoreState(testName, false) == 0);
    }

    SECTION("RestoreState succeeds when no device changed")
    {
        NvvsDeviceListTest ndl(nullptr, dcgmOps, mockDcgmOps->m_handleId);
        ndl.AddMockedDevice(testName, 0, 0);

        REQUIRE(ndl.RestoreState(testName, true) == 0);
    }

    SECTION("Init rejects repeated initialization")
    {
        NvvsDeviceListTest ndl(nullptr, dcgmOps, mockDcgmOps->m_handleId);
        ndl.AddMockedDevice(testName, 0, 0);

        REQUIRE(ndl.Init(testName, { 1 }) == -1);
    }

    SECTION("RecordWarning without plugin throws only when requested")
    {
        NvvsDeviceList ndl(nullptr, dcgmOps, mockDcgmOps->m_handleId);
        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, "warning");

        REQUIRE_NOTHROW(ndl.RecordWarning(testName, d, 0));
        REQUIRE_THROWS_MATCHES(ndl.RecordWarning(testName, d, 1),
                               std::runtime_error,
                               Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("warning")));
    }

    SECTION("RecordInfo and RecordWarning forward to plugin")
    {
        NvvsDeviceList ndl(&plugin, dcgmOps, mockDcgmOps->m_handleId);

        auto entityList                = std::make_unique<dcgmDiagPluginEntityList_v1>();
        entityList->numEntities        = 1;
        entityList->entities[0].entity = { .entityGroupId = DCGM_FE_GPU, .entityId = 0 };
        plugin.InitializeForEntityList(testName, *entityList);

        REQUIRE_NOTHROW(ndl.RecordInfo(testName, "device info"));

        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, "plugin warning");
        ndl.RecordWarning(testName, d, 1);

        auto errors = plugin.GetEntityErrors(testName);
        REQUIRE(errors[{ DCGM_FE_NONE, 0 }].size() == 1);
        REQUIRE(plugin.GetResult(testName) == NVVS_RESULT_FAIL);
    }
}

TEST_CASE_METHOD(NvvsDeviceListTestFixture, "NvvsDevice: constructor defaults and warning behavior")
{
    std::string const testName = "NvvsDevice_Edge_Test";

    SECTION("constructor starts with invalid GPU id")
    {
        NvvsDevice device(nullptr, dcgmOps, mockDcgmOps->m_handleId);
        REQUIRE(device.GetGpuId() == 0xFFFFFFFF);
        REQUIRE(device.GetPlugin() == nullptr);
    }

    SECTION("RecordWarning without plugin throws only when requested")
    {
        NvvsDevice device(nullptr, dcgmOps, mockDcgmOps->m_handleId);
        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, "device warning");

        REQUIRE_NOTHROW(device.RecordWarning(testName, d, 0));
        REQUIRE_THROWS_MATCHES(device.RecordWarning(testName, d, 1),
                               std::runtime_error,
                               Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("device warning")));
    }
}

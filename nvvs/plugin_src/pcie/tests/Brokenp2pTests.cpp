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

#include "dcgm_structs.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <Brokenp2p.h>
#include <DcgmOpsAnyUniquePtr.hpp>
#include <MockCublasOps.h>
#include <MockCudaCommon.h>
#include <MockCudaOps.h>
#include <MockDcgmOps.h>
#include <NvvsCommon.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>


namespace
{
class SelectiveP2pFailureCudaOps : public MockCudaOps
{
public:
    cudaError_t cudaMemcpyPeer(void *dst, int dstDevice, void const *src, int srcDevice, size_t count)
    {
        if (dstDevice == 0 && srcDevice == 1)
        {
            return cudaSuccess;
        }

        std::memcpy(dst, src, count);
        return cudaSuccess;
    }
};

struct Brokenp2pTestFixture
{
    // MockDcgmOps is about 1.2 MiB; keep it off the test thread's stack.
    std::unique_ptr<DcgmNs::MockDcgmOps> mockDcgmOps = std::make_unique<DcgmNs::MockDcgmOps>();
};

struct Brokenp2pRunTestFixture
    : Brokenp2pTestFixture
    , MockCudaOps
{
    NvvsCommon nvvsCommon;
    // BusGrind takes ownership of its collaborators, so its constructor requires heap-owned mocks.
    BusGrind bg {
        mockDcgmOps->m_handleId,           std::make_unique<DcgmNs::MockDcgmOps>(), std::make_unique<MockCudaOps>(),
        std::make_unique<MockCublasOps>(), std::make_unique<MockCudaCommon>(),      nvvsCommon
    };
    PluginDevice gpu0 { *mockDcgmOps, *this }, gpu1 { *mockDcgmOps, *this };
    std::vector<PluginDevice *> gpus { &gpu0, &gpu1 };

    void Initialize(unsigned int count)
    {
        gpus.resize(count);
        // This list is about 5.1 MiB (1,024 entities); keep it off the test thread's stack.
        auto entities         = std::make_unique<dcgmDiagPluginEntityList_v1>();
        entities->numEntities = count;
        for (unsigned int i = 0; i < count; ++i)
        {
            gpus[i]->gpuId                            = i;
            gpus[i]->cudaDeviceIdx                    = i;
            entities->entities[i].entity              = { DCGM_FE_GPU, i };
            entities->entities[i].auxField.gpu.status = DcgmEntityStatusOk;
        }
        bg.InitializeForEntityList(bg.GetPcieTestName(), *entities);
    }

    nvvsPluginResult_t Run()
    {
        Brokenp2p test(&bg, gpus, 8, *mockDcgmOps, mockDcgmOps->m_handleId, *this);
        return test.RunTest();
    }

    // MockCudaOps omits error names; supply one for deterministic error reporting.
    char const *cudaGetErrorName(cudaError_t)
    {
        return "mock CUDA error";
    }
};
} // namespace

SCENARIO_METHOD(Brokenp2pTestFixture, "Brokenp2p: failed peer copies fail both endpoints")
{
    auto *dcgmOps       = mockDcgmOps.get();
    dcgmHandle_t handle = dcgmOps->m_handleId;
    NvvsCommon nvvsCommon;
    auto cudaOpsUnique              = std::make_unique<SelectiveP2pFailureCudaOps>();
    auto *cudaOps                   = cudaOpsUnique.get();
    cudaOps->cudaStubAllocateMemory = true;

    BusGrind bg(handle,
                std::move(mockDcgmOps),
                std::move(cudaOpsUnique),
                std::make_unique<MockCublasOps>(),
                std::make_unique<MockCudaCommon>(),
                nvvsCommon);

    auto entityInfo         = std::make_unique<dcgmDiagPluginEntityList_v1>();
    entityInfo->numEntities = 3;
    for (unsigned int gpuId = 0; gpuId < entityInfo->numEntities; ++gpuId)
    {
        entityInfo->entities[gpuId].entity = { .entityGroupId = DCGM_FE_GPU, .entityId = gpuId };
    }
    bg.InitializeForEntityList(bg.GetPcieTestName(), *entityInfo);
    bg.SetResult(bg.GetPcieTestName(), NVVS_RESULT_PASS);

    PluginDevice gpu0 { *dcgmOps, *cudaOps };
    gpu0.gpuId         = 0;
    gpu0.cudaDeviceIdx = 0;
    PluginDevice gpu1 { *dcgmOps, *cudaOps };
    gpu1.gpuId         = 1;
    gpu1.cudaDeviceIdx = 1;
    PluginDevice gpu2 { *dcgmOps, *cudaOps };
    gpu2.gpuId         = 2;
    gpu2.cudaDeviceIdx = 2;
    std::vector<PluginDevice *> gpus { &gpu0, &gpu1, &gpu2 };

    Brokenp2p p2p(&bg, gpus, 8, *dcgmOps, handle, *cudaOps);

    WHEN("one direction of one GPU pair returns corrupt data")
    {
        auto const result = p2p.RunTest();

        THEN("both endpoints fail and the unrelated GPU remains passing")
        {
            CHECK(result == NVVS_RESULT_FAIL);
            CHECK(bg.GetGpuResults(bg.GetPcieTestName()).at(0) == NVVS_RESULT_FAIL);
            CHECK(bg.GetGpuResults(bg.GetPcieTestName()).at(1) == NVVS_RESULT_FAIL);
            CHECK(bg.GetGpuResults(bg.GetPcieTestName()).at(2) == NVVS_RESULT_PASS);

            auto entityResults = std::make_unique<dcgmDiagEntityResults_v2>();
            REQUIRE(bg.GetResults(bg.GetPcieTestName(), entityResults.get()) == DCGM_ST_OK);
            REQUIRE(entityResults->numResults == 3);

            auto checkEntityResult = [&](unsigned int gpuId, dcgmDiagResult_t expected) {
                for (unsigned int i = 0; i < entityResults->numResults; ++i)
                {
                    if (entityResults->results[i].entity
                        == dcgmGroupEntityPair_t { .entityGroupId = DCGM_FE_GPU, .entityId = gpuId })
                    {
                        CHECK(entityResults->results[i].result == expected);
                        return;
                    }
                }
                FAIL("Missing result for GPU " << gpuId);
            };

            checkEntityResult(0, DCGM_DIAG_RESULT_FAIL);
            checkEntityResult(1, DCGM_DIAG_RESULT_FAIL);
            checkEntityResult(2, DCGM_DIAG_RESULT_PASS);

            auto const &errors          = bg.GetEntityErrors(bg.GetPcieTestName());
            auto const &memoryGpuErrors = errors.at({ .entityGroupId = DCGM_FE_GPU, .entityId = 0 });
            REQUIRE(memoryGpuErrors.size() == 1);
            CHECK(memoryGpuErrors.front().code == DCGM_FR_BROKEN_P2P_PCIE_MEMORY_DEVICE);

            auto const &writerGpuErrors = errors.at({ .entityGroupId = DCGM_FE_GPU, .entityId = 1 });
            REQUIRE(writerGpuErrors.size() == 1);
            CHECK(writerGpuErrors.front().code == DCGM_FR_BROKEN_P2P_PCIE_WRITER_DEVICE);
        }
    }
}

TEST_CASE_METHOD(Brokenp2pTestFixture, "GetP2PError")
{
    dcgmHandle_t handle   = mockDcgmOps->m_handleId;
    timelib64_t startTime = 125;
    unsigned int gpuId    = 2;
    dcgmError_t memoryError, writerError;


    SECTION("Verify summary value 0 results in PCIe error")
    {
        // Fill the summary response fields as needed for the test
        mockDcgmOps->m_fieldSummaryState.response.fieldType     = DCGM_FT_INT64;
        mockDcgmOps->m_fieldSummaryState.response.summaryCount  = 1;
        mockDcgmOps->m_fieldSummaryState.response.values[0].i64 = 0;
        GetP2PError(startTime, gpuId, memoryError, writerError, *mockDcgmOps, handle);

        // Verify the summary request fields
        CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.fieldId == DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND);
        CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.entityGroupId == DCGM_FE_GPU);
        CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.entityId == gpuId);
        CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.summaryTypeMask == DCGM_SUMMARY_MAX);
        CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.startTime == static_cast<uint64_t>(startTime));
        CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.endTime == 0);

        CHECK(memoryError == DCGM_FR_BROKEN_P2P_PCIE_MEMORY_DEVICE);
        CHECK(writerError == DCGM_FR_BROKEN_P2P_PCIE_WRITER_DEVICE);
    }

    SECTION("Verify blank summary value results in PCIe error")
    {
        mockDcgmOps->m_fieldSummaryState.response.fieldType     = DCGM_FT_INT64;
        mockDcgmOps->m_fieldSummaryState.response.summaryCount  = 1;
        mockDcgmOps->m_fieldSummaryState.response.values[0].i64 = DCGM_INT64_BLANK;
        GetP2PError(startTime, gpuId, memoryError, writerError, *mockDcgmOps, handle);

        CHECK(memoryError == DCGM_FR_BROKEN_P2P_PCIE_MEMORY_DEVICE);
        CHECK(writerError == DCGM_FR_BROKEN_P2P_PCIE_WRITER_DEVICE);
    }

    SECTION("Verify summary function returning DCGM_ST_NO_DATA results in PCIe error")
    {
        mockDcgmOps->m_fieldSummaryState.returnCode = DCGM_ST_NO_DATA;
        GetP2PError(startTime, gpuId, memoryError, writerError, *mockDcgmOps, handle);

        CHECK(memoryError == DCGM_FR_BROKEN_P2P_PCIE_MEMORY_DEVICE);
        CHECK(writerError == DCGM_FR_BROKEN_P2P_PCIE_WRITER_DEVICE);
    }

    SECTION("Verify non-blank/non-zero summary value results in NVLink error")
    {
        mockDcgmOps->m_fieldSummaryState.response.fieldType     = DCGM_FT_INT64;
        mockDcgmOps->m_fieldSummaryState.response.summaryCount  = 1;
        mockDcgmOps->m_fieldSummaryState.response.values[0].i64 = 4398734;
        GetP2PError(startTime, gpuId, memoryError, writerError, *mockDcgmOps, handle);

        CHECK(memoryError == DCGM_FR_BROKEN_P2P_NVLINK_MEMORY_DEVICE);
        CHECK(writerError == DCGM_FR_BROKEN_P2P_NVLINK_WRITER_DEVICE);
    }

    SECTION("Verify DCGM_ST_NOT_WATCHED results in generic error")
    {
        // When field is not watched, we cannot determine if NVLink was used,
        // so return generic code
        mockDcgmOps->m_fieldSummaryState.returnCode = DCGM_ST_NOT_WATCHED;
        GetP2PError(startTime, gpuId, memoryError, writerError, *mockDcgmOps, handle);

        CHECK(memoryError == DCGM_FR_BROKEN_P2P_MEMORY_DEVICE);
        CHECK(writerError == DCGM_FR_BROKEN_P2P_WRITER_DEVICE);
    }

    SECTION("Verify unexpected error code results in generic error")
    {
        // Any error other than OK, NO_DATA, or NOT_WATCHED should return generic codes
        mockDcgmOps->m_fieldSummaryState.returnCode = DCGM_ST_BADPARAM;
        GetP2PError(startTime, gpuId, memoryError, writerError, *mockDcgmOps, handle);

        CHECK(memoryError == DCGM_FR_BROKEN_P2P_MEMORY_DEVICE);
        CHECK(writerError == DCGM_FR_BROKEN_P2P_WRITER_DEVICE);
    }
}

SCENARIO_METHOD(Brokenp2pRunTestFixture, "Brokenp2p: records peer-copy errors on both GPUs")
{
    Initialize(2);
    cudaMemcpyResult                                        = cudaErrorInvalidValue;
    mockDcgmOps->m_fieldSummaryState.returnCode             = DCGM_ST_OK;
    mockDcgmOps->m_fieldSummaryState.response.fieldType     = DCGM_FT_INT64;
    mockDcgmOps->m_fieldSummaryState.response.summaryCount  = 1;
    mockDcgmOps->m_fieldSummaryState.response.values[0].i64 = 0;

    CHECK(Run() == NVVS_RESULT_FAIL);

    auto const &errors = bg.GetEntityErrors(bg.GetPcieTestName());
    REQUIRE(errors.size() == 2);
    for (unsigned int gpuId = 0; gpuId < 2; ++gpuId)
    {
        CAPTURE(gpuId);
        auto const &gpuErrors = errors.at({ DCGM_FE_GPU, gpuId });
        CHECK(gpuErrors.size() == 2);
        CHECK(std::ranges::count(gpuErrors, DCGM_FR_BROKEN_P2P_PCIE_MEMORY_DEVICE, &dcgmDiagError_v1::code) == 1);
        CHECK(std::ranges::count(gpuErrors, DCGM_FR_BROKEN_P2P_PCIE_WRITER_DEVICE, &dcgmDiagError_v1::code) == 1);
    }
    CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.fieldId == DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND);
    CHECK(mockDcgmOps->m_fieldSummaryState.lastRequest.summaryTypeMask == DCGM_SUMMARY_MAX);
}

SCENARIO_METHOD(Brokenp2pRunTestFixture, "Brokenp2p: fewer than two GPUs is a passing no-op")
{
    auto const gpuCount = GENERATE(0U, 1U);
    CAPTURE(gpuCount);
    Initialize(gpuCount);

    CHECK(Run() == NVVS_RESULT_PASS);

    auto const &errors = bg.GetEntityErrors(bg.GetPcieTestName());
    CHECK(errors.size() == gpuCount);
    for (auto const &[entity, gpuErrors] : errors)
    {
        CAPTURE(entity.entityId);
        CHECK(gpuErrors.empty());
    }
    CHECK(cudaSetDeviceCallCount == 0);
    CHECK(cudaDeviceEnablePeerAccessCallCount == 0);
    CHECK(mockDcgmOps->m_fieldSummaryState.callCount == 0);
}

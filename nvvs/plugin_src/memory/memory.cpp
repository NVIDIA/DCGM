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
#include "L1TagCuda.h"
#include "memory_plugin.h"
#include "memtest_kernel_ptx_string.h"
#include <CudaCommon.h>
#include <NvvsCommon.h>
#include <PluginCommon.h>
#include <assert.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include <string.h>
#include <utility>

#include <fmt/format.h>

namespace Thresholds = DcgmNs::ErrorThresholds;

#define PCIE_ONE_BW   250.0f  /* PCIe 1.0 - 250 MB/s per lane */
#define PCIE_TWO_BW   500.0f  /* PCIe 2.x - 500 MB/s per lane */
#define PCIE_THREE_BW 1000.0f /* PCIe 3.0 - 1 GB/s per lane */
#define PCIE_FOUR_BW  2000.0f /* PCIe 4.0 - 2 GB/s per lane */
#define NUMELMS(x)    (sizeof(x) / sizeof(x[0]))

//#define MEMCOPY_ITERATIONS 50
//#define MEMCOPY_SIZE (1 << 27) /* 128M */

#ifdef __x86_64__
__asm__(".symver memcpy,memcpy@GLIBC_2.2.5");
#endif

#define ROUND_UP(n, multiple) (((n) + (multiple - 1)) - (((n) + (multiple - 1)) % (multiple)))

// convert bytes / ms into MB/s
//#define inMBperSecond(bytes, ms)
//    ( ((bytes) * 1000.0f) / ((ms) * 1024.0f * 1024.0f) )

/*****************************************************************************/
// defs pulled from healthmon
// For double bit ECC error reporting
typedef enum dbeReportCode_e
{
    NO_DBE_DETECTED               = 0,
    DBE_DETECTED                  = 1,
    DBE_DETECTED_ALREADY_REPORTED = 2,
    DBE_QUERY_ERROR               = 3,
    DBE_QUERY_UNSUPPORTED         = 4,

    // Keep this last
    DBE_REPORT_CODE_COUNT
} dbeReportCode_t;

typedef enum testResult
{
    TEST_RESULT_SUCCESS,
    TEST_RESULT_ERROR_FATAL,
    TEST_RESULT_ERROR_NON_FATAL,
    TEST_RESULT_ERROR_FAILED_TO_RUN,
    TEST_RESULT_WARNING,
    TEST_RESULT_SKIPPED,
    TEST_RESULT_COUNT,
} testResult_t;

mem_globals_t::mem_globals_t(Memory &memory,
                             TestParameters *testParameters,
                             dcgmHandle_t handle,
                             DcgmNs::DcgmOpsAnyRef dcgmOps,
                             unsigned int dcgmGpuIndex,
                             CudaOpsAnyRef cudaOps,
                             CudaCommonAnyRef cudaCommon,
                             NvvsCommon &nvvsCommon)
    : testParameters(testParameters)
    , memory(&memory)
    , handle(handle)
    , dcgmOps(dcgmOps)
    , cudaOps(cudaOps)
    , cudaCommon(cudaCommon)
    , nvvsCommon(nvvsCommon)
    , dcgmGpuIndex(dcgmGpuIndex)
{}

nvvsPluginResult_t runTestDeviceMemory(mem_globals_p memGlobals)
{
    CUdeviceptr_v2 error_h = 0;
    size_t totalMem        = 0;
    size_t freeMem         = 0;
    size_t size;
    CUdeviceptr_v2 alloc  = 0;
    CUdeviceptr_v2 errors = 0;
    CUmodule mod;
    CUfunction memsetval, memcheckval;
    CUresult cuRes;
    void *ptr;
    static char testVals[5]      = { (char)0x00, (char)0xAA, (char)0x55, (char)0xFF, (char)0x00 };
    double minAllocationFraction = memGlobals->testParameters->GetDouble(MEMORY_STR_MIN_ALLOCATION_PERCENTAGE) / 100.0;
    double maxFreeMemMB          = memGlobals->testParameters->GetDouble(MEMORY_STR_MAX_FREE_MEMORY_MB);
    bool memoryMismatchOccurred  = false;
    size_t targetAllocation      = 0;

    if (minAllocationFraction < 0.0 || minAllocationFraction > 1.0)
    {
        std::stringstream buf;
        buf << "Invalid minimum allocation percentage of GPU memory '" << minAllocationFraction * 100.0
            << "'. Defaulting to 75%";
        DCGM_LOG_WARNING << buf.str();
        memGlobals->memory->AddInfoVerboseForGpu(
            memGlobals->memory->GetMemoryTestName(), memGlobals->dcgmGpuIndex, buf.str());
        minAllocationFraction = DEFAULT_MIN_ALLOCATION_PERCENTAGE / 100.0;
    }

    cuRes = memGlobals->cudaOps.cuModuleLoadData(&mod, memtest_kernel_ptx_string);
    if (CUDA_SUCCESS != cuRes)
        goto error_no_cleanup;

    cuRes = memGlobals->cudaOps.cuModuleGetGlobal_v2(&errors, NULL, mod, "errors");
    if (CUDA_SUCCESS != cuRes)
        goto error_no_cleanup;

    cuRes = memGlobals->cudaOps.cuModuleGetFunction(&memsetval, mod, memsetval_func_name);
    if (CUDA_SUCCESS != cuRes)
        goto error_no_cleanup;

    cuRes = memGlobals->cudaOps.cuModuleGetFunction(&memcheckval, mod, memcheckval_func_name);
    if (CUDA_SUCCESS != cuRes)
        goto error_no_cleanup;

    cuRes = memGlobals->cudaOps.cuMemGetInfo_v2(&freeMem, &totalMem);
    if (CUDA_SUCCESS != cuRes)
        goto error_no_cleanup;

    if (maxFreeMemMB > 0.0)
    {
        minAllocationFraction = 0.0;

        size_t maxFreeMemBytes;
        if (maxFreeMemMB > std::numeric_limits<size_t>::max() / (1024 * 1024))
        {
            maxFreeMemBytes = std::numeric_limits<size_t>::max();
            log_warning("max_free_memory_mb parameter would cause overflow, capping to maximum safe value: {} bytes",
                        maxFreeMemBytes);
        }
        else
        {
            maxFreeMemBytes = static_cast<size_t>(maxFreeMemMB * 1024 * 1024);
        }

        freeMem = std::min(freeMem, maxFreeMemBytes);
        log_debug("User specified max free memory: {:.1f} MB ({} bytes), limiting to {}",
                  maxFreeMemMB,
                  maxFreeMemBytes,
                  freeMem);
    }
    else if (IsSmallFrameBufferModeSet())
    {
        minAllocationFraction = 0.0;
        freeMem               = std::min(freeMem, MEMORY_DEFAULT_MAX_FREE_MEMORY_BYTES);
        DCGM_LOG_DEBUG << "Setting small FB mode free " << freeMem;
    }

    // alloc as much memory as possible
    size             = freeMem;
    targetAllocation = totalMem * minAllocationFraction;
    if (size < targetAllocation)
    {
        std::string msg
            = fmt::format("Only {} mb of memory is free, but we need to allocate {} mb to pass this test. Skipping",
                          freeMem / 1024 / 1024,
                          targetAllocation / 1024 / 1024);
        log_warning(msg);
        auto const &testName = memGlobals->memory->GetMemoryTestName();
        memGlobals->memory->AddInfo(testName, msg);
        memGlobals->memory->AddInfoVerboseForGpu(testName, memGlobals->dcgmGpuIndex, msg);
        return NVVS_RESULT_SKIP;
    }

    log_debug("{} mb of {} mb memory is free", freeMem / 1024 / 1024, totalMem / 1024 / 1024);

    do
    {
        size = (size / 100) * 99;
        if (size < targetAllocation)
        {
            DcgmError d { memGlobals->dcgmGpuIndex };
            DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_MEMORY_ALLOC, d, minAllocationFraction * 100, memGlobals->dcgmGpuIndex);
            memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
            log_error(d.GetMessage());
            return NVVS_RESULT_FAIL;
        }
        cuRes = memGlobals->cudaOps.cuMemAlloc_v2(&alloc, size);
    } while (CUDA_ERROR_OUT_OF_MEMORY == cuRes);


    if (CUDA_SUCCESS != cuRes)
        goto error_no_cleanup;

    {
        std::stringstream ss;
        ss.setf(std::ios::fixed, std::ios::floatfield);
        ss.precision(1);
        ss << "Allocated " << size << " bytes (" << (float)(size * 100.0f / totalMem) << "%)";
        memGlobals->memory->AddInfoVerboseForGpu(
            memGlobals->memory->GetMemoryTestName(), memGlobals->dcgmGpuIndex, ss.str());
    }

    // Everything after this point needs to clean up
    memGlobals->memory->SetGpuStat(
        memGlobals->memory->GetMemoryTestName(), memGlobals->dcgmGpuIndex, "bytes_copied_per_test", (long long)size);
    memGlobals->memory->SetGpuStat(
        memGlobals->memory->GetMemoryTestName(), memGlobals->dcgmGpuIndex, "num_tests", (long long)NUMELMS(testVals));

    //    std::stringstream os;
    //    os.setf(std::ios::fixed, std::ios::floatfield);
    //    os.precision(1);
    //    os << "Allocated " << size << " bytes (" << (float) (size * 100.0f / total) << "%";
    //    memGlobals->memory->AddInfoVerbose(os.str());
    //    PRINT_INFO("%zu %.1f", "Allocated %zu bytes (%.1f%%)", size, (float) (size * 100.0f / total));

    {
        dim3 blockDim   = { 256, 1, 1 };
        dim3 gridDim    = { 128, 1, 1 };
        void *params[3] = { 0 };
        for (int j = 0; j < static_cast<int>(NUMELMS(testVals)); ++j)
        {
            if (main_should_stop && !DcgmNs::Nvvs::HasStopReason(DcgmNs::Nvvs::StopReason::GpuTemperature))
            {
                goto cleanup;
            }
            if (memGlobals->memory->CheckGpuTemperature(
                    memGlobals->memory->GetMemoryTestName(), *memGlobals->m_dcgmRecorder, memGlobals->dcgmGpuIndex))
            {
                goto cleanup;
            }

            if (main_should_stop)
            {
                goto cleanup;
            }

            ptr = (void *)alloc;

            params[0] = &ptr;
            params[1] = &size;
            params[2] = &testVals[j];

            cuRes = memGlobals->cudaOps.cuLaunchKernel(
                memsetval, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z, 0, 0, params, 0);
            if (CUDA_SUCCESS != cuRes)
                goto cleanup;

            cuRes = memGlobals->cudaOps.cuCtxSynchronize();
            if (CUDA_SUCCESS != cuRes)
                goto cleanup;

            ptr = (void *)alloc;

            params[0] = &ptr;
            params[1] = &size;
            params[2] = &testVals[j];

            cuRes = memGlobals->cudaOps.cuLaunchKernel(
                memcheckval, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z, 0, 0, params, 0);
            if (CUDA_SUCCESS != cuRes)
                goto cleanup;

            cuRes = memGlobals->cudaOps.cuCtxSynchronize();
            if (CUDA_SUCCESS != cuRes)
                goto cleanup;

            cuRes = memGlobals->cudaOps.cuMemcpyDtoH_v2(&error_h, errors, sizeof(unsigned int));
            if (CUDA_SUCCESS != cuRes)
                goto cleanup;

            if (error_h)
            {
                //
                // This should be rare.  This will happen if:
                // - CUDA error containment failed to contain the DBE
                // - >2 bits were flipped, ECC didn't catch the error
                //
                memoryMismatchOccurred = true;
                goto cleanup;
            }
        }
    }

    cuRes = CUDA_SUCCESS;

cleanup:
    // Release resources
    if (CUDA_ERROR_ECC_UNCORRECTABLE == memGlobals->cudaOps.cuMemFree_v2(alloc))
    {
        //
        // Ignore other errors, outside the scope of the memory test
        // But give CUDA a final chance to contain memory errors
        //
        cuRes = CUDA_ERROR_ECC_UNCORRECTABLE;
    }

error_no_cleanup:
    //
    // Remember, many CUDA calls may return errors from previous async launches
    // Check the last CUDA call's return code
    //
    if (CUDA_ERROR_ECC_UNCORRECTABLE == cuRes)
    {
        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_CUDA_DBE, d, memGlobals->dcgmGpuIndex);
        memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
        memGlobals->memory->AddInfo(memGlobals->memory->GetMemoryTestName(),
                                    "A DBE occurred, CUDA error containment reported issue.");
        return NVVS_RESULT_FAIL;
    }

    {
        nvvsPluginResult_t ret = NVVS_RESULT_PASS;

        if (memoryMismatchOccurred)
        {
            DcgmError d { memGlobals->dcgmGpuIndex };
            DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_MEMORY_MISMATCH, d, memGlobals->dcgmGpuIndex);
            memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
            ret = NVVS_RESULT_FAIL;
        }

        return ret;
    }
}

nvvsPluginResult_t combine_results(nvvsPluginResult_t mainResult, nvvsPluginResult_t subTestResult)
{
    nvvsPluginResult_t result = mainResult;
    switch (subTestResult)
    {
        case NVVS_RESULT_WARN:
            if (mainResult != NVVS_RESULT_FAIL)
            {
                result = subTestResult;
            }
            break;
        case NVVS_RESULT_FAIL:
            result = subTestResult;
            break;

        case NVVS_RESULT_PASS:
        case NVVS_RESULT_SKIP:
        default:
            /* NO-OP */
            break;
    }

    return result;
}

testResult_t testUtilGetCuDevice(const dcgmDiagPluginEntityInfo_v1 &entityInfo,
                                 CUdevice *cuDevice,
                                 std::stringstream &error,
                                 CudaOpsAnyRef cudaOps)
{
    CUresult cuRes;

    assert(cuDevice);
    if (entityInfo.entity.entityGroupId != DCGM_FE_GPU)
    {
        return TEST_RESULT_SKIPPED;
    }

    cuRes = cudaOps.cuDeviceGetByPCIBusId(cuDevice, entityInfo.auxField.gpu.attributes.identifiers.pciBusId);
    if (CUDA_SUCCESS != cuRes)
    {
        //
        // We have a GPU that DCGM can see but CUDA cannot
        // I.E. CUDA_VISIBLE_DEVICES is hiding this GPU
        //
        //        PRINT_DEBUG_TRACE("cuDeviceGetByPCIBusId -> %d", cuRes);
        const char *errorStr;
        cudaOps.cuGetErrorString(cuRes, &errorStr);
        if (errorStr != NULL)
        {
            error << "cuDeviceGetByPCIBusId failed: '" << errorStr << "'.";
        }
        else
        {
            error << "cuDeviceGetByPCIBudId failed with unknown error: " << std::to_underlying(cuRes) << ".";
        }

        const char *cudaVis = getenv("CUDA_VISIBLE_DEVICES");
        if (cudaVis == NULL)
        {
            error << " CUDA_VISIBLE_DEVICES is not set.";
        }
        else
        {
            error << " CUDA_VISIBLE_DEVICES is set to '" << cudaVis << "'.";
        }

        return TEST_RESULT_SKIPPED;
    }

    return TEST_RESULT_SUCCESS;
}

/*****************************************************************************/
void mem_cleanup(mem_globals_p memGlobals)
{
    CUresult cuRes;

    if (memGlobals->m_dcgmRecorder)
    {
        memGlobals->m_dcgmRecorder.reset();
    }

    if (memGlobals->cuCtxCreated)
    {
        cuRes = memGlobals->cudaOps.cuCtxDestroy_v2(memGlobals->cuCtx);
        if (CUDA_SUCCESS != cuRes)
        {
            LOG_CUDA_ERROR_FOR_PLUGIN(memGlobals->cudaCommon,
                                      memGlobals->memory,
                                      memGlobals->memory->GetMemoryTestName(),
                                      "cuCtxDestroy_v2",
                                      cuRes,
                                      memGlobals->dcgmGpuIndex);
        }
    }
    memGlobals->cuCtxCreated = 0;

    if (memGlobals->nvvsDevice)
    {
        memGlobals->nvvsDevice->RestoreState(memGlobals->memory->GetMemoryTestName());
        memGlobals->nvvsDevice.reset();
    }
}

/*****************************************************************************/
int mem_init(mem_globals_p memGlobals, const dcgmDiagPluginEntityInfo_v1 &entityInfo)
{
    int st;
    CUresult cuRes;

    if (entityInfo.entity.entityGroupId != DCGM_FE_GPU)
    {
        return 1;
    }

    memGlobals->dcgmGpuIndex = entityInfo.entity.entityId;

    cuRes = memGlobals->cudaOps.cuInit(0);
    if (CUDA_SUCCESS != cuRes)
    {
        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_CUDA_API, d, "cuInit");
        std::string error = memGlobals->cudaCommon.AppendCudaDriverError("Unable to initialize CUDA library", cuRes);
        d.AddDetail(fmt::format(
            "{} {}. {}", error, memGlobals->cudaCommon.GetAdditionalCuInitDetail(cuRes), RUN_CUDA_KERNEL_REC));
        memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
        return 1;
    }
    memGlobals->cudaInitialized = 1;

    memGlobals->nvvsDevice = std::make_unique<NvvsDevice>(memGlobals->memory, memGlobals->dcgmOps, memGlobals->handle);
    st = memGlobals->nvvsDevice->Init(memGlobals->memory->GetMemoryTestName(), memGlobals->dcgmGpuIndex);
    if (st)
    {
        return 1;
    }

    std::stringstream error;

    if (TEST_RESULT_SUCCESS != testUtilGetCuDevice(entityInfo, &memGlobals->cuDevice, error, memGlobals->cudaOps))
    {
        std::stringstream ss;

        const char *cudaVisible = getenv("CUDA_VISIBLE_DEVICES");

        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_CUDA_DEVICE, d, memGlobals->dcgmGpuIndex, error.str().c_str());

        if (cudaVisible != nullptr)
        {
            /* Found CUDA_VISIBLE_DEVICES */
            d.AddDetail("If you specify CUDA_VISIBLE_DEVICES in your environment, it must include all Cuda "
                        "device indices that DCGM GPU Diagnostic will be run on.");
            memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
        }
        return 1;
    }

    // Get the CUDA device ordinal from the CUdevice handle
    // When CUDA_VISIBLE_DEVICES is set, the ordinal may be different from the DCGM GPU index
    int cudaDeviceOrdinal = static_cast<int>(memGlobals->cuDevice);

    // Clean up resources before context creation
    cudaError_t cudaResult = memGlobals->cudaOps.cudaSetDevice(cudaDeviceOrdinal);
    if (cudaResult != cudaSuccess)
    {
        LOG_CUDA_ERROR_FOR_PLUGIN(memGlobals->cudaCommon,
                                  memGlobals->memory,
                                  memGlobals->memory->GetMemoryTestName(),
                                  "cudaSetDevice",
                                  cudaResult,
                                  memGlobals->dcgmGpuIndex);
        return 1;
    }

    cudaResult = memGlobals->cudaOps.cudaDeviceReset();
    if (cudaResult != cudaSuccess)
    {
        LOG_CUDA_ERROR_FOR_PLUGIN(memGlobals->cudaCommon,
                                  memGlobals->memory,
                                  memGlobals->memory->GetMemoryTestName(),
                                  "cudaDeviceReset",
                                  cudaResult,
                                  memGlobals->dcgmGpuIndex);
        return 1;
    }

    cuRes = memGlobals->cudaOps.cuCtxCreate_v2(&memGlobals->cuCtx, 0, memGlobals->cuDevice);
    if (CUDA_SUCCESS != cuRes)
    {
        LOG_CUDA_ERROR_FOR_PLUGIN(memGlobals->cudaCommon,
                                  memGlobals->memory,
                                  memGlobals->memory->GetMemoryTestName(),
                                  "cuCtxCreate_v2",
                                  cuRes,
                                  memGlobals->dcgmGpuIndex);
        return 1;
    }
    memGlobals->cuCtxCreated = 1;

    return 0;
}

/*****************************************************************************/
int main_entry(const dcgmDiagPluginEntityInfo_v1 &entityInfo,
               Memory *memory,
               TestParameters *tp,
               dcgmHandle_t handle,
               DcgmNs::DcgmOpsAnyRef dcgmOps,
               CudaOpsAnyRef cudaOps,
               CudaCommonAnyRef cudaCommon,
               NvvsCommon &nvvsCommon)
{
    nvvsPluginResult_t result;
    int st;

    if (entityInfo.entity.entityGroupId != DCGM_FE_GPU)
    {
        return 0;
    }

    unsigned int gpuId = entityInfo.entity.entityId;
    mem_globals_t memGlobalsStorage(
        *memory, tp, handle, dcgmOps, entityInfo.entity.entityId, cudaOps, cudaCommon, nvvsCommon);
    mem_globals_p memGlobals = &memGlobalsStorage;

    memGlobals->m_dcgmRecorder
        = std::make_unique<DcgmRecorder>(memGlobals->handle, memGlobals->dcgmOps, memGlobals->nvvsCommon);
    memGlobals->m_dcgmRecorder->SetIgnoreErrorCodes(
        memGlobals->memory->GetIgnoreErrorCodes(memGlobals->memory->GetMemoryTestName()));

    // check if this card supports ECC and be good about skipping/warning etc.
    dcgmFieldValue_v2 eccCurrentVal = {};
    // First try cached data to allow injected test values to be detected
    dcgmReturn_t ret = memGlobals->m_dcgmRecorder->GetCurrentFieldValue(gpuId, DCGM_FI_DEV_ECC_MODE, eccCurrentVal, 0);

    // If cached data is not available or not supported, try live data
    if (ret == DCGM_ST_NO_DATA || ret == DCGM_ST_NOT_WATCHED || eccCurrentVal.status == DCGM_ST_NO_DATA
        || eccCurrentVal.status == DCGM_ST_NOT_WATCHED)
    {
        ret = memGlobals->m_dcgmRecorder->GetCurrentFieldValue(
            gpuId, DCGM_FI_DEV_ECC_MODE, eccCurrentVal, DCGM_FV_FLAG_LIVE_DATA);
    }
    if (ret != DCGM_ST_OK)
    {
        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_DCGM_API, d, "dcgmEntitiesGetLatestValues");
        d.AddDcgmError(ret);
        log_error(d.GetMessage());
        memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
        memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_FAIL);
        mem_cleanup(memGlobals);
        return 1;
    }
    else if (eccCurrentVal.status == DCGM_ST_NOT_SUPPORTED)
    {
        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_ECC_UNSUPPORTED, d);
        memGlobals->memory->AddInfoVerboseForGpu(memGlobals->memory->GetMemoryTestName(), gpuId, d.GetMessage());
        memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_SKIP);
        mem_cleanup(memGlobals);
        return 1;
    }

    if (static_cast<double>(eccCurrentVal.value.i64) == ErrorThresholdValue(nvvsCommon, Thresholds::c_eccMode))
    {
        std::stringstream ss;
        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_ECC_DISABLED, d, "Memory", gpuId);
        memGlobals->memory->AddInfoVerboseForGpu(memGlobals->memory->GetMemoryTestName(), gpuId, d.GetMessage());
        memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_SKIP);
        mem_cleanup(memGlobals);
        return 1;
    }

    st = mem_init(memGlobals, entityInfo);
    if (st)
    {
        memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_FAIL);
        mem_cleanup(memGlobals);
        return 1;
    }

    try
    {
        result = runTestDeviceMemory(memGlobals);

        if (tp->GetBoolFromString(MEMORY_L1TAG_STR_IS_ALLOWED) && (result != NVVS_RESULT_SKIP))
        {
            // Run the cache subtest
            L1TagCuda ltc(memGlobals->memory, tp, memGlobals);
            nvvsPluginResult_t tmpResult = ltc.TestMain(gpuId);
            result                       = combine_results(result, tmpResult);
        }

        if (result != NVVS_RESULT_PASS)
        {
            if (result == NVVS_RESULT_SKIP)
            {
                memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_SKIP);
            }
            else
            {
                memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_FAIL);
            }

            mem_cleanup(memGlobals);
            return 1;
        }
    }
    catch (std::runtime_error &e)
    {
        log_error("Caught runtime_error {}", e.what());
        DcgmError d { memGlobals->dcgmGpuIndex };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, e.what());
        memGlobals->memory->AddError(memGlobals->memory->GetMemoryTestName(), d);
        memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_FAIL);
        mem_cleanup(memGlobals);
        throw;
    }

    if (main_should_stop)
    {
        memGlobals->memory->SetResultForStop(memGlobals->memory->GetMemoryTestName());
    }
    else
    {
        memGlobals->memory->SetResult(memGlobals->memory->GetMemoryTestName(), NVVS_RESULT_PASS);
    }

    mem_cleanup(memGlobals);
    return 0;
}

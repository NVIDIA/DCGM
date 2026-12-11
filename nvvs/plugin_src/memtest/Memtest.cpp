/*
 * Illinois Open Source License
 *
 * University of Illinois/NCSA
 * Open Source License
 *
 * Copyright � 2009,    University of Illinois.  All rights reserved.
 *
 * Developed by:
 *
 * Innovative Systems Lab
 * National Center for Supercomputing Applications
 * http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal with
 * the Software without restriction, including without limitation the rights to use,
 * copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
 * Software, and to permit persons to whom the Software is furnished to do so, subject
 * to the following conditions:
 *
 * * Redistributions of source code must retain the above copyright notice, this list
 * of conditions and the following disclaimers.
 *
 * * Redistributions in binary form must reproduce the above copyright notice, this list
 * of conditions and the following disclaimers in the documentation and/or other materials
 * provided with the distribution.
 *
 * * Neither the names of the Innovative Systems Lab, the National Center for Supercomputing
 * Applications, nor the names of its contributors may be used to endorse or promote products
 * derived from this Software without specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 * PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
 * OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 */

#include "Memtest.h"
#include "memtest_wrapper.h"

#include <CudaCommon.h>
#include <DcgmUtilities.h>
#include <PluginCommon.h>
#include <PluginStrings.h>
#include <dcgm_fields.h>
#include <inc/tests.h>

#include <cuda_runtime.h>
#include <fmt/format.h>
#include <fmt/ostream.h>

#include <chrono>
#include <random>
#include <span>

unsigned int const NUM_ITERATIONS = 1000;
unsigned int const MIN_CHUNKS     = 1;
unsigned int const MAX_CHUNKS     = 256;

static __thread unsigned long *err_addr;
static __thread unsigned long *err_expect;
static __thread unsigned long *err_current;
static __thread unsigned long *err_second_read;
static __thread unsigned int *err_count;

#define GRIDSIZE      1024 /* Every GPU we support has a max dimension of 1024. Use that to maximize kernel occupancy */
#define TDIFF(tb, ta) (tb.tv_sec - ta.tv_sec + 0.000001 * (tb.tv_usec - ta.tv_usec))
#define DIM(x)        (sizeof(x) / sizeof(x[0]))
#define CUERR                                                                                      \
    do                                                                                             \
    {                                                                                              \
        cudaError_t cuda_err;                                                                      \
        if ((cuda_err = cudaOps.cudaGetLastError()) != cudaSuccess)                                \
        {                                                                                          \
            DCGM_LOG_ERROR << "CUDA error: " << cudaOps.cudaGetErrorString(cuda_err) << ", line "; \
        }                                                                                          \
    } while (0)

#define CUERR_RETURN                                                                               \
    do                                                                                             \
    {                                                                                              \
        cudaError_t cuda_err;                                                                      \
        if ((cuda_err = cudaOps.cudaGetLastError()) != cudaSuccess)                                \
        {                                                                                          \
            DCGM_LOG_ERROR << "CUDA error: " << cudaOps.cudaGetErrorString(cuda_err) << ", line "; \
            return DCGM_ST_MEMORY;                                                                 \
        }                                                                                          \
    } while (0)


int test0(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test1(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test2(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test3(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test4(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test5(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test6(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test7(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test8(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test9(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon);
int test10(memtest_device_p gpu,
           MemoryChunkManager const &memoryManager,
           CudaOpsAnyRef cudaOps,
           CudaCommonAnyRef cudaCommon);

typedef int (*test_func_t)(memtest_device_p, MemoryChunkManager const &, CudaOpsAnyRef, CudaCommonAnyRef);

typedef struct cuda_memtest_s
{
    test_func_t func;
    const char *desc;
    unsigned int enabled;
} cuda_memtest_t;

cuda_memtest_t cuda_memtests[] = {
    { test0, "Test0 [Walking 1 bit]", 0 },
    { test1, "Test1 [Own address test]", 0 },
    { test2, "Test2 [Moving inversions, ones&zeros]", 0 },
    { test3, "Test3 [Moving inversions, 8 bit pat]", 0 },
    { test4, "Test4 [Moving inversions, random pattern]", 0 },
    { test5, "Test5 [Block move, 64 moves]", 0 },
    { test6, "Test6 [Moving inversions, 32 bit pat]", 0 },
    { test7, "Test7 [Random number sequence]", 1 },
    { test8, "Test8 [Modulo 20, random pattern]", 0 },
    { test9, "Test9 [Bit fade test]", 0 },
    { test10, "Test10 [Memory stress test]", 1 },
};

dcgmReturn_t allocate_small_mem(CudaOpsAnyRef cudaOps)
{
    cudaOps.cudaMalloc((void **)&err_count, sizeof(unsigned int));
    CUERR_RETURN;
    cudaOps.cudaMemset(err_count, 0, sizeof(unsigned int));
    CUERR_RETURN;

    cudaOps.cudaMalloc((void **)&err_addr, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
    CUERR_RETURN;
    cudaOps.cudaMemset(err_addr, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);

    cudaOps.cudaMalloc((void **)&err_expect, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
    CUERR_RETURN;
    cudaOps.cudaMemset(err_expect, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);

    cudaOps.cudaMalloc((void **)&err_current, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
    CUERR_RETURN;
    cudaOps.cudaMemset(err_current, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);

    cudaOps.cudaMalloc((void **)&err_second_read, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
    CUERR_RETURN;
    cudaOps.cudaMemset(err_second_read, 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);

    return DCGM_ST_OK;
}


/*****************************************************************************/
Memtest::Memtest(TestParameters *testParameters,
                 MemtestPlugin *plugin,
                 dcgmHandle_t handle,
                 DcgmNs::DcgmOpsAnyRef dcgmOps,
                 CudaOpsAnyRef const &cudaOps,
                 CudaCommonAnyRef cudaCommon,
                 NvvsCommon &nvvsCommon)
    : m_plugin(plugin)
    , m_handle(handle)
    , m_dcgmOps(dcgmOps)
    , m_cudaOps(cudaOps)
    , m_cudaCommon(cudaCommon)
    , m_nvvsCommon(nvvsCommon)
    , m_testParameters(testParameters)
    , m_shouldStop(0)
{
    m_device.reserve(DCGM_MAX_NUM_DEVICES);

    if (!m_testParameters || !m_plugin)
    {
        throw std::runtime_error(
            fmt::format("Null parameters [testParameters: {}, plugin: {}] passed in", !!m_testParameters, !!m_plugin));
    }

    cuda_memtests[0].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST0);
    cuda_memtests[1].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST1);
    cuda_memtests[2].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST2);
    cuda_memtests[3].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST3);
    cuda_memtests[4].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST4);
    cuda_memtests[5].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST5);
    cuda_memtests[6].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST6);
    cuda_memtests[7].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST7);
    cuda_memtests[8].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST8);
    cuda_memtests[9].enabled  = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST9);
    cuda_memtests[10].enabled = m_testParameters->GetBoolFromString(MEMTEST_STR_TEST10);

    m_gpuResults.Reset();
}

/*****************************************************************************/
Memtest::~Memtest()
{
    /* Just call our cleanup function */
    try
    {
        Cleanup();
    }
    catch (std::exception &e)
    {
        DCGM_LOG_ERROR << "Caught exception in destructor. Swallowing " << e.what();
    }
}

/*****************************************************************************/
void Memtest::Cleanup()
{
    auto cudaOps = m_cudaOps;

    /* This code should be callable multiple times since exit paths and the
     * destructor will call this */

    for (auto &gpu : m_device)
    {
        if (gpu.nvvsDevice)
        {
            try
            {
                gpu.nvvsDevice->RestoreState(m_plugin->GetMmeTestTestName());
            }
            catch (std::exception const &e)
            {
                log_error("Caught exception in destructor. Swallowing {}", e.what());
            }
        }
    }

    /* Do not delete m_testParameters. We don't own it */
    m_dcgmRecorder.reset();

    for (auto &gpu : m_device)
    {
        if (gpu.cuModule != nullptr)
        {
            if (auto cuSt = cudaOps.cuModuleUnload(gpu.cuModule); cuSt != CUDA_SUCCESS)
            {
                LOG_CUDA_ERROR_FOR_PLUGIN(
                    m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cuModuleUnload", cuSt, gpu.gpuId);
            }
            gpu.cuModule = nullptr;
        }
        if (gpu.cuContext != nullptr)
        {
            /* Unload our context and reset the default context so that the next plugin gets a clean state */
            if (auto cuSt = cudaOps.cuCtxDestroy_v2(gpu.cuContext); cuSt != CUDA_SUCCESS)
            {
                LOG_CUDA_ERROR_FOR_PLUGIN(
                    m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cuCtxDestroy_v2", cuSt, gpu.gpuId);
            }
            gpu.cuContext = nullptr;
        }

        if (auto cuSt = cudaOps.cuDevicePrimaryCtxReset(gpu.cuDevice); cuSt != CUDA_SUCCESS)
        {
            LOG_CUDA_ERROR_FOR_PLUGIN(
                m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cuDevicePrimaryCtxReset", cuSt, gpu.gpuId);
        }
    }

    m_device.clear();

    log_debug("Cleaned up cuda contexts");
}

/*****************************************************************************/
int Memtest::LoadCudaModule(memtest_device_p gpu)
{
    auto cudaOps = m_cudaOps;

    CUresult cuSt;

    cuSt = cudaOps.cuCtxSetCurrent(gpu->cuContext);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "cuCtxSetCurrent failed. cuSt: " << cuSt;
        return -1;
    }

    /* Load our cuda module so we can find all of the functions */
    cuSt = cudaOps.cuModuleLoadData(&gpu->cuModule, (const char *)memtest_ptx_string);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda module memtest_ptx_string. cuSt: " << cuSt;
        return -1;
    }

    /* Load functions from our cuda module */
    /* test_move_inv */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncMoveInvWrite, gpu->cuModule, move_inv_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << move_inv_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncMoveInvReadWrite, gpu->cuModule, move_inv_readwrite_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << move_inv_readwrite_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncMoveInvRead, gpu->cuModule, move_inv_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << move_inv_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* test 0 cuda functions */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest0GlobalWrite, gpu->cuModule, test0_global_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test0_global_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest0GlobalRead, gpu->cuModule, test0_global_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test0_global_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest0Write, gpu->cuModule, test0_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test0_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest0Read, gpu->cuModule, test0_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test0_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* test 1 cuda functions */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest1Write, gpu->cuModule, test1_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test1_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest1Read, gpu->cuModule, test1_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test1_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* test 5 cuda functions */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest5Init, gpu->cuModule, test5_init_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test5_init_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest5Move, gpu->cuModule, test5_move_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test5_move_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest5Check, gpu->cuModule, test5_check_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test5_check_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* test moveinv32 cuda functions */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncMoveInv32Write, gpu->cuModule, movinv32_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << movinv32_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncMoveInv32ReadWrite, gpu->cuModule, movinv32_readwrite_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << movinv32_readwrite_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncMoveInv32Read, gpu->cuModule, movinv32_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << movinv32_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* test7 */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest7Write, gpu->cuModule, test7_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test7_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest7ReadWrite, gpu->cuModule, test7_readwrite_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test7_readwrite_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest7Read, gpu->cuModule, test7_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test7_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* modtest functions */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncModTestWrite, gpu->cuModule, modtest_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << modtest_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncModTestRead, gpu->cuModule, modtest_read_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << modtest_read_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    /* test10 */
    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest10Write, gpu->cuModule, test10_write_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test10_write_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    cuSt = cudaOps.cuModuleGetFunction(&gpu->cuFuncTest10ReadWrite, gpu->cuModule, test10_readwrite_func_name);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "Unable to load cuda function " << test10_readwrite_func_name << ", cuSt: " << cuSt;
        return -1;
    }

    return 0;
}

/*****************************************************************************/
int Memtest::CudaInit()
{
    auto cudaOps = m_cudaOps;

    /* Do per-device initialization */
    for (auto &gpu : m_device)
    {
        // Get the CUDA device ordinal from the CUdevice handle
        // When CUDA_VISIBLE_DEVICES is set, the ordinal may be different from the DCGM GPU index
        int cudaDeviceOrdinal = static_cast<int>(gpu.cuDevice);

        // Clean up resources before context creation
        cudaError_t cudaResult = cudaOps.cudaSetDevice(cudaDeviceOrdinal);
        if (cudaResult != cudaSuccess)
        {
            LOG_CUDA_ERROR_FOR_PLUGIN(
                m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cudaSetDevice", cudaResult, gpu.gpuId);
            return -1;
        }
        cudaResult = cudaOps.cudaDeviceReset();
        if (cudaResult != cudaSuccess)
        {
            LOG_CUDA_ERROR_FOR_PLUGIN(
                m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cudaDeviceReset", cudaResult, gpu.gpuId);
            return -1;
        }
        {
            if (auto cuSt = cudaOps.cuCtxCreate_v2(&gpu.cuContext, 0, gpu.cuDevice); cuSt != CUDA_SUCCESS)
            {
                LOG_CUDA_ERROR_FOR_PLUGIN(
                    m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cuCtxCreate_v2", cuSt, gpu.gpuId);
                return -1;
            }

            /* The modules must be loaded after we've created our contexts */
            if (LoadCudaModule(&gpu) != 0)
            {
                DCGM_LOG_ERROR << "LoadCudaModule failed, see log for more information";
                return -1;
            }
        }
    }
    return 0;
}

/*****************************************************************************/
dcgmReturn_t Memtest::Init(const dcgmDiagPluginEntityList_v1 &entityList)
{
    auto cudaOps = m_cudaOps;

    /* Need to call cuInit before we call cuDeviceGetByPCIBusId */
    if (auto const cuSt = cudaOps.cuInit(0); cuSt != CUDA_SUCCESS)
    {
        LOG_CUDA_ERROR_FOR_PLUGIN(m_cudaCommon, m_plugin, m_plugin->GetMmeTestTestName(), "cuInit", cuSt, 0, 0, false);
        return DCGM_ST_INIT_ERROR;
    }

    for (auto const &entity : std::span { entityList.entities, entityList.numEntities })
    {
        if (entity.entity.entityGroupId != DCGM_FE_GPU)
        {
            continue;
        }

        log_debug("Initializing GPU {}, PCI Bus ID: {}",
                  entity.entity.entityId,
                  entity.auxField.gpu.attributes.identifiers.pciBusId);
        memtest_device_t memtestDevice {};
        memtestDevice.gpuId      = entity.entity.entityId;
        memtestDevice.nvvsDevice = std::make_unique<NvvsDevice>(m_plugin, m_dcgmOps, m_handle);

        if (auto st = memtestDevice.nvvsDevice->Init(m_plugin->GetMmeTestTestName(), memtestDevice.gpuId); st != 0)
        {
            log_error("Failed to initialize NvvsDevice for GPU {}", entity.entity.entityId);
            return DCGM_ST_INIT_ERROR;
        }

        if (auto cuSt = cudaOps.cuDeviceGetByPCIBusId(&memtestDevice.cuDevice,
                                                      entity.auxField.gpu.attributes.identifiers.pciBusId);
            cuSt != CUDA_SUCCESS)
        {
            LOG_CUDA_ERROR_FOR_PLUGIN(m_cudaCommon,
                                      m_plugin,
                                      m_plugin->GetMmeTestTestName(),
                                      "cuDeviceGetByPCIBusId",
                                      cuSt,
                                      memtestDevice.gpuId,
                                      0,
                                      true);
            return DCGM_ST_INIT_ERROR;
        }

        m_device.emplace_back(std::move(memtestDevice));

        /* At this point, we consider this GPU part of our set */
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
int Memtest::Run(const dcgmDiagPluginEntityList_v1 &entityList)
{
    std::vector<std::unique_ptr<MemtestWorker>> workerThreads;

    if (auto const st = Init(entityList); st != DCGM_ST_OK)
    {
        Cleanup();
        return -1;
    }

    if (auto const st = CudaInit(); st != 0)
    {
        Cleanup();
        return -1;
    }

    /* Create the stats collection */
    if (!m_dcgmRecorder)
    {
        m_dcgmRecorder = std::make_unique<DcgmRecorder>(m_handle, m_dcgmOps, m_nvvsCommon);
    }
    m_dcgmRecorder->SetIgnoreErrorCodes(m_plugin->GetIgnoreErrorCodes(m_plugin->GetMmeTestTestName()));

    try /* Catch runtime errors */
    {
        /* Create and start all workers */
        for (auto &device : m_device)
        {
            workerThreads.emplace_back(std::make_unique<MemtestWorker>(
                &device, m_testParameters, *m_plugin, *m_dcgmRecorder, m_gpuResults, m_cudaOps, m_cudaCommon));
            workerThreads.back()->Start();
            auto const tid = workerThreads.back()->GetCachedTid();
            if (tid == 0)
            {
                log_error("Failed to get thread id for worker thread {}", workerThreads.size() - 1);
                continue;
            }
            if (auto const ret = m_plugin->HangDetectRegisterTask(getpid(), tid); ret != DCGM_ST_OK)
            {
                log_error("Failed to register worker thread {} for hang detection: {}", tid, ret);
            }
        }

        /* Wait for all workers to finish */
        while (!workerThreads.empty())
        {
            DcgmNs::Utils::EraseIf(workerThreads, [](auto const &worker) { return worker->Wait(1000) == 0; });
        }
    }
    catch (const std::runtime_error &e)
    {
        log_error("Caught exception {}", e.what());
        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, e.what());
        m_plugin->AddError(m_plugin->GetMmeTestTestName(), d);

        for (auto &workerThread : workerThreads)
        {
            if (!workerThread)
            {
                continue;
            }

            if (auto const tid = workerThread->GetCachedTid(); tid != 0)
            {
                if (auto const ret = m_plugin->HangDetectUnregisterTask(getpid(), tid); ret != DCGM_ST_OK)
                {
                    log_error("Failed to unregister worker thread {} for hang detection: {}", tid, ret);
                }
            }

            if (workerThread->StopAndWait(3000) != 0)
            {
                workerThread->Kill();
            }
        }
        workerThreads.clear();

        Cleanup();
        // Let the TestFramework report the exception information.
        throw;
    }

    /* Don't check pass/fail if early stop was requested */
    if (main_should_stop)
    {
        Cleanup();
        return 1; /* Caller will check for main_should_stop and set the test skipped */
    }

    /* Set pass/failed status */
    CheckPassFail();

    Cleanup();
    return 0;
}

/*****************************************************************************/
nvvsPluginResult_t Memtest::CheckPassFailSkipSingleGpu(memtest_device_p device, std::vector<DcgmError> &errorList)
{
    char buf[256];

    // Verify error count from tests
    if (m_gpuResults.errors[device->gpuId] > 0)
    {
        snprintf(buf,
                 sizeof(buf),
                 "Device %d recorded %d errors during memtest",
                 device->gpuId,
                 m_gpuResults.errors[device->gpuId]);
        m_plugin->AddInfo(m_plugin->GetMmeTestTestName(), std::string(buf));

        DcgmError d { device->gpuId };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_MEMORY_MISMATCH, d, device->gpuId);
        errorList.push_back(d);
        return NVVS_RESULT_FAIL;
    }
    else if (m_gpuResults.skipped[device->gpuId] > 0)
    {
        return NVVS_RESULT_SKIP;
    }
    return NVVS_RESULT_PASS;
}

/*****************************************************************************/
bool Memtest::CheckPassFail()
{
    bool allPassed = true;
    std::vector<DcgmError> errorList;

    for (auto &gpu : m_device)
    {
        errorList.clear();
        auto result = CheckPassFailSkipSingleGpu(&gpu, errorList);
        if (result == NVVS_RESULT_PASS)
        {
            m_plugin->SetResultForGpu(m_plugin->GetMmeTestTestName(), gpu.gpuId, NVVS_RESULT_PASS);
        }
        else if (result == NVVS_RESULT_SKIP)
        {
            m_plugin->SetResultForGpu(m_plugin->GetMmeTestTestName(), gpu.gpuId, NVVS_RESULT_SKIP);
        }
        else
        {
            allPassed = false;
            m_plugin->SetResultForGpu(m_plugin->GetMmeTestTestName(), gpu.gpuId, NVVS_RESULT_FAIL);
            // Log warnings for this gpu
            for (size_t j = 0; j < errorList.size(); j++)
            {
                DcgmError d { errorList[j] };
                d.SetGpuId(gpu.gpuId);
                m_plugin->AddError(m_plugin->GetMmeTestTestName(), d);
            }
        }
    }

    return allPassed;
}

/****************************************************************************/
/*
 * MemtestWorker implementation.
 */
/****************************************************************************/
MemtestWorker::MemtestWorker(memtest_device_p device,
                             TestParameters *tp,
                             MemtestPlugin &plugin,
                             DcgmRecorder &dr,
                             MemtestGpuResults &gpuResults,
                             CudaOpsAnyRef cudaOps,
                             CudaCommonAnyRef cudaCommon)
    : m_device(device)
    , m_testParameters(tp)
    , m_plugin(plugin)
    , m_dcgmRecorder(dr)
    , m_failGpu(false)
    , m_memoryManager(cudaOps)
    , m_gpuResults(gpuResults)
    , m_cudaOps(cudaOps)
    , m_cudaCommon(cudaCommon)
{
    m_testDuration    = tp->GetDouble(MEMTEST_STR_TEST_DURATION);
    m_useMappedMemory = tp->GetBoolFromString(MEMTEST_STR_USE_MAPPED_MEM);
    m_numChunks       = tp->GetDouble(MEMTEST_STR_NUM_CHUNKS);

    // Validate chunk count - ensure it's at least MIN_CHUNKS and at most MAX_CHUNKS
    if (m_numChunks < MIN_CHUNKS)
    {
        log_warning("Number of chunks ({}) is too small, using minimum of {}", m_numChunks, MIN_CHUNKS);
        m_numChunks = MIN_CHUNKS;
    }
    else if (m_numChunks > MAX_CHUNKS)
    {
        log_warning("Number of chunks ({}) is too large, using maximum of {}", m_numChunks, MAX_CHUNKS);
        m_numChunks = MAX_CHUNKS;
    }

    const char *failGpu = getenv("__DCGM_DIAG_MEMTEST_FAIL_GPU");
    if (failGpu != nullptr && isdigit(failGpu[0]) && atoi(failGpu) == static_cast<int>(m_device->gpuId))
    {
        DCGM_LOG_INFO << "__DCGM_DIAG_MEMTEST_FAIL_GPU was set for this gpu";
        m_failGpu = true;
    }
}

int MemtestWorker::RunTests(MemoryChunkManager const &memoryManager)
{
    auto cudaOps = m_cudaOps;
    unsigned int i;
    unsigned int err = 0;

    auto runStart = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point end;
    uint64_t iteration = 0;

    while (!main_should_stop)
    {
        if (iteration % 10 == 0)
        {
            if (m_plugin.CheckGpuTemperature(m_plugin.GetMmeTestTestName(), m_dcgmRecorder, m_device->gpuId))
            {
                break;
            }
        }
        ++iteration;

        for (i = 0; i < DIM(cuda_memtests) && !main_should_stop; i++)
        {
            if (cuda_memtests[i].enabled)
            {
                DCGM_LOG_INFO << cuda_memtests[i].desc;
                auto start = std::chrono::steady_clock::now();
                err += cuda_memtests[i].func(m_device, memoryManager, cudaOps, m_cudaCommon);
                end = std::chrono::steady_clock::now();
                DCGM_LOG_INFO << "Test" << i << " finished in "
                              << std::chrono::duration_cast<std::chrono::seconds>(end - start).count() << " seconds";
            }
            // Break early if the tests are taking longer than testDuration to run
            if (std::chrono::duration_cast<std::chrono::seconds>(end - runStart).count() > m_testDuration)
            {
                break;
            }
        }

        // Quit before starting the next sequence of tests if the tests have already taken longer than testDuration to
        // run
        if (std::chrono::duration_cast<std::chrono::seconds>(end - runStart).count() > m_testDuration)
        {
            break;
        }
    }

    if (m_failGpu)
    {
        return 5; // return fake error count to trigger failure code
    }

    return err;
}


std::ostream &operator<<(std::ostream &os, cudaUUID_t const &value)
{
    os << fmt::format("{:02x}{:02x}{:02x}{:02x}-"
                      "{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-"
                      "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                      (unsigned char)value.bytes[0],
                      (unsigned char)value.bytes[1],
                      (unsigned char)value.bytes[2],
                      (unsigned char)value.bytes[3],
                      (unsigned char)value.bytes[4],
                      (unsigned char)value.bytes[5],
                      (unsigned char)value.bytes[6],
                      (unsigned char)value.bytes[7],
                      (unsigned char)value.bytes[8],
                      (unsigned char)value.bytes[9],
                      (unsigned char)value.bytes[10],
                      (unsigned char)value.bytes[11],
                      (unsigned char)value.bytes[12],
                      (unsigned char)value.bytes[13],
                      (unsigned char)value.bytes[14],
                      (unsigned char)value.bytes[15]);

    return os;
}

template <>
struct fmt::formatter<cudaUUID_t> : ostream_formatter
{};

/****************************************************************************/
void MemtestWorker::run()
{
    auto cudaOps = m_cudaOps;

    CUresult cuSt;
    auto constexpr minBlocks = 16;

    cudaDeviceProp prop {};
    if (auto cuErr = cudaOps.cudaGetDeviceProperties(&prop, m_device->cuDevice); cuErr != cudaSuccess)
    {
        log_error("cudaGetDeviceProperties failed for gpu {} (CUDA device: {:x}) with error: ({}) {}",
                  m_device->gpuId,
                  m_device->cuDevice,
                  cuErr,
                  cudaOps.cudaGetErrorString(cuErr));
        return;
    }

    size_t totmem = prop.totalGlobalMem;

    if (IsSmallFrameBufferModeSet())
    {
        totmem = std::min((size_t)128 * 1024 * 1024, totmem);
        DCGM_LOG_DEBUG << "Setting small FB mode total size " << totmem;
    }

    size_t tot_num_blocks = totmem / BLOCKSIZE;
    // need to leave a little headroom or later calls will fail
    if (tot_num_blocks <= minBlocks)
    {
        log_info("Total memory is too small to run memtest on gpu {}", m_device->gpuId);
        m_gpuResults.skipped[m_device->gpuId] = 1;
        m_plugin.AddInfoVerboseForGpu(m_plugin.GetMmeTestTestName(),
                                      m_device->gpuId,
                                      fmt::format("Total memory [{}] is too small to run memtest.", totmem));
        return;
    }
    tot_num_blocks -= minBlocks;

    cuSt = cudaOps.cuCtxSetCurrent(m_device->cuContext);
    if (cuSt)
    {
        DCGM_LOG_ERROR << "cuCtxSetCurrent failed for gpu " << m_device->gpuId << ": " << cuSt;
        return;
    }

    DCGM_LOG_INFO << "Attached to device " << m_device->gpuId << " successfully.";
    log_debug("CUDA Device Props: Name={}, UUID={:16s}, PCI={:04x}:{:02x}:{:02x}",
              prop.name,
              prop.uuid,
              prop.pciDomainID,
              prop.pciBusID,
              prop.pciDeviceID);

    size_t freeMem               = 0;
    size_t totalMem              = 0;
    double minAllocationFraction = m_testParameters->GetDouble(MEMTEST_STR_MIN_ALLOCATION_PERCENTAGE) / 100.0;
    if (minAllocationFraction <= 0.0 || minAllocationFraction > 1.0)
    {
        log_warning("Invalid minimum allocation percentage: {}%. Defaulting to {}%",
                    minAllocationFraction * 100,
                    DEFAULT_MIN_ALLOCATION_PERCENTAGE);
        minAllocationFraction = DEFAULT_MIN_ALLOCATION_PERCENTAGE / 100.0;
    }

    if (auto st = cudaOps.cudaMemGetInfo(&freeMem, &totalMem); st != cudaSuccess)
    {
        log_error("cudaMemGetInfo failed for gpu {} with error: ({}) {}",
                  m_device->gpuId,
                  st,
                  cudaOps.cudaGetErrorString(st));
        return;
    }
    log_debug("freeMem: {}, totalMem: {} for GPU {}", freeMem, totalMem, m_device->gpuId);

    if (freeMem < totalMem * minAllocationFraction)
    {
        auto const msg = fmt::format("Free memory is less than {}% of total memory. Skipping memtest.",
                                     minAllocationFraction * 100);
        log_info(msg);
        m_gpuResults.skipped[m_device->gpuId] = 1;
        m_plugin.AddInfoVerboseForGpu(m_plugin.GetMmeTestTestName(), m_device->gpuId, msg);
        return;
    }

    if (allocate_small_mem(cudaOps) != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << " Could not allocate memory from the GPU";
        return;
    }

    auto freeMemBlocks = freeMem / BLOCKSIZE;
    if (freeMemBlocks <= minBlocks)
    {
        log_info("Not enough memory to run memtest on gpu {}", m_device->gpuId);
        m_gpuResults.skipped[m_device->gpuId] = 1;
        m_plugin.AddInfoVerboseForGpu(m_plugin.GetMmeTestTestName(),
                                      m_device->gpuId,
                                      fmt::format("Not enough memory to run memtest. Free memory: [{}]", freeMem));
        return;
    }
    tot_num_blocks = std::min(tot_num_blocks, freeMemBlocks - minBlocks);
    cudaError_t st = cudaSuccess;
    do
    {
        if (tot_num_blocks <= minBlocks)
        {
            log_error("Cannot allocate any memory from GPU {}", m_device->gpuId);
            m_gpuResults.skipped[m_device->gpuId] = 1;
            m_plugin.AddInfoVerboseForGpu(
                m_plugin.GetMmeTestTestName(),
                m_device->gpuId,
                fmt::format("Cannot allocate memory from GPU {} for doing memtest.", m_device->gpuId));
            return;
        }
        tot_num_blocks -= minBlocks;
        log_debug("Trying to allocate {} MB for gpu {}", tot_num_blocks, m_device->gpuId);
        if (st = m_memoryManager.Initialize(tot_num_blocks, m_numChunks, m_useMappedMemory); st != cudaSuccess)
        {
            log_error("MemoryChunkManager::Initialize failed for gpu {}", m_device->gpuId);
        }
    } while (st != cudaSuccess);

    DCGM_LOG_INFO << "Allocated " << tot_num_blocks << " MB in " << m_memoryManager.GetNumChunks() << " chunks for gpu "
                  << m_device->gpuId;

    m_gpuResults.errors[m_device->gpuId] = RunTests(m_memoryManager);
}


unsigned int error_checking(const char * /*msg*/, unsigned int blockidx, CudaOpsAnyRef cudaOps)
{
    unsigned int err = 0;
    unsigned long host_err_addr[MAX_ERR_RECORD_COUNT];
    unsigned long host_err_expect[MAX_ERR_RECORD_COUNT];
    unsigned long host_err_current[MAX_ERR_RECORD_COUNT];
    unsigned long host_err_second_read[MAX_ERR_RECORD_COUNT];
    unsigned int i;

    cudaOps.cudaMemcpy((void *)&err, (void *)err_count, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    CUERR;
    cudaOps.cudaMemcpy((void *)&host_err_addr[0],
                       (void *)err_addr,
                       sizeof(unsigned long) * MAX_ERR_RECORD_COUNT,
                       cudaMemcpyDeviceToHost);
    CUERR;
    cudaOps.cudaMemcpy((void *)&host_err_expect[0],
                       (void *)err_expect,
                       sizeof(unsigned long) * MAX_ERR_RECORD_COUNT,
                       cudaMemcpyDeviceToHost);
    CUERR;
    cudaOps.cudaMemcpy((void *)&host_err_current[0],
                       (void *)err_current,
                       sizeof(unsigned long) * MAX_ERR_RECORD_COUNT,
                       cudaMemcpyDeviceToHost);
    CUERR;
    cudaOps.cudaMemcpy((void *)&host_err_second_read[0],
                       (void *)err_second_read,
                       sizeof(unsigned long) * MAX_ERR_RECORD_COUNT,
                       cudaMemcpyDeviceToHost);
    CUERR;

    if (err)
    {
        DCGM_LOG_ERROR << err << " errors found in block " << blockidx;
        DCGM_LOG_ERROR << "the last " << std::min((unsigned int)MAX_ERR_RECORD_COUNT, err) << " error addresses are:\t";

        for (i = 0; i < std::min((unsigned int)MAX_ERR_RECORD_COUNT, err); i++)
        {
            DCGM_LOG_ERROR << host_err_addr[i] << "\t";
        }

        for (i = 0; i < std::min((unsigned int)MAX_ERR_RECORD_COUNT, err); i++)
        {
            DCGM_LOG_ERROR << ":" << i << "th error, expected value=" << host_err_expect[i]
                           << ", current value=" << host_err_current[i];
            DCGM_LOG_ERROR << "(second_read=" << host_err_second_read[i] << ", expect=" << host_err_expect[i];
        }

        cudaOps.cudaMemset(err_count, 0, sizeof(unsigned int));
        CUERR;
        cudaOps.cudaMemset((void *)&err_addr[0], 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
        CUERR;
        cudaOps.cudaMemset((void *)&err_expect[0], 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
        CUERR;
        cudaOps.cudaMemset((void *)&err_current[0], 0, sizeof(unsigned long) * MAX_ERR_RECORD_COUNT);
        CUERR;
    }

    return err;
}


/******************************************************************************
 * Test0 [Walking 1 bit]
 * This test changes one bit a time in memory address to see it
 * goes to a different memory location. It is designed to test
 * the address wires.
 *****************************************************************************/

int test0(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;

    void *paramsGlobalWrite[2] = { 0 };
    void *paramsGlobalRead[7]  = { 0 };
    void *paramsWrite[2]       = { 0 };
    void *paramsRead[7]        = { 0 };

    unsigned int i;
    unsigned int err = 0;
    char *loc;

    paramsGlobalRead[2] = &err_count;
    paramsGlobalRead[3] = &err_addr;
    paramsGlobalRead[4] = &err_expect;
    paramsGlobalRead[5] = &err_current;
    paramsGlobalRead[6] = &err_second_read;

    paramsWrite[0] = &loc;

    paramsRead[0] = &loc;
    paramsRead[2] = &err_count;
    paramsRead[3] = &err_addr;
    paramsRead[4] = &err_expect;
    paramsRead[5] = &err_current;
    paramsRead[6] = &err_second_read;

    // Global address test: Phase 1 - Write for ALL chunks first
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *chunkPtr = memoryManager.GetChunkStart(chunkIndex);
        char *chunkEnd = memoryManager.GetChunkEnd(chunkIndex);

        // Update parameters for this chunk
        paramsGlobalWrite[0] = &chunkPtr;
        paramsGlobalWrite[1] = &chunkEnd;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest0GlobalWrite, 1, 1, 1, 1, 1, 1, 0, 0, paramsGlobalWrite, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      test0_global_write_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
    }

    // Global address test: Phase 2 - Read for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *chunkPtr = memoryManager.GetChunkStart(chunkIndex);
        char *chunkEnd = memoryManager.GetChunkEnd(chunkIndex);

        // Update parameters for this chunk
        paramsGlobalRead[0] = &chunkPtr;
        paramsGlobalRead[1] = &chunkEnd;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest0GlobalRead, 1, 1, 1, 1, 1, 1, 0, 0, paramsGlobalRead, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      test0_global_read_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }

        err += error_checking("test0 on global address", chunkIndex, cudaOps);
    }

    // Phase-based iteration structure
    for (unsigned int ite = 0; ite < NUM_ITERATIONS; ite++)
    {
        // Phase 1: Write phase for ALL chunks
        for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
        {
            char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
            char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
            unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

            paramsWrite[1] = &end_ptr;

            for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
            {
                dim3 grid;
                grid.x = GRIDSIZE;
                loc    = ptr + i * BLOCKSIZE;

                cuRes = cudaOps.cuLaunchKernel(
                    gpu->cuFuncTest0Write, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsWrite, 0);
                if (cuRes != CUDA_SUCCESS)
                {
                    auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                    LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                              memtestPlugin,
                                              memtestPlugin->GetMmeTestTestName(),
                                              test0_write_func_name,
                                              cuRes,
                                              gpu->gpuId);
                    goto cleanup;
                }
            }
        }

        // Phase 2: Read phase for ALL chunks
        for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
        {
            char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
            char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
            unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

            paramsRead[1] = &end_ptr;

            for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
            {
                dim3 grid;
                grid.x = GRIDSIZE;
                loc    = ptr + i * BLOCKSIZE;

                cuRes = cudaOps.cuLaunchKernel(
                    gpu->cuFuncTest0Read, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsRead, 0);
                if (CUDA_SUCCESS != cuRes)
                {
                    DCGM_LOG_ERROR << "Could not launch kernel " << test0_read_func_name << ": " << cuRes;
                    goto cleanup;
                }

                err += error_checking(
                    __FUNCTION__, i + chunkIndex * memoryManager.GetNominalChunkSizeInBlocks(), cudaOps);
            }
        }
    }

cleanup:
    return err;
}

/*******************************************************************************
 * test1
 * Each Memory location is filled with its own address. The next kernel checks
 * if the value in each memory location still agrees with the address.
 ******************************************************************************/

int test1(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;

    void *paramsWrite[3] = { 0 };
    void *paramsRead[7]  = { 0 };

    unsigned int err = 0;
    unsigned int i;
    char *loc;

    paramsWrite[0] = &loc;
    paramsWrite[2] = &err_count;

    paramsRead[0] = &loc;
    paramsRead[2] = &err_count;
    paramsRead[3] = &err_addr;
    paramsRead[4] = &err_expect;
    paramsRead[5] = &err_current;
    paramsRead[6] = &err_second_read;

    // Phase 1: Write phase for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        // Update parameters for this chunk
        paramsWrite[1] = &end_ptr;

        for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes
                = cudaOps.cuLaunchKernel(gpu->cuFuncTest1Write, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsWrite, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test1_write_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
        }
    }

    // Phase 2: Read phase for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        // Update parameters for this chunk
        paramsRead[1] = &end_ptr;

        for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest1Read, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsRead, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test1_read_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }

            err += error_checking(
                "test1 on reading", i + chunkIndex * memoryManager.GetNominalChunkSizeInBlocks(), cudaOps);
        }
    }

cleanup:
    return err;
}

unsigned int move_inv_test(memtest_device_p gpu,
                           char *ptr,
                           unsigned int tot_num_blocks,
                           unsigned int p1,
                           unsigned int p2,
                           unsigned int sleepSeconds,
                           CudaOpsAnyRef cudaOps,
                           CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;
    unsigned int err = 0;
    unsigned int i;
    char *loc;
    char *end_ptr = ptr + tot_num_blocks * BLOCKSIZE;

    void *paramsWrite[3]     = { 0 };
    void *paramsReadWrite[9] = { 0 };
    void *paramsRead[8]      = { 0 };

    paramsWrite[0] = &loc;
    paramsWrite[1] = &end_ptr;
    paramsWrite[2] = &p1;

    paramsReadWrite[0] = &loc;
    paramsReadWrite[1] = &end_ptr;
    paramsReadWrite[2] = &p1;
    paramsReadWrite[3] = &p2;
    paramsReadWrite[4] = &err_count;
    paramsReadWrite[5] = &err_addr;
    paramsReadWrite[6] = &err_expect;
    paramsReadWrite[7] = &err_current;
    paramsReadWrite[8] = &err_second_read;

    paramsRead[0] = &loc;
    paramsRead[1] = &end_ptr;
    paramsRead[2] = &p2;
    paramsRead[3] = &err_count;
    paramsRead[4] = &err_addr;
    paramsRead[5] = &err_expect;
    paramsRead[6] = &err_current;
    paramsRead[7] = &err_second_read;

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncMoveInvWrite, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsWrite, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      move_inv_write_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
    }

    if (sleepSeconds > 0)
    {
        DCGM_LOG_INFO << "move_inv_test sleeping for " << sleepSeconds << " seconds";
        sleep(sleepSeconds);
    }

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(
            gpu->cuFuncMoveInvReadWrite, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsReadWrite, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      move_inv_readwrite_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
        err += error_checking("move_inv_readwrite", i, cudaOps);
    }

    if (sleepSeconds > 0)
    {
        DCGM_LOG_INFO << "move_inv_test sleeping for " << sleepSeconds << " seconds";
        sleep(sleepSeconds);
    }

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncMoveInvRead, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsRead, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      move_inv_read_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
        err += error_checking("move_inv_read", i, cudaOps);
    }

cleanup:
    return err;
}

/*******************************************************************************
 * Test 2 [Moving inversions, ones&zeros]
 * This test uses the moving inversions algorithm with patterns of all ones and
 * zeros.
 ******************************************************************************/

int test2(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    unsigned int err = 0;
    unsigned int p1  = 0;
    unsigned int p2  = ~p1;

    // First pass: Moving inversions test with pattern p1 and p2 for ALL chunks
    DCGM_LOG_DEBUG << "Test2: Moving inversions test, with pattern " << p1 << " and " << p2;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        err += move_inv_test(gpu, ptr, tot_num_blocks, p1, p2, 0, cudaOps, cudaCommon);
    }

    // Second pass: Moving inversions test with pattern p2 and p1 for ALL chunks
    DCGM_LOG_DEBUG << "Test2: Moving inversions test, with pattern " << p2 << " and " << p1;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        err += move_inv_test(gpu, ptr, tot_num_blocks, p2, p1, 0, cudaOps, cudaCommon);
    }

    return err;
}

/*******************************************************************************
 * Test 3 [Moving inversions, 8 bit pat]
 * This is the same as test 1 but uses a 8 bit wide pattern of "walking" ones
 * and zeros. This test will better detect subtle errors in "wide" memory chips.
 ******************************************************************************/

int test3(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    unsigned int err = 0;
    unsigned int p0  = 0x80;
    unsigned int p1  = p0 | (p0 << 8) | (p0 << 16) | (p0 << 24);
    unsigned int p2  = ~p1;

    // First pass: Moving inversions test with pattern p1 and p2 for ALL chunks
    DCGM_LOG_DEBUG << "Test3: Moving inversions test, with pattern " << p1 << " and " << p2;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        err += move_inv_test(gpu, ptr, tot_num_blocks, p1, p2, 0, cudaOps, cudaCommon);
    }

    // Second pass: Moving inversions test with pattern p2 and p1 for ALL chunks
    DCGM_LOG_DEBUG << "Test3: Moving inversions test, with pattern " << p2 << " and " << p1;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        err += move_inv_test(gpu, ptr, tot_num_blocks, p2, p1, 0, cudaOps, cudaCommon);
    }

    return err;
}

/*******************************************************************************
 * Test 4 [Moving inversions, random pattern]
 * Test 4 uses the same algorithm as test 1 but the data pattern is a random
 * number and it's complement. This test is particularly effective in finding
 * difficult to detect data sensitive errors. A total of 60 patterns are used.
 * The random number sequence is different with each pass so multiple passes
 * increase effectiveness.
 ******************************************************************************/

int test4(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    unsigned int p1, p2;
    unsigned int err = 0;

    std::random_device rd;
    std::mt19937 mt(rd());

    p1 = mt();
    p2 = ~p1;

    // Process each chunk
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        DCGM_LOG_DEBUG << "Test4: Moving inversions test, with random pattern " << p1 << " and " << p2;

        err += move_inv_test(gpu, ptr, tot_num_blocks, p1, p2, 0, cudaOps, cudaCommon);
    }

    return err;
}

/*******************************************************************************
 * Test 5 [Block move, 64 moves]
 * This test stresses memory by moving block memories. Memory is initialized
 * with shifting patterns that are inverted every 8 bytes. Then blocks of
 * memory are moved around. After the moves are completed the data patterns are
 * checked. Because the data is checked only after the memory moves are
 * completed it is not possible to know where the error occurred.  The addresses
 * reported are only for where the bad pattern was found.
 ******************************************************************************/

int test5(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;
    unsigned int err = 0;
    unsigned int i;

    void *paramsInit[2]  = { 0 };
    void *paramsCheck[7] = { 0 };

    char *loc;

    paramsInit[0] = &loc;

    paramsCheck[0] = &loc;
    paramsCheck[2] = &err_count;
    paramsCheck[3] = &err_addr;
    paramsCheck[4] = &err_expect;
    paramsCheck[5] = &err_current;
    paramsCheck[6] = &err_second_read;

    // Phase 1: Initialize patterns for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        // Update parameters for this chunk
        paramsInit[1] = &end_ptr;

        for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest5Init, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsInit, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test5_init_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
        }
    }

    // Phase 2: Move memory blocks for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        // Update parameters for this chunk
        paramsInit[1] = &end_ptr;

        for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest5Move, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsInit, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test5_move_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
        }
    }

    // Phase 3: Check patterns for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        // Update parameters for this chunk
        paramsCheck[1] = &end_ptr;

        for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes
                = cudaOps.cuLaunchKernel(gpu->cuFuncTest5Check, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsCheck, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test5_check_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
            err += error_checking(
                "test5[check]", i + chunkIndex * memoryManager.GetNominalChunkSizeInBlocks(), cudaOps);
        }
    }

cleanup:
    return err;
}

unsigned int movinv32(memtest_device_p gpu,
                      char *ptr,
                      unsigned int tot_num_blocks,
                      unsigned int pattern,
                      unsigned int lb,
                      unsigned int sval,
                      unsigned int offset,
                      CudaOpsAnyRef cudaOps,
                      CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;

    unsigned int err = 0;
    unsigned int i;

    char *loc;
    char *end_ptr = ptr + tot_num_blocks * BLOCKSIZE;

    void *paramsWrite[6] = { 0 };
    void *paramsRead[11] = { 0 };

    paramsWrite[0] = &loc;
    paramsWrite[1] = &end_ptr;
    paramsWrite[2] = &pattern;
    paramsWrite[3] = &lb;
    paramsWrite[4] = &sval;
    paramsWrite[5] = &offset;

    paramsRead[0]  = &loc;
    paramsRead[1]  = &end_ptr;
    paramsRead[2]  = &pattern;
    paramsRead[3]  = &lb;
    paramsRead[4]  = &sval;
    paramsRead[5]  = &offset;
    paramsRead[6]  = &err_count;
    paramsRead[7]  = &err_addr;
    paramsRead[8]  = &err_expect;
    paramsRead[9]  = &err_current;
    paramsRead[10] = &err_second_read;

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes
            = cudaOps.cuLaunchKernel(gpu->cuFuncMoveInv32Write, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsWrite, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      movinv32_write_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
    }

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(
            gpu->cuFuncMoveInv32ReadWrite, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsRead, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      movinv32_readwrite_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }

        err += error_checking("test6[moving inversion 32 readwrite]", i, cudaOps);
    }

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncMoveInv32Read, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsRead, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      movinv32_read_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }

        err += error_checking("test6[moving inversion 32 read]", i, cudaOps);
    }

cleanup:
    return err;
}

/*******************************************************************************
 * Test 6 [Moving inversions, 32 bit pat]
 * This is a variation of the moving inversions algorithm that shifts the data
 * pattern left one bit for each successive address. The starting bit position
 * is shifted left for each pass. To use all possible data patterns 32 passes
 * are required.  This test is quite effective at detecting data sensitive
 * errors but the execution time is long.
 ******************************************************************************/

int test6(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    unsigned int i;
    unsigned int pattern;
    unsigned int err = 0;

    for (i = 0, pattern = 1; i < 32; pattern = pattern << 1, i++)
    {
        DCGM_LOG_DEBUG << "Test6[move inversion 32 bits test]: pattern =" << pattern << ", offset=" << i;

        // Process each chunk for this pattern
        for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
        {
            char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
            unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

            err += movinv32(gpu, ptr, tot_num_blocks, pattern, 1, 0, i, cudaOps, cudaCommon);
        }

        DCGM_LOG_DEBUG << "Test6[move inversion 32 bits test]: pattern =" << ~pattern << ", offset=" << i;

        // Process each chunk for the complement pattern
        for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
        {
            char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
            unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

            err += movinv32(gpu, ptr, tot_num_blocks, ~pattern, 0xfffffffe, 1, i, cudaOps, cudaCommon);
        }
    }

    return err;
}

/******************************************************************************
 * Test 7 [Random number sequence]
 * This test writes a series of random numbers into memory.  A block (1 MB) of
 * memory is initialized with random patterns. These patterns and their
 * complements are used in moving inversions test with rest of memory.
 ******************************************************************************/

int test7(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;
    unsigned int *host_buf;
    if (host_buf = (unsigned int *)malloc(BLOCKSIZE); host_buf == nullptr)
    {
        return -1;
    }
    unsigned int err = 0;
    unsigned int i;

    std::random_device rd;
    std::mt19937 mt(rd());

    for (i = 0; i < BLOCKSIZE / sizeof(unsigned int); i++)
    {
        host_buf[i] = mt();
    }

    // Initialize first block of each chunk with the same random pattern
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr = memoryManager.GetChunkStart(chunkIndex);
        if (auto res = cudaOps.cudaMemcpy(ptr, host_buf, BLOCKSIZE, cudaMemcpyHostToDevice); res != cudaSuccess)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(
                cudaCommon, memtestPlugin, memtestPlugin->GetMmeTestTestName(), test7_write_func_name, res, gpu->gpuId);
            goto cleanup;
        }
    }

    // Phase 1: Write phase for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        char *loc;
        void *paramsWrite[4] = { 0 };
        paramsWrite[0]       = &loc;
        paramsWrite[1]       = &end_ptr;
        paramsWrite[2]       = &ptr;
        paramsWrite[3]       = &err_count;

        for (i = 1; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes
                = cudaOps.cuLaunchKernel(gpu->cuFuncTest7Write, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsWrite, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test7_write_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
        }
    }

    // Phase 2: ReadWrite phase for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        char *loc;
        void *paramsReadWrite[8] = { 0 };
        paramsReadWrite[0]       = &loc;
        paramsReadWrite[1]       = &end_ptr;
        paramsReadWrite[2]       = &ptr;
        paramsReadWrite[3]       = &err_count;
        paramsReadWrite[4]       = &err_addr;
        paramsReadWrite[5]       = &err_expect;
        paramsReadWrite[6]       = &err_current;
        paramsReadWrite[7]       = &err_second_read;

        for (i = 1; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes = cudaOps.cuLaunchKernel(
                gpu->cuFuncTest7ReadWrite, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsReadWrite, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test7_readwrite_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
            err += error_checking("test7_readwrite", i, cudaOps);
        }
    }

    // Phase 3: Read phase for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        char *end_ptr               = memoryManager.GetChunkEnd(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        char *loc;
        void *paramsReadWrite[8] = { 0 };
        paramsReadWrite[0]       = &loc;
        paramsReadWrite[1]       = &end_ptr;
        paramsReadWrite[2]       = &ptr;
        paramsReadWrite[3]       = &err_count;
        paramsReadWrite[4]       = &err_addr;
        paramsReadWrite[5]       = &err_expect;
        paramsReadWrite[6]       = &err_current;
        paramsReadWrite[7]       = &err_second_read;

        for (i = 1; i < tot_num_blocks; i += GRIDSIZE)
        {
            dim3 grid;
            grid.x = GRIDSIZE;
            loc    = ptr + i * BLOCKSIZE;

            cuRes = cudaOps.cuLaunchKernel(
                gpu->cuFuncTest7Read, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsReadWrite, 0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test7_read_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }

            err += error_checking("test7_read", i, cudaOps);
        }
    }

cleanup:

    free(host_buf);

    return err;
}

unsigned int modtest(memtest_device_p gpu,
                     char *ptr,
                     unsigned int tot_num_blocks,
                     unsigned int offset,
                     unsigned int p1,
                     unsigned int p2,
                     CudaOpsAnyRef cudaOps,
                     CudaCommonAnyRef cudaCommon)
{
    CUresult cuRes;

    unsigned int err = 0;
    unsigned int i;
    char *end_ptr = ptr + tot_num_blocks * BLOCKSIZE;
    char *loc;

    void *paramsWrite[5] = { 0 };
    void *paramsRead[9]  = { 0 };

    paramsWrite[0] = &loc;
    paramsWrite[1] = &end_ptr;
    paramsWrite[2] = &offset;
    paramsWrite[3] = &p1;
    paramsWrite[4] = &p2;

    paramsRead[0] = &loc;
    paramsRead[1] = &end_ptr;
    paramsRead[2] = &offset;
    paramsRead[3] = &p1;
    paramsRead[4] = &err_count;
    paramsRead[5] = &err_addr;
    paramsRead[6] = &err_expect;
    paramsRead[7] = &err_current;
    paramsRead[8] = &err_second_read;

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncModTestWrite, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsWrite, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      modtest_write_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
    }

    for (i = 0; i < tot_num_blocks; i += GRIDSIZE)
    {
        dim3 grid;
        grid.x = GRIDSIZE;
        loc    = ptr + i * BLOCKSIZE;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncModTestRead, grid.x, grid.y, grid.z, 1, 1, 1, 0, 0, paramsRead, 0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      modtest_read_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }

        err += error_checking("test8[mod test, read", i, cudaOps);
    }

cleanup:
    return err;
}

/*******************************************************************************
 * Test 8 [Modulo 20, random pattern]
 * A random pattern is generated. This pattern is used to set every 20th memory
 * location in memory. The rest of the memory location is set to the compliment
 * of the pattern. Repeat this for 20 times and each time the memory location to
 * set the pattern is shifted right.
 ******************************************************************************/

int test8(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    unsigned int i;
    unsigned int err = 0;
    unsigned int p1, p2 = 0;

    std::random_device rd;
    std::mt19937 mt(rd());

    p1 = mt();
    p2 = ~p1;

    DCGM_LOG_INFO << "test8[mod test]: p1=" << p1 << ", p2=" << p2;
    for (i = 0; i < MOD_SZ; i++)
    {
        // Process each chunk for this offset
        for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
        {
            char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
            unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

            err += modtest(gpu, ptr, tot_num_blocks, i, p1, p2, cudaOps, cudaCommon);
        }
    }

    return err;
}

/******************************************************************************
 * Test 9 [Bit fade test, 90 min, 2 patterns]
 * The bit fade test initializes all of memory with a pattern and then
 * sleeps for 90 minutes. Then memory is examined to see if any memory bits
 * have changed. All ones and all zero patterns are used. This test takes
 * 3 hours to complete.  The Bit Fade test is disabled by default
 ******************************************************************************/

int test9(memtest_device_p gpu,
          MemoryChunkManager const &memoryManager,
          CudaOpsAnyRef cudaOps,
          CudaCommonAnyRef cudaCommon)
{
    unsigned int err = 0;
    unsigned int p1  = 0;
    unsigned int p2  = ~p1;

    // First pass: Moving inversions test with pattern p1 and p2 for ALL chunks
    DCGM_LOG_DEBUG << "Test9: Moving inversions test, with pattern " << p1 << " and " << p2;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        err += move_inv_test(gpu, ptr, tot_num_blocks, p1, p2, 60, cudaOps, cudaCommon);
    }

    // Second pass: Moving inversions test with pattern p2 and p1 for ALL chunks
    DCGM_LOG_DEBUG << "Test9: Moving inversions test, with pattern " << p2 << " and " << p1;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);

        err += move_inv_test(gpu, ptr, tot_num_blocks, p2, p1, 60, cudaOps, cudaCommon);
    }

    return err;
}

/*******************************************************************************
 * Test10 [memory stress test]
 * Stress memory as much as we can. A random pattern is generated and a kernel
 * of large grid size * and block size is launched to set all memory to the
 * pattern. A new read and write kernel is launched * immediately after the
 * previous write kernel to check if there is any errors in memory and set the
 * memory to the compliment. This process is repeated for 1000 times for one
 * pattern. The kernel is written as to achieve the maximum bandwidth between
 * the global memory and GPU. This will increase the chance of catching software
 * error. In practice, this test is quite useful to flush hardware errors as well.
 ******************************************************************************/

#define STRESS_BLOCKSIZE 64
#define STRESS_GRIDSIZE  (1024 * 32)
int test10(memtest_device_p gpu,
           MemoryChunkManager const &memoryManager,
           CudaOpsAnyRef cudaOps,
           CudaCommonAnyRef cudaCommon)
{
    unsigned int err = 0;
    unsigned long p1, p2;
    float elapsedtime;

    cudaStream_t stream;
    cudaEvent_t start, stop;
    CUresult cuRes;

    dim3 gridDim(STRESS_GRIDSIZE);
    dim3 blockDim(STRESS_BLOCKSIZE);

    void *paramsWrite[3]     = { 0 };
    void *paramsReadWrite[9] = { 0 };

    std::random_device rd;
    std::mt19937_64 mt(rd());

    p1 = mt();
    p2 = ~p1;

    cuRes = cudaOps.cuStreamCreate(&stream, CU_STREAM_DEFAULT);
    if (cuRes)
    {
        DCGM_LOG_ERROR << "cuStreamCreate() in test10 failed: " << cuRes;
        return -1;
    }
    cuRes = cudaOps.cuEventCreate(&start, CU_EVENT_DEFAULT);
    if (cuRes)
    {
        DCGM_LOG_ERROR << "cuEventCreate(start) in test10 failed: " << cuRes;
        return -1;
    }
    cuRes = cudaOps.cuEventCreate(&stop, CU_EVENT_DEFAULT);
    if (cuRes)
    {
        cudaOps.cuEventDestroy(start);
        DCGM_LOG_ERROR << "cuEventCreate(stop) in test10 failed: " << cuRes;
        return -1;
    }

    cuRes = cudaOps.cuEventRecord(start, stream);
    if (cuRes)
    {
        cudaOps.cuEventDestroy(start);
        cudaOps.cuEventDestroy(stop);
        DCGM_LOG_ERROR << "cuEventRecord() in test10 failed: " << cuRes;
        return -1;
    }

    DCGM_LOG_INFO << "Test10 with pattern=0x" << p1;

    // Phase 1: Initial write phase for ALL chunks
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
        unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);
        unsigned long long size     = tot_num_blocks * BLOCKSIZE;

        paramsWrite[0] = &ptr;
        paramsWrite[1] = &size;
        paramsWrite[2] = &p1;

        cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest10Write,
                                       gridDim.x,
                                       gridDim.y,
                                       gridDim.z,
                                       blockDim.x,
                                       blockDim.y,
                                       blockDim.z,
                                       0,
                                       0,
                                       paramsWrite,
                                       0);
        if (cuRes != CUDA_SUCCESS)
        {
            auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
            LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                      memtestPlugin,
                                      memtestPlugin->GetMmeTestTestName(),
                                      test10_write_func_name,
                                      cuRes,
                                      gpu->gpuId);
            goto cleanup;
        }
    }

    // Phase 2: Iterative readwrite phases for ALL chunks
    for (unsigned int i = 0; i < NUM_ITERATIONS; i++)
    {
        for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
        {
            char *ptr                   = memoryManager.GetChunkStart(chunkIndex);
            unsigned int tot_num_blocks = memoryManager.GetChunkBlockCount(chunkIndex);
            unsigned long long size     = tot_num_blocks * BLOCKSIZE;

            paramsReadWrite[0] = &ptr;
            paramsReadWrite[1] = &size;
            paramsReadWrite[2] = &p1;
            paramsReadWrite[3] = &p2;
            paramsReadWrite[4] = &err_count;
            paramsReadWrite[5] = &err_addr;
            paramsReadWrite[6] = &err_expect;
            paramsReadWrite[7] = &err_current;
            paramsReadWrite[8] = &err_second_read;

            cuRes = cudaOps.cuLaunchKernel(gpu->cuFuncTest10ReadWrite,
                                           gridDim.x,
                                           gridDim.y,
                                           gridDim.z,
                                           blockDim.x,
                                           blockDim.y,
                                           blockDim.z,
                                           0,
                                           0,
                                           paramsReadWrite,
                                           0);
            if (cuRes != CUDA_SUCCESS)
            {
                auto *memtestPlugin = static_cast<MemtestPlugin *>(gpu->nvvsDevice->GetPlugin());
                LOG_CUDA_ERROR_FOR_PLUGIN(cudaCommon,
                                          memtestPlugin,
                                          memtestPlugin->GetMmeTestTestName(),
                                          test10_readwrite_func_name,
                                          cuRes,
                                          gpu->gpuId);
                goto cleanup;
            }
        }

        p1 = ~p1;
        p2 = ~p2;
    }

cleanup:
    cuRes = cudaOps.cuEventRecord(stop, stream);
    if (CUDA_SUCCESS != cuRes)
    {
        DCGM_LOG_WARNING << "cuEventRecord() in test10 failed: " << cuRes;
    }
    cudaOps.cuEventSynchronize(stop);
    err = error_checking("test10[Memory stress test]", 0, cudaOps);
    cudaOps.cuEventElapsedTime(&elapsedtime, start, stop);

    // Calculate total blocks across all chunks for bandwidth calculation
    unsigned int total_blocks = 0;
    for (size_t chunkIndex = 0; chunkIndex < memoryManager.GetNumChunks(); chunkIndex++)
    {
        total_blocks += memoryManager.GetChunkBlockCount(chunkIndex);
    }

    DCGM_LOG_DEBUG << "test10: elapsedtime=" << elapsedtime
                   << ", bandwidth=" << ((2 * NUM_ITERATIONS + 1) * total_blocks / elapsedtime) << "GB/s";

    cudaOps.cuEventDestroy(start);
    cudaOps.cuEventDestroy(stop);

    cudaOps.cuStreamDestroy(stream);

    return err;
}

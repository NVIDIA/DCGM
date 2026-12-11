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
#include "dcgm_fields.h"
#define __STDC_LIMIT_MACROS
#include <DcgmOpsAnyRef.hpp>
#include <DcgmOpsAnyUniquePtr.hpp>
#include <EarlyFailChecker.h>
#include <charconv>
#include <fmt/format.h>
#include <numeric>
#include <stdint.h>
#include <string>
#include <utility>

#include "DiagnosticPlugin.h"
#include "gpuburn_ptx_string.h"

/*
 * This code is adapted from Gpu Burn, written by Ville Tomonen. He wrote it under
 * the following license:
 */

/*
 * Copyright (c) 2016, Ville Timonen
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
 * ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * The views and conclusions contained in the software and documentation are those
 * of the authors and should not be interpreted as representing official policies,
 * either expressed or implied, of the FreeBSD Project.
 */


// Used to report op/s, measured through Visual Profiler, CUBLAS from CUDA 7.5
// (Seems that they indeed take the naive dim^3 approach)
#define OPS_PER_2048_MUL 17188257792ul

/*
 * OPS_PER_2048_MUL is based on the number of OPS performed for a 2048 x 2048 x 2048 matrix
 * This function calculates how many OPS we're running based on actual matrix dimensions and
 * converts the result to gigaflops.
 */
double CalculateGFlopsMultiplier(unsigned int matrixDim)
{
    double ratioTo2048 = matrixDim / 2048.0;
    double opsRatio    = ratioTo2048 * ratioTo2048 * ratioTo2048;
    return OPS_PER_2048_MUL * opsRatio / 1024.0 / 1024.0 / 1024.0;
}

/*****************************************************************************/
/*
 * GpuBurnPlugin Implementation
 */
/*****************************************************************************/
GpuBurnPlugin::GpuBurnPlugin(dcgmHandle_t handle,
                             DcgmNs::DcgmOpsAnyUniquePtr dcgmOps,
                             CudaOpsAnyUniquePtr cudaOps,
                             CublasOpsAnyUniquePtr cublasOps,
                             CudaCommonAnyUniquePtr cudaCommon,
                             NvvsCommon &nvvsCommon)
    : Plugin(dcgmOps.AsAnyRef())
    , m_dcgmOpsUnique(std::move(dcgmOps))
    , m_testParameters(new TestParameters())
    , m_cudaOps(std::move(cudaOps))
    , m_cublasOps(std::move(cublasOps))
    , m_cudaCommon(std::move(cudaCommon))
    , m_dcgmRecorder(handle, m_dcgmOps, nvvsCommon)
    , m_handle(handle)
    , m_dcgmRecorderInitialized(true)
    , m_dcgmCommErrorOccurred(false)
    , m_explicitTests(false)
    , m_testDuration(.0)
    , m_sbeFailureThreshold(.0)
    , m_gflopsTolerancePcnt(0.0)
    , m_precision(DIAG_SINGLE_PRECISION)
    , m_matrixDim(2048)
    , m_matrixSeed(10)
    , m_useTensorAlways(false)
    , m_useMemoryPcnt(DefaultUseMemoryPcnt)
{
    m_infoStruct.testIndex      = DCGM_DIAGNOSTIC_INDEX;
    m_infoStruct.testCategories = "Hardware";
    m_infoStruct.selfParallel   = true; // ?
    m_infoStruct.logFileTag     = DIAGNOSTIC_PLUGIN_NAME;

    // Populate default test parameters
    m_testParameters->AddString(PS_RUN_IF_GOM_ENABLED, "False");
    // 3 minutes should be enough to catch any heat issues on the GPUs.
    m_testParameters->AddDouble(DIAGNOSTIC_STR_TEST_DURATION, 180.0);
    m_testParameters->AddString(DIAGNOSTIC_STR_USE_DOUBLES, "False");
    m_testParameters->AddDouble(DIAGNOSTIC_STR_TEMPERATURE_MAX, DUMMY_TEMPERATURE_VALUE);
    m_testParameters->AddDouble(DIAGNOSTIC_STR_SBE_ERROR_THRESHOLD, DCGM_FP64_BLANK);
    m_testParameters->AddString(DIAGNOSTIC_STR_IS_ALLOWED, "False");
    m_testParameters->AddDouble(DIAGNOSTIC_STR_MATRIX_DIM, 2048.0);
    m_testParameters->AddString(DIAGNOSTIC_STR_MATRIX_SEED, "10");
    m_testParameters->AddDouble(DIAGNOSTIC_STR_GFLOPS_TOLERANCE_PCNT, 0.0);
    m_testParameters->AddString(DIAGNOSTIC_STR_ALWAYS_USE_TENSOR, "False");
    m_testParameters->AddDouble(DIAGNOSTIC_STR_USE_MEMORY_PCNT, DefaultUseMemoryPcnt);
    m_testParameters->AddString(PS_LOGFILE, "stats_diagnostic.json");
    m_testParameters->AddDouble(PS_LOGFILE_TYPE, 0.0);
    m_testParameters->AddString(PS_IGNORE_ERROR_CODES, "");
    m_testParameters->AddString(PS_USE_GENERIC_MODE, "False");

    m_infoStruct.defaultTestParameters = m_testParameters;
}

/*****************************************************************************/
GpuBurnPlugin::~GpuBurnPlugin()
{
    delete m_testParameters;
    Cleanup();
}

/*****************************************************************************/
void GpuBurnPlugin::Cleanup()
{
    for (auto *device : m_device)
    {
        delete device;
    }
    m_device.clear();

    // We don't own testParameters, so we don't delete them
    if (m_dcgmRecorderInitialized)
    {
        m_dcgmRecorder.Shutdown();
    }
    m_dcgmRecorderInitialized = false;
}

void GpuBurnPlugin::UpdateForHGemmSupport(int deviceId)
{
    int major;
    int minor;

    cudaError_t cudaSt = m_cudaOps.cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId);
    if (cudaSt != cudaSuccess)
    {
        DCGM_LOG_ERROR << "Unable to check compute capability for the device. Assuming that cublasHgemm is supported";
        LOG_CUDA_ERROR(m_cudaCommon, GetDiagnosticTestName(), "cudaDeviceGetAttribute", cudaSt, 0, 0, false);
        return;
    }

    cudaSt = m_cudaOps.cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, deviceId);
    if (cudaSt != cudaSuccess)
    {
        DCGM_LOG_ERROR << "Unable to get compute capability for the device. Assuming that cublasHgemm is supported";
        LOG_CUDA_ERROR(m_cudaCommon, GetDiagnosticTestName(), "cudaDeviceGetAttribute", cudaSt, 0, 0, false);
        return;
    }

    // If the compute capability is < 5.3 (Maxwell architecture), then the device doesn't support cublasHgemm
    if (major < 5 || (major == 5 && minor < 3))
    {
        DCGM_LOG_DEBUG << "Pruning away hgemm if present from precisions due to compute capability of " << major << "."
                       << minor;
        m_precision = m_precision & ~DIAG_HALF_PRECISION;
    }
}

void GpuBurnPlugin::UpdateForDGemmSupport(int deviceId)
{
    int perf;

    if (m_explicitTests == true)
    {
        /* using DIAGNOSTIC_STR_PRECISION overrides any automatic setting */
        return;
    }

    cudaError_t cudaSt = m_cudaOps.cudaDeviceGetAttribute(&perf, cudaDevAttrSingleToDoublePrecisionPerfRatio, deviceId);
    if (cudaSt != cudaSuccess)
    {
        DCGM_LOG_ERROR
            << "Unable to check single to double perf ratio for the device. Assuming that cublasDgemm_v2 is not supported";
        LOG_CUDA_ERROR(m_cudaCommon, GetDiagnosticTestName(), "cudaDeviceGetAttribute", cudaSt, 0, 0, false);
        return;
    }

    if (perf <= 4)
    {
        m_precision |= DIAG_DOUBLE_PRECISION;
    }
    else
    {
        m_precision = m_precision & ~DIAG_DOUBLE_PRECISION;
    }
}

/*****************************************************************************/
bool GpuBurnPlugin::Init(dcgmDiagPluginEntityList_v1 const &entityInfo)
{
    cudaError_t cudaSt;

    log_debug("Begin Init");

    // Attach to every eligible device by index and reset it in case a previous plugin
    // didn't clean up after itself.
    for (unsigned int i = 0; i < entityInfo.numEntities; ++i)
    {
        if (entityInfo.entities[i].entity.entityGroupId != DCGM_FE_GPU)
        {
            continue;
        }

        if (entityInfo.entities[i].auxField.gpu.status == DcgmEntityStatusFake
            || entityInfo.entities[i].auxField.gpu.attributes.identifiers.pciDeviceId == 0)
        {
            log_debug("Skipping cuda init for fake gpu {}", entityInfo.entities[i].entity.entityId);
            continue;
        }

        int deviceIdx = 0;

        cudaSt = m_cudaOps.cudaDeviceGetByPCIBusId(&deviceIdx,
                                                   entityInfo.entities[i].auxField.gpu.attributes.identifiers.pciBusId);
        if (cudaSuccess != cudaSt)
        {
            LOG_CUDA_ERROR(m_cudaCommon, GetDiagnosticTestName(), "cudaDeviceGetByPCIBusId", cudaSt, i, 0, false);
            continue;
        }

        if (deviceIdx == 0)
        {
            // There's no reason to call these more than once since the GPUs are identical
            UpdateForHGemmSupport(deviceIdx);
            UpdateForDGemmSupport(deviceIdx);
        }
    }

    for (size_t i = 0; i < entityInfo.numEntities; i++)
    {
        if (entityInfo.entities[i].entity.entityGroupId != DCGM_FE_GPU)
        {
            continue;
        }

        unsigned int gpuId      = entityInfo.entities[i].entity.entityId;
        GpuBurnDevice *gbDevice = NULL;
        try
        {
            gbDevice = new GpuBurnDevice(GetDiagnosticTestName(),
                                         gpuId,
                                         entityInfo.entities[i].auxField.gpu.attributes.identifiers.pciBusId,
                                         this,
                                         m_dcgmOps,
                                         m_handle,
                                         m_cudaOps.AsAnyRef(),
                                         m_cublasOps.AsAnyRef(),
                                         m_cudaCommon.AsAnyRef());
        }
        catch (DcgmError &d)
        {
            AddError(GetDiagnosticTestName(), d);
            if (gbDevice != NULL)
            {
                delete gbDevice;
            }
            else
            {
                log_error(d.GetMessage());
            }
            return false;
        }
        // At this point, we consider this GPU part of our set
        m_device.push_back(gbDevice);
    }

    log_debug("End Init");
    return true;
}

/*****************************************************************************/
int32_t GpuBurnPlugin::SetPrecisionFromString(bool supportsDoubles)
{
    m_precision = 0;

    if (m_testParameters->HasKey(DIAGNOSTIC_STR_PRECISION) == true)
    {
        std::string precision = m_testParameters->GetString(DIAGNOSTIC_STR_PRECISION);

        m_explicitTests = true;

        if (precision.find('h') != std::string::npos || precision.find('H') != std::string::npos)
        {
            m_precision |= DIAG_HALF_PRECISION;
        }

        if (precision.find('s') != std::string::npos || precision.find('S') != std::string::npos)
        {
            m_precision |= DIAG_SINGLE_PRECISION;
        }

        if (precision.find('d') != std::string::npos || precision.find('D') != std::string::npos)
        {
            m_precision |= DIAG_DOUBLE_PRECISION;
        }

        if (m_precision == 0)
        {
            DCGM_LOG_ERROR << "Invalid string specified for diagnostic precision '" << precision
                           << "'. Running the test with the default settings.";
        }
    }

    // Set the default if the string is empty
    if (m_precision == 0)
    {
        // Default to half and single, plus doubles if supported. We will check later if half
        // is supported by the hardware
        m_precision = DIAG_HALF_PRECISION | DIAG_SINGLE_PRECISION;
        if (supportsDoubles)
        {
            m_precision |= DIAG_DOUBLE_PRECISION;
        }
    }

    return m_precision;
}

/*****************************************************************************/
void GpuBurnPlugin::Go(std::string const &testName,
                       dcgmDiagPluginEntityList_v1 const *entityInfo,
                       unsigned int numParameters,
                       dcgmDiagPluginTestParameter_t const *tpStruct)
{
    bool result;

    if (testName != GetDiagnosticTestName())
    {
        log_error("failed to test due to unknown test name [{}].", testName);
        return;
    }

    if (!entityInfo)
    {
        log_error("failed to test due to entityInfo is nullptr.");
        return;
    }
    InitializeForEntityList(testName, *entityInfo);
    m_testParameters->SetFromStruct(numParameters, tpStruct);

    if (UsingFakeGpus(testName))
    {
        DCGM_LOG_WARNING << "Plugin is using fake gpus";
        sleep(1);
        SetResult(testName, NVVS_RESULT_PASS);
        return;
    }

    if (!m_testParameters->GetBoolFromString(DIAGNOSTIC_STR_IS_ALLOWED))
    {
        if (m_testParameters->GetBoolFromString(PS_USE_GENERIC_MODE) == false)
        {
            DcgmError d { DcgmError::GpuIdTag::Unknown };
            DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_TEST_DISABLED, d, DIAGNOSTIC_PLUGIN_NAME);
            AddInfo(testName, d.GetMessage());
            SetResult(testName, NVVS_RESULT_SKIP);
            return;
        }
        else
        {
            log_debug("Proceeding in generic mode.");
            AddInfoVerbose(testName, "Running in generic mode per user request.");
        }
    }

    ParseIgnoreErrorCodesParam(testName, m_testParameters->GetString(PS_IGNORE_ERROR_CODES));
    m_dcgmRecorder.SetIgnoreErrorCodes(GetIgnoreErrorCodes(testName));

    /* Cache test parameters */
    m_testDuration        = m_testParameters->GetDouble(DIAGNOSTIC_STR_TEST_DURATION); /* test length, in seconds */
    m_sbeFailureThreshold = m_testParameters->GetDouble(DIAGNOSTIC_STR_SBE_ERROR_THRESHOLD);
    m_matrixDim           = static_cast<unsigned int>(m_testParameters->GetDouble(DIAGNOSTIC_STR_MATRIX_DIM));
    m_gflopsTolerancePcnt = m_testParameters->GetDouble(DIAGNOSTIC_STR_GFLOPS_TOLERANCE_PCNT);
    m_useTensorAlways     = m_testParameters->GetBoolFromString(DIAGNOSTIC_STR_ALWAYS_USE_TENSOR);
    m_useMemoryPcnt       = m_testParameters->GetDouble(DIAGNOSTIC_STR_USE_MEMORY_PCNT);

    std::string const matrixSeedParameter = m_testParameters->GetString(DIAGNOSTIC_STR_MATRIX_SEED);
    m_matrixSeed                          = 10;
    auto const [matrixSeedEnd, error]     = std::from_chars(
        matrixSeedParameter.data(), matrixSeedParameter.data() + matrixSeedParameter.size(), m_matrixSeed);
    if (error != std::errc {} || matrixSeedEnd != matrixSeedParameter.data() + matrixSeedParameter.size())
    {
        m_matrixSeed = 10;
        log_warning("Ignoring invalid {} value '{}' and using seed {}.",
                    DIAGNOSTIC_STR_MATRIX_SEED,
                    matrixSeedParameter,
                    m_matrixSeed);
    }
    log_info("Using matrix seed {} for the diagnostic test.", m_matrixSeed);
    AddInfoVerbose(testName, fmt::format("Using matrix seed {}.", m_matrixSeed));

    if (m_testDuration < 1.0)
    {
        log_debug("A test duration of 0 seconds was requested; overriding to 1.0 seconds.");
        m_testDuration = 1.0;
    }

    // Allow 1-99% of free memory: 0% cannot hold the working set, 100% leaves no headroom
    if (!(0.01 <= m_useMemoryPcnt && m_useMemoryPcnt <= 0.99))
    {
        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_BAD_PARAMETER, d, DIAGNOSTIC_STR_USE_MEMORY_PCNT);
        d.SetNextSteps("Set a valid use_memory_pcnt in [0.01, 0.99].");
        AddError(testName, d);
        SetResult(testName, NVVS_RESULT_FAIL);
        return;
    }

    std::string useDoubles = m_testParameters->GetString(DIAGNOSTIC_STR_USE_DOUBLES);
    bool supportsDoubles   = false;
    if (useDoubles.size() > 0)
    {
        if (useDoubles[0] == 't' || useDoubles[0] == 'T')
        {
            supportsDoubles = true;
        }
    }

    SetPrecisionFromString(supportsDoubles);

    result = RunTest(entityInfo);

    if (main_should_stop)
    {
        log_debug("Go::RunTest: result={}, should_stop=true", result);
        SetResultForStop(testName);
    }
    else if (!result)
    {
        log_debug("Go::RunTest: result=false, should_stop=false");
        // There was an error running the test - set result for all gpus to failed
        SetResult(testName, NVVS_RESULT_FAIL);
    }
    else
    {
        log_debug("Go::RunTest: result=true, should_stop=false");
    }
}

/*************************************************************************/
bool GpuBurnPlugin::CheckPassFail(const std::vector<long long> &errorCount, const std::vector<long long> &nanCount)
{
    bool allPassed = true;
    for (size_t i = 0; i < m_device.size(); i++)
    {
        if (errorCount[i] || nanCount[i])
        {
            if (errorCount[i])
            {
                DcgmError d { m_device[i]->gpuId };
                DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_FAULTY_MEMORY, d, errorCount[i], m_device[i]->gpuId);
                AddError(GetDiagnosticTestName(), d);
            }

            if (nanCount[i])
            {
                DcgmError d { m_device[i]->gpuId };
                DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_NAN_VALUE, d, nanCount[i], m_device[i]->gpuId);
                AddError(GetDiagnosticTestName(), d);
            }

            SetResultForGpu(GetDiagnosticTestName(), m_device[i]->gpuId, NVVS_RESULT_FAIL);
            allPassed = false;
        }
        else
        {
            SetResultForGpu(GetDiagnosticTestName(), m_device[i]->gpuId, NVVS_RESULT_PASS);
        }
    }

    return allPassed;
}

/****************************************************************************/
/*
 * GpuBurnPlugin::RunTest implementation.
 */
/****************************************************************************/
bool GpuBurnPlugin::RunTest(dcgmDiagPluginEntityList_v1 const *entityInfo)
{
    std::vector<long long> errorCount;
    std::vector<long long> nanCount;
    std::vector<long long> operationsPerformed;
    GpuBurnWorker *workerThreads[DCGM_MAX_NUM_DEVICES] = { 0 };
    int st;
    int activeThreadCount = 0;

    unsigned long startTime     = timelib_usecSince1970();
    bool failEarly              = m_testParameters->GetBoolFromString(FAIL_EARLY);
    unsigned long checkInterval = static_cast<int>(m_testParameters->GetDouble(FAIL_CHECK_INTERVAL));
    bool failedEarly            = false;
    std::string dcgmError;

    if (Init(*entityInfo) == false)
    {
        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, "Failed to initialize the plugin.");
        AddError(GetDiagnosticTestName(), d);
        return false;
    }

    EarlyFailChecker efc(m_testParameters, failEarly, checkInterval, *entityInfo);

    /* Catch any runtime errors */
    try
    {
        /* Create and initialize worker threads */
        for (size_t i = 0; i < m_device.size(); i++)
        {
            unsigned int gpuId = m_device[i]->gpuId; /* Cache for logging as the device may get freed */
            DCGM_LOG_DEBUG << "Creating worker thread for GPU " << gpuId;
            workerThreads[i] = new GpuBurnWorker(m_device[i],
                                                 *this,
                                                 m_precision,
                                                 m_testDuration,
                                                 m_matrixDim,
                                                 m_dcgmRecorder,
                                                 m_cudaCommon.AsAnyRef(),
                                                 failEarly,
                                                 checkInterval,
                                                 m_useMemoryPcnt,
                                                 m_matrixSeed);
            // initialize the worker
            log_debug("Begin workerThreads[{}]->InitBuffers()", i);
            st = workerThreads[i]->InitBuffers();
            log_debug("End workerThreads[{}]->InitBuffers()", i);
            if (st)
            {
                log_debug("workerThreads[{}]->InitBuffers() st={}, stopping workers", i, st);
                // Couldn't initialize the worker - stop all launched workers and exit
                for (size_t j = 0; j <= i; j++)
                {
                    if (workerThreads[j] == nullptr)
                    {
                        log_error("Unexpected nullptr workerThreads[{}]. i={}", j, i);
                        continue;
                    }

                    // Ask each worker to stop and wait up to 3 seconds for the thread to stop
                    try
                    {
                        st = workerThreads[j]->StopAndWait(3000);
                        if (st)
                        {
                            log_debug("Thread {} did not stop, sending kill", j);
                            // Thread did not stop
                            workerThreads[j]->Kill();
                        }
                    }
                    catch (std::exception const &ex)
                    {
                        // Thread did not stop
                        workerThreads[j]->Kill();
                        DcgmError d { m_device[j]->gpuId };
                        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, ex.what());
                        AddError(GetDiagnosticTestName(), d);
                    }
                    delete (workerThreads[j]);
                    workerThreads[j] = nullptr;
                }
                Cleanup();
                std::stringstream ss;
                ss << "Unable to initialize test for GPU " << gpuId << ". Aborting.";
                log_error(ss.str());
                return false;
            }
            // Start the worker thread
            workerThreads[i]->Start();
            activeThreadCount++;

            auto const tid = workerThreads[i]->GetCachedTid();
            if (tid == 0)
            {
                log_error("Failed to get thread id for worker thread {}", i);
                continue;
            }

            auto const ret = HangDetectRegisterTask(getpid(), tid);
            if (ret != DCGM_ST_OK)
            {
                log_error("Failed to register worker thread {} for hang detection: {}", tid, ret);
            }
        }

        log_debug("{} worker threads started, waiting until complete.", activeThreadCount);
        /* Wait for all workers to finish */
        while (activeThreadCount > 0)
        {
            activeThreadCount = 0;

            for (size_t i = 0; i < m_device.size(); i++)
            {
                /* If nvvs requested we stop or we failed early, ping each worker to stop */
                if (main_should_stop || failedEarly)
                {
                    workerThreads[i]->Stop();
                }

                try
                {
                    st = workerThreads[i]->Wait(1000);
                }
                catch (std::exception const &ex)
                {
                    DcgmError d { m_device[i]->gpuId };
                    DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, ex.what());
                    AddError(GetDiagnosticTestName(), d);
                }
                if (st)
                {
                    activeThreadCount++;

                    if (efc.CheckCommonErrors(timelib_usecSince1970(), startTime, m_dcgmRecorder) == NVVS_RESULT_FAIL)
                    {
                        DCGM_LOG_ERROR << "Stopping execution early due to error(s) detected.";
                        failedEarly = true;
                    }
                }
            }
        }
    }
    catch (const std::exception &e)
    {
        log_error("Caught exception {}", e.what());
        DcgmError d { DcgmError::GpuIdTag::Unknown };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, d, e.what());
        AddError(GetDiagnosticTestName(), d);
        SetResult(GetDiagnosticTestName(), NVVS_RESULT_FAIL);
        for (size_t i = 0; i < m_device.size(); i++)
        {
            // If a worker was not initialized, we skip over it (e.g. we caught a bad_alloc exception)
            if (workerThreads[i] == NULL)
            {
                continue;
            }

            // Unregister the thread from hang detection
            if (auto const tid = workerThreads[i]->GetCachedTid(); tid != 0)
            {
                if (auto const ret = HangDetectUnregisterTask(getpid(), tid); ret != DCGM_ST_OK)
                {
                    log_warning("Failed to unregister worker thread {} for hang detection: {}", tid, ret);
                }
            }

            // Ask each worker to stop and wait up to 3 seconds for the thread to stop
            try
            {
                st = workerThreads[i]->StopAndWait(3000);
                if (st)
                {
                    // Thread did not stop
                    workerThreads[i]->Kill();
                }
            }
            catch (std::exception const &ex)
            {
                workerThreads[i]->Kill();
                DcgmError err { m_device[i]->gpuId };
                DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_INTERNAL, err, ex.what());
                AddError(GetDiagnosticTestName(), err);
            }
            delete (workerThreads[i]);
            workerThreads[i] = NULL;
        }
        Cleanup();
        // Let the TestFramework report the exception information.
        throw;
    }

    log_debug("Done waiting for threads. should_stop={}, failedEarly={}",
              main_should_stop.load(std::memory_order_relaxed),
              failedEarly);

    // Get the earliest stop time, read information from each thread, and then delete the threads
    for (size_t i = 0; i < m_device.size(); i++)
    {
        errorCount.push_back(workerThreads[i]->GetTotalErrors());
        nanCount.push_back(workerThreads[i]->GetTotalNaNs());
        operationsPerformed.push_back(workerThreads[i]->GetTotalOperations());

        delete (workerThreads[i]);
        workerThreads[i] = NULL;
    }

    // Don't check pass / fail if early stop was requested
    if (main_should_stop)
    {
        log_debug("RunTest(): early stop requested: should_stop=true, failedEarly={}", failedEarly);
        Cleanup();
        return false; // Caller will check for main_should_stop and set the test skipped
    }
    std::vector<double> gflops(operationsPerformed.size());
    double gflopsMultiplier = CalculateGFlopsMultiplier(m_matrixDim);
    for (size_t i = 0; i < operationsPerformed.size(); i++)
    {
        // Calculate the approximate gigaflops and record it as info for this test
        gflops[i] = operationsPerformed[i] * gflopsMultiplier / m_testDuration;
        char buf[1024];
        snprintf(buf,
                 sizeof(buf),
                 "GPU %u calculated at approximately %.2f gigaflops during this test",
                 m_device[i]->gpuId,
                 gflops[i]);
        AddInfoVerboseForGpu(GetDiagnosticTestName(), m_device[i]->gpuId, buf);
    }

    if (CheckVariationFailures(startTime, gflops))
    {
        log_error("At least one GPU has an issue keeping up with the others on this system, per user settings.");
    }

    /* Set pass/failed status.
     * Do NOT return false after this point as the test has run without issues. (Test failures do not count as issues).
     */
    CheckPassFail(errorCount, nanCount);

    Cleanup();
    return true;
}

void GpuBurnPlugin::SetToleranceIfUnset(std::string_view const &name, double &param, double tolerancePcnt)
{
    if (param <= 0.0 && tolerancePcnt > 0.0)
    {
        log_debug("{} has been set to {} from {}", name, tolerancePcnt, DIAGNOSTIC_STR_TOLERANCE_PCNT);
        param = tolerancePcnt;
    }
}

static char GetDcgmFieldType(unsigned short fieldId)
{
    dcgm_field_meta_p fieldInfo = DcgmFieldGetById(fieldId);

    if (fieldInfo != nullptr)
    {
        return fieldInfo->fieldType;
    }

    return ' ';
}

bool GpuBurnPlugin::CheckToleranceForField(unsigned short fieldId,
                                           double tolerancePcnt,
                                           unsigned long startTime,
                                           unsigned long endTime)
{
    if (tolerancePcnt <= 0.0)
    {
        return false;
    }

    bool errorDetected = false;

    char fieldType = GetDcgmFieldType(fieldId);
    switch (fieldType)
    {
        case DCGM_FT_INT64:
        {
            std::vector<unsigned long> iAvgs;
            dcgmReturn_t ret = GetAverages(fieldId, iAvgs, startTime, endTime);

            if (ret != DCGM_ST_OK)
            {
                log_error("Cannot check variation failures for clock speeds: {}", errorString(ret));
            }
            else if (CheckAveragesForExcessiveVariation(iAvgs, tolerancePcnt, "Clock Speed"))
            {
                errorDetected = true;
            }
            break;
        }

        case DCGM_FT_DOUBLE:
        {
            std::vector<double> dblAvgs;
            dcgmReturn_t ret = GetAverages(fieldId, dblAvgs, startTime, endTime);

            if (ret != DCGM_ST_OK)
            {
                log_error("Cannot check variation failures for power usage: {}", errorString(ret));
            }
            else if (CheckAveragesForExcessiveVariation(dblAvgs, tolerancePcnt, "Power Usage"))
            {
                errorDetected = true;
            }
            break;
        }

        default:
            log_error("Unsupported field ID {}", fieldId);
            break;
    }

    return errorDetected;
}

void GpuBurnPlugin::CorrectTolerancePercentageIfWrong(double &pcnt, std::string_view const &name) const
{
    if (pcnt >= 1.0 || pcnt < 0.0)
    {
        log_error(
            "Ignoring user-specified tolerance percentage {} for {}: the percentage must be a value between 0.0 and 1.0",
            pcnt,
            name);
        pcnt = 0.0;
    }
}

bool GpuBurnPlugin::CheckVariationFailures(unsigned long startTime, std::vector<double> &gflops)
{
    bool errorDetected   = false;
    double tolerancePcnt = m_testParameters->GetDouble(DIAGNOSTIC_STR_TOLERANCE_PCNT);
    errorDetected        = CheckAveragesForExcessiveVariation(gflops, m_gflopsTolerancePcnt, "GFLOPs");

    CorrectTolerancePercentageIfWrong(tolerancePcnt, "Global Tolerance");

    unsigned long endTime     = timelib_usecSince1970();
    double clockTolerancePcnt = m_testParameters->GetDouble(DIAGNOSTIC_STR_CLOCKS_TOLERANCE_PCNT);
    double powerTolerancePcnt = m_testParameters->GetDouble(DIAGNOSTIC_STR_POWER_TOLERANCE_PCNT);

    CorrectTolerancePercentageIfWrong(clockTolerancePcnt, DIAGNOSTIC_STR_CLOCKS_TOLERANCE_PCNT);
    CorrectTolerancePercentageIfWrong(powerTolerancePcnt, DIAGNOSTIC_STR_POWER_TOLERANCE_PCNT);

    SetToleranceIfUnset(DIAGNOSTIC_STR_CLOCKS_TOLERANCE_PCNT, clockTolerancePcnt, tolerancePcnt);
    SetToleranceIfUnset(DIAGNOSTIC_STR_POWER_TOLERANCE_PCNT, powerTolerancePcnt, tolerancePcnt);

    if (clockTolerancePcnt > 0.0)
    {
        errorDetected |= CheckToleranceForField(DCGM_FI_DEV_SM_CLOCK, clockTolerancePcnt, startTime, endTime);
    }

    if (powerTolerancePcnt > 0.0)
    {
        errorDetected |= CheckToleranceForField(DCGM_FI_DEV_BOARD_POWER_WATTS, powerTolerancePcnt, startTime, endTime);
    }

    return errorDetected;
}

std::string GpuBurnPlugin::GetDiagnosticTestName() const
{
    return DIAGNOSTIC_PLUGIN_NAME;
}

/****************************************************************************/
/*
 * GpuBurnWorker implementation.
 */
/****************************************************************************/
GpuBurnWorker::GpuBurnWorker(GpuBurnDevice *device,
                             GpuBurnPlugin &plugin,
                             int32_t precision,
                             double testDuration,
                             unsigned int matrixDim,
                             DcgmRecorder &dr,
                             CudaCommonAnyRef cudaCommon,
                             bool failEarly,
                             unsigned long /* failCheckInterval */,
                             double useMemoryPcnt,
                             unsigned int matrixSeed)
    : m_device(device)
    , m_plugin(plugin)
    , m_cudaOps(device->cudaOps)
    , m_cublasOps(device->cublasOps)
    , m_cudaCommon(cudaCommon)
    , m_precision(precision)
    , m_precisions()
    , m_testDuration(testDuration)
    , m_cublas(0)
    , m_error(0)
    , m_nan(0)
    , m_iters(0)
    , m_resultSize(0)
    , m_matrixDim(matrixDim)
    , m_matrixSeed(matrixSeed)
    , m_nElemsPerIter(m_matrixDim * m_matrixDim)
    , m_useMemoryPcnt(useMemoryPcnt)
    , m_module()
    , m_f16CompareFunc()
    , m_f32CompareFunc()
    , m_f64CompareFunc()
    , m_devicePtrArrayDouble(nullptr, CUdeviceptrDeleter { m_cudaOps })
    , m_devicePtrArraySingle(nullptr, CUdeviceptrDeleter { m_cudaOps })
    , m_devicePtrArrayHalf(nullptr, CUdeviceptrDeleter { m_cudaOps })
    , m_AdataFP64(0)
    , m_BdataFP64(0)
    , m_AdataFP32(0)
    , m_BdataFP32(0)
    , m_AdataFP16(0)
    , m_BdataFP16(0)
    , m_faultyElemData(0)
    , m_nanElemData(0)
    , m_A_FP64(nullptr)
    , m_B_FP64(nullptr)
    , m_A_FP32(nullptr)
    , m_B_FP32(nullptr)
    , m_A_FP16(nullptr)
    , m_B_FP16(nullptr)
    , m_stopTime(0)
    , m_totalOperations(0)
    , m_totalErrors(0)
    , m_totalNaNs(0)
    , m_dcgmRecorder(dr)
    , m_failEarly(failEarly)
{
    memset(m_params, 0, sizeof(m_params));
    if (m_precision & DIAG_HALF_PRECISION)
    {
        m_precisions.push_back(DIAG_HALF_PRECISION);
    }
    if (m_precision & DIAG_SINGLE_PRECISION)
    {
        m_precisions.push_back(DIAG_SINGLE_PRECISION);
    }
    if (m_precision & DIAG_DOUBLE_PRECISION)
    {
        m_precisions.push_back(DIAG_DOUBLE_PRECISION);
    }
}

/****************************************************************************/
/*
 * Macro for checking CUDA/CUBLAS errors and returning -1 in case of errors.
 * For use by GpuBurnWorker only.
 */
/****************************************************************************/
#define CHECK_CUDA_ERROR(callName, cuSt)                                                                 \
    if (cuSt != CUDA_SUCCESS)                                                                            \
    {                                                                                                    \
        LOG_CUDA_ERROR_FOR_PLUGIN(                                                                       \
            m_cudaCommon, &m_plugin, m_plugin.GetDiagnosticTestName(), callName, cuSt, m_device->gpuId); \
        return -1;                                                                                       \
    }                                                                                                    \
    else                                                                                                 \
        (void)0

#define CHECK_CUBLAS_ERROR_AND_RETURN(callName, cubSt)                                                    \
    if (cubSt != CUBLAS_STATUS_SUCCESS)                                                                   \
    {                                                                                                     \
        LOG_CUBLAS_ERROR_FOR_PLUGIN(                                                                      \
            m_cudaCommon, &m_plugin, m_plugin.GetDiagnosticTestName(), callName, cubSt, m_device->gpuId); \
        return -1;                                                                                        \
    }                                                                                                     \
    else                                                                                                  \
        (void)0

#define CHECK_CUBLAS_ERROR(callName, cubSt)                                                               \
    if (cubSt != CUBLAS_STATUS_SUCCESS)                                                                   \
    {                                                                                                     \
        LOG_CUBLAS_ERROR_FOR_PLUGIN(                                                                      \
            m_cudaCommon, &m_plugin, m_plugin.GetDiagnosticTestName(), callName, cubSt, m_device->gpuId); \
    }                                                                                                     \
    else                                                                                                  \
        (void)0

/****************************************************************************/
GpuBurnWorker::~GpuBurnWorker()
{
    try
    {
        int st = StopAndWait(60000);
        if (st)
        {
            DCGM_LOG_ERROR << "Killing GpuBurnWorker thread that is still running.";
            Kill();
        }
    }
    catch (std::exception const &ex)
    {
        DCGM_LOG_ERROR << "StopAndWait() threw " << ex.what();
    }
    catch (...)
    {
        DCGM_LOG_ERROR << "StopAndWait() threw unknown exception";
    }


    int st = Bind();
    if (st != 0)
    {
        DCGM_LOG_ERROR << "bind returned " << st;
    }

#define LOCAL_FREE_DEVICE_PTR(devicePtr)                                                                               \
    {                                                                                                                  \
        CUresult cuSt;                                                                                                 \
        if (devicePtr)                                                                                                 \
        {                                                                                                              \
            cuSt = m_cudaOps.cuMemFree_v2(devicePtr);                                                                  \
            if (cuSt != CUDA_SUCCESS)                                                                                  \
            {                                                                                                          \
                LOG_CUDA_ERROR_FOR_PLUGIN(                                                                             \
                    m_cudaCommon, &m_plugin, m_plugin.GetDiagnosticTestName(), "cuMemFree_v2", cuSt, m_device->gpuId); \
            }                                                                                                          \
            devicePtr = 0;                                                                                             \
        }                                                                                                              \
    }

    LOCAL_FREE_DEVICE_PTR(m_AdataFP64);
    LOCAL_FREE_DEVICE_PTR(m_AdataFP32);
    LOCAL_FREE_DEVICE_PTR(m_AdataFP16);
    LOCAL_FREE_DEVICE_PTR(m_BdataFP64);
    LOCAL_FREE_DEVICE_PTR(m_BdataFP32);
    LOCAL_FREE_DEVICE_PTR(m_BdataFP16);
    LOCAL_FREE_DEVICE_PTR(m_faultyElemData);
    LOCAL_FREE_DEVICE_PTR(m_nanElemData);

    if (m_cublas)
    {
        m_cublasOps.cublasDestroy_v2(m_cublas);
    }
}

/****************************************************************************/
int GpuBurnWorker::Bind()
{
    /* Make sure we are pointing at the right device */
    m_cudaOps.cudaSetDevice(m_device->cudaDeviceIdx);

    /* Grab the context from the runtime */
    CHECK_CUDA_ERROR("cuCtxGetCurrent", m_cudaOps.cuCtxGetCurrent(&m_device->cuContext));

    if (!m_device->cuContext)
    {
        DcgmError d { m_device->gpuId };
        DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_CUDA_UNBOUND, d, m_device->cudaDeviceIdx);
        log_error(d.GetMessage());
        m_plugin.AddError(m_plugin.GetDiagnosticTestName(), d);
        return -1;
    }
    else
    {
        CHECK_CUDA_ERROR("cuCtxSetCurrent", m_cudaOps.cuCtxSetCurrent(m_device->cuContext));
    }
    return 0;
}

/****************************************************************************/
size_t GpuBurnWorker::AvailMemory(int &st)
{
    int ret;
    ret = Bind();
    if (ret)
    {
        st = -1;
        return 0;
    }
    size_t freeMem  = 0;
    size_t totalMem = 0;
    CUresult cuSt   = m_cudaOps.cuMemGetInfo_v2(&freeMem, &totalMem);
    if (cuSt != CUDA_SUCCESS)
    {
        LOG_CUDA_ERROR_FOR_PLUGIN(
            m_cudaCommon, &m_plugin, m_plugin.GetDiagnosticTestName(), "cuMemGetInfo_v2", cuSt, m_device->gpuId);
        st = -1;
        return 0;
    }
    return freeMem;
}

/****************************************************************************/
int GpuBurnWorker::InitBuffers()
{
    AllocBuffers();

    int st = Bind();
    if (st)
    {
        return st;
    }

    size_t const freeBytes = AvailMemory(st);
    if (st)
    {
        return st;
    }

    size_t resultSizeFP64 = sizeof(double) * m_matrixDim * m_matrixDim;
    size_t resultSizeFP32 = resultSizeFP64 / 2;
    size_t resultSizeFP16 = resultSizeFP64 / 4;
    size_t useBytes       = static_cast<size_t>(freeBytes * m_useMemoryPcnt);
    size_t baseIterations = 0;

    constexpr size_t doublePointersPerIteration = 1;
    constexpr size_t singlePointersPerIteration = 2;
    constexpr size_t halfPointersPerIteration   = 4;
    constexpr size_t metadataBytes              = sizeof(int);

    if (IsSmallFrameBufferModeSet())
    {
        /* The minimum size is 1 output matrix */
        baseIterations = 1;
        DCGM_LOG_DEBUG << "Setting small FB mode baseIterations " << baseIterations;
    }
    else
    {
        // Must fit A/B (all precisions) and three FP64 C matrices (two to compare, one slack)
        size_t const inputBytes = (2 * resultSizeFP64) + (2 * resultSizeFP32) + (2 * resultSizeFP16);
        size_t const allocationBytesPerIteration
            = resultSizeFP64
              + (doublePointersPerIteration + singlePointersPerIteration + halfPointersPerIteration)
                    * sizeof(CUdeviceptr_v2);
        size_t const minBytes = inputBytes + (2 * metadataBytes) + (3 * allocationBytesPerIteration);
        if (useBytes < minBytes)
        {
            DcgmError d { m_device->gpuId };
            DCGM_ERROR_FORMAT_MESSAGE(DCGM_FR_BAD_PARAMETER, d, DIAGNOSTIC_STR_USE_MEMORY_PCNT);
            d.SetNextSteps(
                fmt::format("Increase use_memory_pcnt: {} bytes requested, {} bytes required.", useBytes, minBytes));
            m_plugin.AddError(m_plugin.GetDiagnosticTestName(), d);
            return -1;
        }

        baseIterations = (useBytes - inputBytes - (2 * metadataBytes)) / allocationBytesPerIteration;
    }

    // Store the base iterations for later use in run()
    m_iters = baseIterations;

    // Allocate input matrices A and B for all precisions
    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_AdataFP64, resultSizeFP64));
    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_BdataFP64, resultSizeFP64));

    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_AdataFP32, resultSizeFP32));
    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_BdataFP32, resultSizeFP32));

    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_AdataFP16, resultSizeFP16));
    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_BdataFP16, resultSizeFP16));

    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_faultyElemData, metadataBytes));
    CHECK_CUDA_ERROR("cuMemAlloc", m_cudaOps.cuMemAlloc_v2(&m_nanElemData, metadataBytes));

    // Allocate output matrices - base vector owns all the actual device memory
    m_CdataVecBase.reserve(baseIterations);
    for (size_t i = 0; i < baseIterations; i++)
    {
        m_CdataVecBase.emplace_back(new CUdeviceptr_v2(0), CUdeviceptrDeleter { m_cudaOps });
        CHECK_CUDA_ERROR("cuMemAlloc_v2", m_cudaOps.cuMemAlloc_v2(m_CdataVecBase[i].get(), resultSizeFP64));
    }

    // Create views into the base memory for different precisions
    // Double precision: 1:1 mapping to base matrices
    m_CdataVecDouble.reserve(baseIterations);
    for (size_t i = 0; i < baseIterations; i++)
    {
        m_CdataVecDouble.push_back(*m_CdataVecBase[i]);
    }

    // Single precision: 2 matrices per base matrix (each base matrix = 2 single precision matrices)
    m_CdataVecSingle.reserve(baseIterations * 2);
    for (size_t i = 0; i < baseIterations; i++)
    {
        // First half of the double precision matrix
        m_CdataVecSingle.push_back(*m_CdataVecBase[i]);
        // Second half of the double precision matrix
        m_CdataVecSingle.push_back(*m_CdataVecBase[i] + resultSizeFP32);
    }

    // Half precision: 4 matrices per base matrix (each base matrix = 4 half precision matrices)
    m_CdataVecHalf.reserve(baseIterations * 4);
    for (size_t i = 0; i < baseIterations; i++)
    {
        for (int j = 0; j < 4; j++)
        {
            m_CdataVecHalf.push_back(*m_CdataVecBase[i] + j * resultSizeFP16);
        }
    }

    // Allocate device pointer arrays for all precisions
    m_devicePtrArrayDouble = CUdeviceptrWrapper(new CUdeviceptr_v2(0), CUdeviceptrDeleter { m_cudaOps });
    CHECK_CUDA_ERROR("cuMemAlloc_v2",
                     m_cudaOps.cuMemAlloc_v2(m_devicePtrArrayDouble.get(),
                                             baseIterations * doublePointersPerIteration * sizeof(CUdeviceptr_v2)));

    m_devicePtrArraySingle = CUdeviceptrWrapper(new CUdeviceptr_v2(0), CUdeviceptrDeleter { m_cudaOps });
    CHECK_CUDA_ERROR("cuMemAlloc_v2",
                     m_cudaOps.cuMemAlloc_v2(m_devicePtrArraySingle.get(),
                                             baseIterations * singlePointersPerIteration * sizeof(CUdeviceptr_v2)));

    m_devicePtrArrayHalf = CUdeviceptrWrapper(new CUdeviceptr_v2(0), CUdeviceptrDeleter { m_cudaOps });
    CHECK_CUDA_ERROR("cuMemAlloc_v2",
                     m_cudaOps.cuMemAlloc_v2(m_devicePtrArrayHalf.get(),
                                             baseIterations * halfPointersPerIteration * sizeof(CUdeviceptr_v2)));

    // Populate all device pointer arrays upfront to eliminate host-to-device copies during precision switching

    // Double precision device pointer array - direct copy since they already contain raw CUdeviceptr_v2
    CHECK_CUDA_ERROR("cuMemcpyHtoD_v2",
                     m_cudaOps.cuMemcpyHtoD_v2(
                         *m_devicePtrArrayDouble, m_CdataVecDouble.data(), baseIterations * sizeof(CUdeviceptr_v2)));

    // Single precision device pointer array - direct copy since they already contain raw CUdeviceptr_v2
    CHECK_CUDA_ERROR("cuMemcpyHtoD_v2",
                     m_cudaOps.cuMemcpyHtoD_v2(*m_devicePtrArraySingle,
                                               m_CdataVecSingle.data(),
                                               baseIterations * 2 * sizeof(CUdeviceptr_v2)));

    // Half precision device pointer array - direct copy since they already contain raw CUdeviceptr_v2
    CHECK_CUDA_ERROR("cuMemcpyHtoD_v2",
                     m_cudaOps.cuMemcpyHtoD_v2(
                         *m_devicePtrArrayHalf, m_CdataVecHalf.data(), baseIterations * 4 * sizeof(CUdeviceptr_v2)));

    std::stringstream ss;
    ss << "Allocated space for " << baseIterations << " double precision output matrices from " << useBytes
       << " bytes available.";
    m_plugin.AddInfoVerboseForGpu(m_plugin.GetDiagnosticTestName(), m_device->gpuId, ss.str());

    // Populating matrices A and B
    CHECK_CUDA_ERROR("cuMemcpyHtoD", m_cudaOps.cuMemcpyHtoD_v2(m_AdataFP64, m_A_FP64.get(), resultSizeFP64));
    CHECK_CUDA_ERROR("cuMemcpyHtoD", m_cudaOps.cuMemcpyHtoD_v2(m_BdataFP64, m_B_FP64.get(), resultSizeFP64));

    CHECK_CUDA_ERROR("cuMemcpyHtoD", m_cudaOps.cuMemcpyHtoD_v2(m_AdataFP32, m_A_FP32.get(), resultSizeFP32));
    CHECK_CUDA_ERROR("cuMemcpyHtoD", m_cudaOps.cuMemcpyHtoD_v2(m_BdataFP32, m_B_FP32.get(), resultSizeFP32));

    CHECK_CUDA_ERROR("cuMemcpyHtoD", m_cudaOps.cuMemcpyHtoD_v2(m_AdataFP16, m_A_FP16.get(), resultSizeFP16));
    CHECK_CUDA_ERROR("cuMemcpyHtoD", m_cudaOps.cuMemcpyHtoD_v2(m_BdataFP16, m_B_FP16.get(), resultSizeFP16));

    return InitCompareKernel();
}

/****************************************************************************/
int GpuBurnWorker::InitCompareKernel()
{
    CHECK_CUDA_ERROR("cuModuleLoadData", m_cudaOps.cuModuleLoadData(&m_module, (const char *)gpuburn_ptx_string));

    CHECK_CUDA_ERROR("cuModuleGetFunction", m_cudaOps.cuModuleGetFunction(&m_f16CompareFunc, m_module, "compareFP16"));
    CHECK_CUDA_ERROR("cuFuncSetCacheConfig", m_cudaOps.cuFuncSetCacheConfig(m_f16CompareFunc, CU_FUNC_CACHE_PREFER_L1));

    CHECK_CUDA_ERROR("cuModuleGetFunction", m_cudaOps.cuModuleGetFunction(&m_f32CompareFunc, m_module, "compareFP32"));
    CHECK_CUDA_ERROR("cuFuncSetCacheConfig", m_cudaOps.cuFuncSetCacheConfig(m_f32CompareFunc, CU_FUNC_CACHE_PREFER_L1));

    CHECK_CUDA_ERROR("cuModuleGetFunction", m_cudaOps.cuModuleGetFunction(&m_f64CompareFunc, m_module, "compareFP64"));
    CHECK_CUDA_ERROR("cuFuncSetCacheConfig", m_cudaOps.cuFuncSetCacheConfig(m_f64CompareFunc, CU_FUNC_CACHE_PREFER_L1));

    m_params[1] = &m_faultyElemData;
    m_params[2] = &m_nanElemData;
    m_params[3] = &m_iters;
    m_params[4] = &m_nElemsPerIter;

    // Since we are using grid-stride loops, the grid size doesn't have to depend on data size
    // We make sure two things:
    // - Enough blocks to ensure GPU occupancy
    // - # of total threads less than data size, so that each thread works on multiple data elements
    m_gridDim.x = 64;
    m_gridDim.y = 64;
    m_gridDim.z = 1;

    // First dimension as multiples of 32 to align with warp size (=32)
    m_blockDim.x = 32;
    m_blockDim.y = 8;
    m_blockDim.z = 1;
    return 0;
}

/****************************************************************************/
int GpuBurnWorker::Compare(int precisionIndex)
{
    int faultyElems = 0;
    int nanElems    = 0;
    CUfunction compare;
    CHECK_CUDA_ERROR("cuMemsetD32_v2", m_cudaOps.cuMemsetD32_v2(m_faultyElemData, 0, 1));
    CHECK_CUDA_ERROR("cuMemsetD32_v2", m_cudaOps.cuMemsetD32_v2(m_nanElemData, 0, 1));
    if (precisionIndex == DIAG_HALF_PRECISION)
    {
        compare = m_f16CompareFunc;
    }
    else if (precisionIndex == DIAG_SINGLE_PRECISION)
    {
        compare = m_f32CompareFunc;
    }
    else
    {
        compare = m_f64CompareFunc;
    }

    CHECK_CUDA_ERROR("cuLaunchKernel",
                     m_cudaOps.cuLaunchKernel(compare,
                                              m_gridDim.x,
                                              m_gridDim.y,
                                              m_gridDim.z,
                                              m_blockDim.x,
                                              m_blockDim.y,
                                              m_blockDim.z,
                                              0,
                                              0,
                                              m_params,
                                              0));
    CHECK_CUDA_ERROR("cuMemcpyDtoH_v2", m_cudaOps.cuMemcpyDtoH_v2(&faultyElems, m_faultyElemData, sizeof(int)));
    CHECK_CUDA_ERROR("cuMemcpyDtoH_v2", m_cudaOps.cuMemcpyDtoH_v2(&nanElems, m_nanElemData, sizeof(int)));
    if (faultyElems)
    {
        m_error += (long long int)faultyElems;
    }
    if (nanElems)
    {
        m_nan += (long long int)nanElems;
    }

    if (m_failEarly)
    {
        if (m_error > 0 || m_nan > 0)
        {
            return 1;
        }
    }

#if 0 /* DON'T CHECK IN ENABLED. Generate an API error */
    checkError(CUDA_ERROR_LAUNCH_TIMEOUT, "Injected error.");
#endif
    return 0;
}

/****************************************************************************/
int GpuBurnWorker::Compute(int precisionIndex)
{
    int st = Bind();
    if (st)
    {
        return -1;
    }
    static const float alpha   = 1.0f;
    static const float beta    = 0.0f;
    static const double alphaD = 1.0;
    static const double betaD  = 0.0;
    static const __half alphaH = __float2half(1.0f);
    static const __half betaH  = __float2half(0.0f);

    for (size_t i = 0; i < m_iters && !ShouldStop(); i++)
    {
        auto outputMatrix = (*m_CdataVec)[i]; // m_CdataVec points to vector of raw CUdeviceptr_v2

        if (precisionIndex == DIAG_HALF_PRECISION)
        {
            CHECK_CUBLAS_ERROR_AND_RETURN("cublasHgemm",
                                          m_cublasOps.cublasHgemm(m_cublas,
                                                                  CUBLAS_OP_N,
                                                                  CUBLAS_OP_N,
                                                                  m_matrixDim,
                                                                  m_matrixDim,
                                                                  m_matrixDim,
                                                                  &alphaH,
                                                                  (const __half *)m_AdataFP16,
                                                                  m_matrixDim,
                                                                  (const __half *)m_BdataFP16,
                                                                  m_matrixDim,
                                                                  &betaH,
                                                                  (__half *)outputMatrix,
                                                                  m_matrixDim));
        }
        else if (precisionIndex == DIAG_SINGLE_PRECISION)
        {
            CHECK_CUBLAS_ERROR_AND_RETURN("cublasSgemm_v2",
                                          m_cublasOps.cublasSgemm_v2(m_cublas,
                                                                     CUBLAS_OP_N,
                                                                     CUBLAS_OP_N,
                                                                     m_matrixDim,
                                                                     m_matrixDim,
                                                                     m_matrixDim,
                                                                     &alpha,
                                                                     (const float *)m_AdataFP32,
                                                                     m_matrixDim,
                                                                     (const float *)m_BdataFP32,
                                                                     m_matrixDim,
                                                                     &beta,
                                                                     (float *)outputMatrix,
                                                                     m_matrixDim));
        }
        else
        {
            CHECK_CUBLAS_ERROR_AND_RETURN("cublasDgemm_v2",
                                          m_cublasOps.cublasDgemm_v2(m_cublas,
                                                                     CUBLAS_OP_N,
                                                                     CUBLAS_OP_N,
                                                                     m_matrixDim,
                                                                     m_matrixDim,
                                                                     m_matrixDim,
                                                                     &alphaD,
                                                                     (const double *)m_AdataFP64,
                                                                     m_matrixDim,
                                                                     (const double *)m_BdataFP64,
                                                                     m_matrixDim,
                                                                     &betaD,
                                                                     (double *)outputMatrix,
                                                                     m_matrixDim));
        }
    }
    return 0;
}

double GpuBurnWorker::GetGFlopsMultiplier()
{
    if (m_gflopsMultiplier == 0.0)
    {
        m_gflopsMultiplier = CalculateGFlopsMultiplier(m_matrixDim);
    }

    return m_gflopsMultiplier;
}

/****************************************************************************/
void GpuBurnWorker::run()
{
    double startTime;
    double computeTime = 0;
    double iterEnd     = 0;
    int iterations     = m_iters;
    std::string gflopsKey(PERF_STAT_NAME);

    int st = Bind();
    if (st)
    {
        m_stopTime = timelib_usecSince1970();
        return;
    }

    cublasStatus_t cubSt = m_cublasOps.cublasCreate_v2(&m_cublas);
    if (cubSt != CUBLAS_STATUS_SUCCESS)
    {
        LOG_CUBLAS_ERROR_FOR_PLUGIN(
            m_cudaCommon, &m_plugin, m_plugin.GetDiagnosticTestName(), "cublasCreate_v2", cubSt, 0, 0, false);
        m_stopTime = timelib_usecSince1970();
        return;
    }

    std::stringstream ss;
    ss << "Running with precisions: FP64 " << USE_DOUBLE_PRECISION(m_precision) << ", FP32 "
       << USE_SINGLE_PRECISION(m_precision) << ", FP16 " << USE_HALF_PRECISION(m_precision);
    m_plugin.AddInfoVerboseForGpu(m_plugin.GetDiagnosticTestName(), m_device->gpuId, ss.str());

    startTime = timelib_dsecSince1970();
    std::vector<DcgmError> errorList;
    bool hintedTensorCores = false; /* Have we hinted cublas to use tensor cores yet? */

    if (m_plugin.AlwaysUseTensor())
    {
        log_debug("Enabling tensor math for GPU {} because parameter settings request it.", m_device->gpuId);
        CHECK_CUBLAS_ERROR("cublasSetMathMode", m_cublasOps.cublasSetMathMode(m_cublas, CUBLAS_TENSOR_OP_MATH));
        hintedTensorCores = true;
    }

    double gflopsMultiplier = GetGFlopsMultiplier();

    do
    {
        if (m_plugin.CheckGpuTemperature(m_plugin.GetDiagnosticTestName(), m_dcgmRecorder, m_device->gpuId))
        {
            break;
        }

        double iterStart = timelib_dsecSince1970();
        // Clear previous error counts
        m_error = 0;
        m_nan   = 0;

        // Perform the calculations and check the results
        for (auto &precision : m_precisions)
        {
            /* The number of compute/compare iterations depends on the data type */
            if (precision == DIAG_HALF_PRECISION)
            {
                m_iters = iterations * 4;
            }
            else if (precision == DIAG_SINGLE_PRECISION)
            {
                m_iters = iterations * 2;
            }
            else
            {
                m_iters = iterations;
            }

            double tic = timelib_dsecSince1970();
            st         = InitBuffersForCurrentPrecision(precision);
            double toc = timelib_dsecSince1970();

            if (st || ShouldStop())
            {
                break;
            }

            st = Compute(precision);
            if (st || ShouldStop())
            {
                break;
            }
            st = Compare(precision);
            if (st || ShouldStop())
            {
                break;
            }

            // Save the error and work totals
            m_totalErrors += m_error;
            m_totalNaNs += m_nan;
            m_totalOperations += m_iters;
            iterEnd = timelib_dsecSince1970();

            computeTime = iterEnd - startTime - (toc - tic);
            log_debug("computeTime: {}, InitBufferTime: {}", computeTime, toc - tic);

            /* Give cublas a hint to use tensor cores at the halfway point to add additional coverage */
            if (!hintedTensorCores && (computeTime > m_testDuration / 2.0))
            {
                DCGM_LOG_DEBUG << "Enabling tensor math for GPU " << m_device->gpuId;
                CHECK_CUBLAS_ERROR("cublasSetMathMode", m_cublasOps.cublasSetMathMode(m_cublas, CUBLAS_TENSOR_OP_MATH));
                hintedTensorCores = true;
            }

            if (computeTime > m_testDuration || ShouldStop())
            {
                break;
            }
        }

        double gflops = m_iters * gflopsMultiplier / (iterEnd - iterStart);
        m_plugin.SetGpuStat(m_plugin.GetDiagnosticTestName(), m_device->gpuId, gflopsKey, gflops);

    } while (computeTime < m_testDuration && !ShouldStop() && !st);
    m_stopTime = timelib_secSince1970();
}

/****************************************************************************/
int GpuBurnWorker::InitBuffersForCurrentPrecision(int precisionIndex)
{
    // Select the appropriate pre-allocated vector and device pointer array based on precision
    // No memory allocation or host-to-device copies needed - everything is pre-allocated and populated
    if (precisionIndex == DIAG_HALF_PRECISION)
    {
        m_CdataVec       = &m_CdataVecHalf;
        m_devicePtrArray = &m_devicePtrArrayHalf;
    }
    else if (precisionIndex == DIAG_SINGLE_PRECISION)
    {
        m_CdataVec       = &m_CdataVecSingle;
        m_devicePtrArray = &m_devicePtrArraySingle;
    }
    else // DIAG_DOUBLE_PRECISION
    {
        m_CdataVec       = &m_CdataVecDouble;
        m_devicePtrArray = &m_devicePtrArrayDouble;
    }

    // Pass CUdeviceptr_v2* to the kernel and use as double/float/half ** in the kernel
    m_params[0] = (*m_devicePtrArray).get();

    return 0;
}

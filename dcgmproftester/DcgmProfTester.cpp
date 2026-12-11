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
#include "DcgmProfTester.h"
#include "Arguments.h"
#include "DistributedCudaContext.h"
#include "Entity.h"
#include "PhysicalGpu.h"
#include "Reporter.h"
#include "dcgm_fields.h"
#include "dcgm_fields_internal.hpp"
#include "dcgm_structs.h"
#include "timelib.h"
#include "vector_types.h"
#include <DcgmLogging.h>
#include <dcgm_agent.h>

#include <tclap/Arg.h>
#include <tclap/CmdLine.h>
#include <tclap/SwitchArg.h>
#include <tclap/ValueArg.h>
#include <tclap/ValuesConstraint.h>

#include <DcgmBuildInfo.hpp>
#include <DcgmStringHelpers.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <sys/types.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>


using namespace DcgmNs::ProfTester;

namespace DcgmNs::ProfTester
{
std::atomic_bool g_signalCaught = false;
}
/*****************************************************************************/
/* ctor/dtor */
DcgmProfTester::DcgmProfTester(DistributedCudaContextRuntimeFactoryAnyUniquePtr runtimeFactory,
                               CudaWorkerThreadFactoryAnyUniquePtr cudaWorkerFactory,
                               DcgmNs::DcgmOpsAnyUniquePtr dcgmOps,
                               CudaOpsAnyRef cudaOps)
    : m_argumentSet("dcgmproftester", DCGMPROFTESTER_VERSION)
    , m_dcgmOps(std::move(dcgmOps))
    , m_cudaOps(cudaOps)
    , m_runtimeFactory(std::move(runtimeFactory))
    , m_cudaWorkerFactory(std::move(cudaWorkerFactory))
{
    m_duration          = 30.0; // Total for all equally long parts, in seconds.
    m_reportingInterval = 1.0;  // Report this frequently, in seconds.
    m_targetMaxValue    = false;
    m_dcgmIsInitialized = false;
    m_dcgmHandle        = (dcgmHandle_t) nullptr;
    m_groupId           = (dcgmGpuGrp_t) nullptr;
    m_fieldGroupId      = (dcgmFieldGrp_t) nullptr;
    m_testFieldId       = DCGM_FI_PROF_SM_UTIL_RATIO;
    m_sinceTimestamp    = 0;
    m_startDcgm         = true;
    m_dvsOutput         = false;

    FD_ZERO(&m_parentReadFds);
}

DcgmProfTester::~DcgmProfTester()
{
    m_dcgmCudaContexts.clear();
    m_gpus.clear();

    if (m_dcgmIsInitialized)
    {
        m_dcgmOps.dcgmShutdown();
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmProfTester::ParseCommandLine(int argc, char *argv[])
{
    m_argumentSet.AddDefault(DCGM_FI_PROF_FP64_UTIL_RATIO, ValueRange_t(0.50, 1.0));
    m_argumentSet.AddDefault(DCGM_FI_PROF_FP16_UTIL_RATIO, ValueRange_t(0.50, 1.0));

    /**
     * We don't set a default for FP32_ACTIVE because it depends on the CUDA
     * and compute capability version as version  8.6 has not (yet) been
     * optimized for FP32 and TENSOR operations. This is handled in
     * PhysicalGpu.cpp.
     */

    return m_argumentSet.Parse(argc, argv);
}

/*****************************************************************************/
dcgmReturn_t DcgmProfTester::CreateDcgmGroups(short unsigned int fieldId)
{
    dcgmReturn_t dcgmReturn = DCGM_ST_OK;

    if (!m_startDcgm)
    {
        DCGM_LOG_INFO << "Skipping CreateDcgmGroups() since DCGM validation is disabled.";

        return DCGM_ST_OK;
    }

    char groupName[32] = { 0 };
    snprintf(groupName, sizeof(groupName), "dpt_%d", getpid());

    dcgmReturn = m_dcgmOps.dcgmGroupCreate(m_dcgmHandle, DCGM_GROUP_EMPTY, groupName, &m_groupId);

    if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmGroupCreate() returned " << dcgmReturn << ".";

        return dcgmReturn;
    }

    for (auto &[entityGroupId, entityId] : m_entities)
    {
        dcgmReturn = m_dcgmOps.dcgmGroupAddEntity(m_dcgmHandle, m_groupId, entityGroupId, entityId);

        if (dcgmReturn != DCGM_ST_OK)
        {
            DCGM_LOG_ERROR << "dcgmGroupAddEntity() returned " << dcgmReturn << ".";

            return dcgmReturn;
        }
    }

    /* Note: using groupName again on purpose since field groups and GPU groups are keyed separately */
    dcgmReturn = m_dcgmOps.dcgmFieldGroupCreate(m_dcgmHandle, 1, &fieldId, groupName, &m_fieldGroupId);
    if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmFieldGroupCreate() returned " << dcgmReturn << ".";
        return dcgmReturn;
    }

    return dcgmReturn;
}

dcgmReturn_t DcgmProfTester::DestroyDcgmGroups(void)
{
    dcgmReturn_t dcgmReturn = DCGM_ST_OK;

    if (!m_startDcgm)
    {
        return DCGM_ST_OK;
    }

    dcgmReturn = m_dcgmOps.dcgmGroupDestroy(m_dcgmHandle, m_groupId);

    if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmGroupDestroy() returned " << dcgmReturn << ".";

        return dcgmReturn;
    }

    dcgmReturn = m_dcgmOps.dcgmFieldGroupDestroy(m_dcgmHandle, m_fieldGroupId);
    if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmFieldGroupDestroy() returned " << dcgmReturn << ".";
    }

    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmProfTester::WatchFields(long long updateIntervalUsec, double maxKeepAge, unsigned int testFieldId)
{
    dcgmReturn_t dcgmReturn = DCGM_ST_OK;

    int maxKeepSamples = 0; /* Use maxKeepAge instead */

    if (!m_startDcgm)
    {
        DCGM_LOG_INFO << "Skipping WatchFields() since DCGM validation is disabled.";

        return DCGM_ST_OK;
    }

    dcgmReturn = m_dcgmOps.dcgmWatchFields(
        m_dcgmHandle, m_groupId, m_fieldGroupId, updateIntervalUsec, maxKeepAge, maxKeepSamples);
    if (dcgmReturn == DCGM_ST_REQUIRES_ROOT)
    {
        DCGM_LOG_ERROR << "Profiling requires running as root.";
    }
    else if (dcgmReturn == DCGM_ST_PROFILING_NOT_SUPPORTED)
    {
        DCGM_LOG_ERROR << "Profiling is not supported.";
    }
    else if (dcgmReturn == DCGM_ST_INSUFFICIENT_DRIVER_VERSION)
    {
        DCGM_LOG_ERROR << "Either your driver is older than 418.75 (TRD3) or you "
                          "are not running dcgmproftester as root.";
    }
    else if (dcgmReturn == DCGM_ST_IN_USE)
    {
        DCGM_LOG_ERROR << "Another process is already using the profiling infrastucture. "
                          "If nv-hostengine is running on your box, please kill it before "
                          "running dcgmproftester or use the --no-dcgm-validation option "
                          "to only generate a workload.";
    }
    else if (dcgmReturn == DCGM_ST_NOT_SUPPORTED)
    {
        DCGM_LOG_ERROR << "Field " << testFieldId << " is not supported for your GPU.";
    }
    else if (dcgmReturn == DCGM_ST_GROUP_INCOMPATIBLE)
    {
        DCGM_LOG_ERROR << "dcgmproftester can only test homogeneous GPUs. Please use -i to "
                          "pass a list of GPUs that are the same SKU.";
    }
    else if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmWatchFields() returned " << dcgmReturn << ".";
    }

    return dcgmReturn;
}

/*****************************************************************************/
dcgmReturn_t DcgmProfTester::UnwatchFields(void)
{
    dcgmReturn_t dcgmReturn;

    if (!m_startDcgm)
    {
        DCGM_LOG_INFO << "Skipping UnwatchFields() since DCGM validation is disabled.";

        return DCGM_ST_OK;
    }

    dcgmReturn = m_dcgmOps.dcgmUnwatchFields(m_dcgmHandle, m_groupId, m_fieldGroupId);
    if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmUnwatchFields() returned " << dcgmReturn << ".";
    }

    return dcgmReturn;
}


/*****************************************************************************/
dcgmReturn_t DcgmProfTester::DcgmInit(void)
{
    dcgmReturn_t dcgmReturn = m_dcgmOps.dcgmInit();
    if (dcgmReturn != DCGM_ST_OK)
    {
        std::cerr << "dcgmInit() returned " << std::to_underlying(dcgmReturn) << "." << std::endl;

        return dcgmReturn;
    }

    dcgmReturn = m_dcgmOps.dcgmStartEmbedded(DCGM_OPERATION_MODE_AUTO, &m_dcgmHandle);
    if (dcgmReturn != DCGM_ST_OK)
    {
        std::cerr << "dcgmStartEmbedded() returned " << std::to_underlying(dcgmReturn) << "." << std::endl;

        return dcgmReturn;
    }

    m_dcgmIsInitialized = true;

    return dcgmReturn;
}

/*****************************************************************************/

/**
 * Here, we initialize the list of physical GPUs, and set up Watch Groups
 * as necessary.
 */
dcgmReturn_t DcgmProfTester::InitializeGpus(const Arguments_t &arguments)
{
    /**
     * Here, we add nullptr placeholders for any new GPU IDs we want to test.
     */
    for (auto gpuId : arguments.m_gpuIds)
    {
        m_gpus.insert({ gpuId, nullptr });
    }

    /**
     * Here we get a list of all the GPUs in the system. We do this so we can
     * exclude GPUs from the argument that don't actually exist.
     */

    int count = 0;
    unsigned int gpuIdList[DCGM_MAX_NUM_DEVICES];
    dcgmReturn_t dcgmReturn = m_dcgmOps.dcgmGetAllDevices(m_dcgmHandle, gpuIdList, &count);

    if (dcgmReturn != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "dcgmGetAllDevices() returned " << dcgmReturn << ".";

        return dcgmReturn;
    }

    if (count < 1)
    {
        DCGM_LOG_ERROR << "DCGM found 0 GPUs. There's nothing to test on.";

        return DCGM_ST_GENERIC_ERROR;
    }

    /**
     * If we have not listed ANY GPUs on the command line, we test on all
     * of them.
     */

    bool allGpus = (arguments.m_gpuIds.size() == 0);

    for (int i = 0; i < count; i++)
    {
        unsigned int gpuId = gpuIdList[i];

        /**
         * Add a GPU to our list if it isn't already on it.
         */
        auto it = allGpus ? m_gpus.insert({ gpuId, nullptr }).first : m_gpus.find(gpuId);

        if (it != m_gpus.end())
        {
            /**
             * If the GPU was newly added to our list, we need to create
             * a PhysicalGpu object to track it.
             */
            if (it->second == nullptr) // Initialized for the first time.
            {
                it->second = std::make_unique<PhysicalGpu>(this,
                                                           gpuIdList[i],
                                                           arguments.m_parameters,
                                                           m_dcgmOps.AsAnyRef(),
                                                           m_cudaOps,
                                                           m_cudaWorkerFactory.AsAnyPtr(),
                                                           m_runtimeFactory->Create());

                dcgmReturn_t retVal = it->second->Init(m_dcgmHandle);

                if (retVal != DCGM_ST_OK)
                {
                    DCGM_LOG_ERROR << "GPU " << gpuId << " could not be initialized. Returns: " << retVal << ".";

                    it->second = nullptr; // Don't try and test this one.
                }
            }
            else
            {
                /**
                 * We already initialized this GPU and ran a test on it.
                 * It should be ready for another test.
                 *
                 * TODO: need to decide when to remove GPUs.
                 */
                it->second->SetParameters(arguments.m_parameters);
            }
        }
    }

    // Delete m_gpu entries that were not found or are no longer specified.
    auto it = m_gpus.cbegin();

    while (it != m_gpus.end())
    {
        /**
         * Check if the GPU specified actually exists. If so, a PhysicalGpu
         * will be present.
         */
        if (it->second == nullptr)
        {
            DCGM_LOG_ERROR << "GPU " << it->first << " does not exist or can't be tested.";

            it = m_gpus.erase(it);

            continue;
        }

        if (!allGpus)
        {
            /**
             * Check if the GPU specified was indicated on the command line.
             * If not, it will be removed.
             */
            bool deletedGpu { true };

            for (auto gpuId : arguments.m_gpuIds)
            {
                if (it->first == gpuId)
                {
                    deletedGpu = false;

                    break;
                }
            }

            if (deletedGpu)
            {
                it = m_gpus.erase(it);
                continue;
            }
        }

        it++;
    }

    dcgmReturn = InitializeGpuInstances();
    if (dcgmReturn != DCGM_ST_OK)
        return dcgmReturn;

    dcgmReturn = CreateDcgmGroups(arguments.m_parameters.m_fieldId);
    if (dcgmReturn != DCGM_ST_OK)
        return dcgmReturn;

    return DCGM_ST_OK;
}

/*****************************************************************************/

/**
 * Here, we shutdown the list of physical GPUs, and clear up Watch Groups
 * as necessary.
 */
dcgmReturn_t DcgmProfTester::ShutdownGpus(void)
{
    // Stop and release worker contexts before dropping GPU ownership.
    NukeChildren(true);
    m_gpus.clear();

    dcgmReturn_t dcgmReturn;

    dcgmReturn = ShutdownGpuInstances();
    if (dcgmReturn != DCGM_ST_OK)
    {
        return dcgmReturn;
    }

    dcgmReturn = DestroyDcgmGroups();
    if (dcgmReturn != DCGM_ST_OK)
    {
        return dcgmReturn;
    }

    return DCGM_ST_OK;
}


/*****************************************************************************/
dcgmReturn_t DcgmProfTester::Init(int argc, char *argv[])
{
    dcgmReturn_t dcgmReturn = DCGM_ST_OK;

    dcgmReturn = ParseCommandLine(argc, argv);
    if (dcgmReturn != DCGM_ST_OK)
    {
        std::cerr << "Command line parsing failed." << std::endl;

        return dcgmReturn;
    }

    /* Start DCGM. We will initialize CUDA in each of the per-slice (only one
       if not MIG) worker processes.
    */
    dcgmReturn = DcgmInit();
    return dcgmReturn;
}

// Abort Physical GPU processes. Something went very wrong.
void DcgmProfTester::AbortOtherChildren(unsigned int gpuId)
{
    /**
     * We don't abort the one specified as it already aborted itself. And we
     * don't abort more after we find ourselves because we were called to abort
     * all the ones initialized before the one specified in a similar (ordered)
     * map iteration.
     */

    for (auto &[id, gpu] : m_gpus)
    {
        if (id == gpuId)
        {
            break;
        }

        gpu->AbortChildren();
    }

    m_dcgmCudaContexts.clear();
}

/* Nuke child processes. This tries to be gentle before aborting it. It
 * should be used if the children have already started processing a request
 * as opposed to not. Generally Aborting the child will cause it to die
 * from SIGPIPE when it can't do I/O on its pipes, sending an "X" will let
 * it try to exit cleanly if it is done working and waiting for another
 * command.
 */
void DcgmProfTester::NukeChildren(bool force)
{
    for (auto &[gpuId, gpu] : m_gpus)
    {
        gpu->NukeChildren(force);
    }

    m_dcgmCudaContexts.clear();
}

/*****************************************************************************/

/**
 * One-of reporting management for use by Physical GPU classes to coordinate
 * their reporting.
 */


//  Is this the first tick in the current part from any GPU?
bool DcgmProfTester::IsFirstTick(void) const
{
    return m_isFirstTick;
}

// Set (or clear)  the first tick in the current part from any GPU.
void DcgmProfTester::SetFirstTick(bool value)
{
    m_isFirstTick = value;
}

// Get the next test part we expect.
unsigned int DcgmProfTester::GetNextPart(void) const
{
    return m_nextPart;
}

// Get the next test part we expect.
void DcgmProfTester::SetNextPart(unsigned int value)
{
    m_nextPart = value;
}


/*****************************************************************************/
void DcgmProfTester::ReportWorkerStarted(DistributedCudaContext &worker)
{
    int fd = worker.GetReadFD();

    m_dcgmCudaContexts[fd] = &worker;

    FD_SET(fd, &m_parentReadFds);

    if (fd > m_maxFd)
    {
        m_maxFd = fd;
    }
}


/*****************************************************************************/
void DcgmProfTester::ReportWorkerFailed(DistributedCudaContext &worker)
{
    int fd = worker.GetReadFD();
    if (fd < 0)
    {
        return;
    }

    FD_CLR(fd, &m_parentReadFds);
    m_dcgmCudaContexts.erase(fd);

    if (fd == m_maxFd)
    {
        while ((m_maxFd > 0) && !FD_ISSET(m_maxFd, &m_parentReadFds))
        {
            --m_maxFd;
        }
    }
}


/*****************************************************************************/
dcgmReturn_t DcgmProfTester::CreateWorkers(unsigned int testFieldId)
{
    for (auto &gpuInstance : m_gpuInstances)
    {
        DistributedCudaContext *worker { nullptr };
        std::string cudaVisibleDevices { "" };

        std::map<dcgm_field_entity_group_t, dcgm_field_eid_t> entities;

        dcgmGroupEntityPair_t entity;

        entities[DCGM_FE_GPU] = gpuInstance.m_gpuId;

        /**
         * We always save a prospective value for CUDA_VISIBLE_DEVICES in the
         * dcgmproftester main thread. The dcgmproftester worker thread will set
         * it in the MIG case to ensure we work on the right MIG slice. In the
         * non-MIG case, we can actually get the physical GPU Device ID, and
         * CUDA_VISIBLE_DEVICES lists all non-MIG GPUs (so NvLink tests work).
         */

        if (gpuInstance.m_isMig)
        {
            if ((testFieldId != DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND)
                && (testFieldId != DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND))
            {
                entities[DCGM_FE_GPU_I]  = gpuInstance.m_gi;
                entities[DCGM_FE_GPU_CI] = gpuInstance.m_ci;
            }

            entity.entityGroupId = DCGM_FE_GPU_CI;
            entity.entityId      = gpuInstance.m_ci;
        }
        else
        {
            entity.entityGroupId = DCGM_FE_GPU;
            entity.entityId      = gpuInstance.m_gpuId;
        }

        dcgmReturn_t dcgmReturn = m_gpus[gpuInstance.m_gpuId]->HelperGetCudaVisibleGPUs(cudaVisibleDevices, entity);
        if (dcgmReturn != DCGM_ST_OK)
        {
            AbortOtherChildren(gpuInstance.m_gpuId);

            DCGM_LOG_ERROR << "Could not get CUDA_VISIBLE_DEVICES environment variable (" << (int)dcgmReturn << ")";

            return DCGM_ST_GENERIC_ERROR;
        }

        worker = m_gpus[gpuInstance.m_gpuId]->AddSlice(std::move(entities), entity, cudaVisibleDevices);

        if (worker == nullptr) // Failure to add a worker slice.
        {
            return DCGM_ST_GENERIC_ERROR;
        }
    }

    return DCGM_ST_OK;
}


/*****************************************************************************/
dcgmReturn_t DcgmProfTester::StartTests(unsigned int maxGpusInParallel,
                                        unsigned int &runningGpus,
                                        std::vector<DcgmNs::ProfTester::PhysicalGpuAnyPtr> &readyGpus)
{
    dcgmReturn_t rtSt { DCGM_ST_OK };

    for ([[maybe_unused]] auto &[gpuId, gpu] : m_gpus)
    {
        rtSt = gpu->StartTests(); // Will not start workers already running.

        if ((rtSt == DCGM_ST_OK) && gpu->AllStarted())
        {
            /**
             * We are already started, so we just need to run tests.
             * This can happen when we reuse started GPU (or GPU MIG slice)
             * worker processes. Normally, we are not AllStarted until the GPU
             * (or GPU MIG slice) workers report that they started to the
             * Physical GPU object. When that happens, the Physical GPU
             * advances to the Running state and actually start the test either
             * on the entire GPU or the MIG slice worker processes.
             *
             * But, in this case, the GPU workers were already started, so there
             * are no starting indications from worker processes to drive the
             * transition from Starting to Running, so we request that
             * transition here.
             */

            if ((maxGpusInParallel == 0) || (runningGpus < maxGpusInParallel))
            {
                rtSt = gpu->RunTests();

                if (rtSt == DCGM_ST_OK)
                {
                    runningGpus++;
                }
            }
            else
            {
                readyGpus.emplace_back(gpu.get());
            }
        }

        if (rtSt != DCGM_ST_OK)
        {
            AbortOtherChildren(gpuId);

            return rtSt;
        }
    }

    return rtSt;
}


/*****************************************************************************/
dcgmReturn_t DcgmProfTester::ProcessResponses(unsigned int maxGpusInParallel,
                                              unsigned int &runningGpus,
                                              std::vector<DcgmNs::ProfTester::PhysicalGpuAnyPtr> &readyGpus,
                                              double duration

)
{
    dcgmReturn_t rtSt { DCGM_ST_OK };
    fd_set rfds;
    size_t physicalGPUsReported { 0 };

    while (physicalGPUsReported < m_gpus.size())
    {
        std::memcpy(&rfds, &m_parentReadFds, sizeof(fd_set));

        double timeout = duration * m_gpuInstances.size() * 2.0 + 0.5;

        // Some tests (1004) take a while to spin up.
        if (timeout < 30.0)
        {
            timeout = 30.0;
        }

        timeval tv;

        double timeoutInt;
        double timeoutFrac;

        timeoutFrac = modf(timeout, &timeoutInt);

        tv.tv_sec  = (decltype(tv.tv_sec))(timeoutInt);
        tv.tv_usec = (decltype(tv.tv_usec))(timeoutFrac * 1000000.0);

        int readyWorkers = select(m_maxFd + 1, &rfds, nullptr, nullptr, &tv);

        if (readyWorkers < 0) // select error
        {
            NukeChildren(true);
            UnwatchFields();

            return DCGM_ST_GENERIC_ERROR;
        }

        if (readyWorkers == 0) // timeout
        {
            NukeChildren(true);
            UnwatchFields();

            return DCGM_ST_GENERIC_ERROR;
        }

        // Handle workers with data.

        for (unsigned int fd = 0; (fd <= static_cast<unsigned int>(m_maxFd)) && (readyWorkers > 0); fd++)
        {
            if (!FD_ISSET(fd, &rfds))
            {
                // This worker has no response yet.
                continue;
            }

            readyWorkers--;

            auto worker = m_dcgmCudaContexts[fd];

            if (worker == nullptr)
            {
                DCGM_LOG_WARNING << "*** NULLPTR worker on fd " << fd << ". ";

                continue;
            }

            auto physicalGpu     = worker->GetPhysicalGpu();
            auto allreadyStarted = physicalGpu->AllStarted();
            auto alreadyReported = physicalGpu->AllReported();

            rtSt = physicalGpu->ProcessResponse(worker);

            if (physicalGpu->WorkerReported())
            {
                FD_CLR(fd, &m_parentReadFds);
                m_dcgmCudaContexts.erase(fd);

                // We only check this when it makes a difference.
                if (fd == static_cast<unsigned int>(m_maxFd))
                {
                    while ((m_maxFd > 0) && !FD_ISSET(m_maxFd, &m_parentReadFds))
                    {
                        --m_maxFd;
                    }
                }
            }

            if (!allreadyStarted && physicalGpu->AllStarted())
            {
                /**
                 * This GPU is ready to run tests.
                 */

                if ((maxGpusInParallel == 0) || (runningGpus < maxGpusInParallel))
                {
                    rtSt = physicalGpu->RunTests();

                    if (rtSt == DCGM_ST_OK)
                    {
                        runningGpus++;
                    }
                    else
                    {
                        NukeChildren(true);
                        UnwatchFields();
                        if (rtSt == DCGM_ST_NOT_SUPPORTED)
                        {
                            return rtSt;
                        }
                        else
                        {
                            DCGM_LOG_ERROR << "Test failed with " << errorString(rtSt)
                                           << ". Converting to generic error.";
                            return DCGM_ST_GENERIC_ERROR;
                        }
                    }
                }
                else
                {
                    readyGpus.push_back(physicalGpu);
                }
            }

            // Check if this physical GPU finished reporting results.
            if (!alreadyReported && physicalGpu->AllReported())
            {
                physicalGPUsReported++;

                --runningGpus;

                auto it = readyGpus.begin();

                if (it != readyGpus.end())
                {
                    rtSt = (*it)->RunTests();

                    readyGpus.erase(it);

                    if (rtSt == DCGM_ST_OK)
                    {
                        runningGpus++;
                    }
                    else
                    {
                        NukeChildren(true);
                        UnwatchFields();

                        if (rtSt == DCGM_ST_NOT_SUPPORTED)
                        {
                            return rtSt;
                        }
                        else
                        {
                            DCGM_LOG_ERROR << "Test failed with " << errorString(rtSt)
                                           << ". Converting to generic error.";
                            return DCGM_ST_GENERIC_ERROR;
                        }
                    }
                }
            }
        }
    }

    return DCGM_ST_OK;
}


/*****************************************************************************/
dcgmReturn_t DcgmProfTester::RunTests(double reportingInterval,
                                      double duration,
                                      unsigned int testFieldId,
                                      unsigned int maxGpusInParallel)
{
    dcgmReturn_t rtSt { DCGM_ST_OK };

    if ((rtSt = CreateWorkers(testFieldId)) != DCGM_ST_OK)
    {
        return rtSt;
    }

    unsigned int runningGpus { 0 };

    std::vector<DcgmNs::ProfTester::PhysicalGpuAnyPtr> readyGpus; /* Physical GPUs ready to run tests. */

    /**
     * PCIE and NvLINK tests have to be serialized as various GPUs may conflict
     * for PCIE or NvLINK resources. Future versions might determine if this
     * conflict actually exists between running and ready GPUs.
     */

    switch (testFieldId)
    {
        case DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND:
        case DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND:
            maxGpusInParallel = 1;
            break;

        default:
            break;
    }

    SetFirstTick(false);
    SetNextPart(0);

    if ((rtSt = StartTests(maxGpusInParallel, runningGpus, readyGpus)) != DCGM_ST_OK)
    {
        return rtSt;
    }

    static const unsigned int cUsecInSec = 1000000;

    if ((rtSt = WatchFields(cUsecInSec * reportingInterval, duration, testFieldId)) != DCGM_ST_OK)
    {
        NukeChildren(true);

        return rtSt;
    }

    /*
     * We have now started up all worker processes. We should check if they are
     * ready to receive commands. They send back P\n if initialization passed,
     * and F\n if it failed. If they are crashed, they have closed their side
     * of the pipes between us.
     */

    if ((rtSt = ProcessResponses(maxGpusInParallel, runningGpus, readyGpus, duration)) != DCGM_ST_OK)
    {
        return rtSt;
    }

    UnwatchFields();

    unsigned int i = 0;

    bool failed { false };

    for (auto &[_, gpu] : m_gpus)
    {
        /*
         * By default, a Physical GPU has testing marked "valid". It can become
         * invalid if testing fails. However, if testing is never started
         * because of an initialization failure (which can happen whether or not
         * we validate operation), it remains "valid". In that case, we double
         * check if any worker was marked failed because it did not properly
         * start up. That's the difference between TEST failure and TESTING
         * failure.
         */
        if (gpu->AnyWorkerRequestFailed())
        {
            error_reporter << "GPU " << i << ", TestField " << testFieldId << " testing FAILED."
                           << ReporterBase::new_line;
            failed = true;
        }

        if (!gpu->IsValidated())
        {
            error_reporter << "GPU " << i << ", TestField " << testFieldId << " test " << "FAILED."
                           << ReporterBase::new_line;
            failed = true;
        }
        else
        {
            info_reporter << "GPU " << i << ", TestField " << testFieldId << " test " << "PASSED."
                          << ReporterBase::new_line;
        }

        i++;
    }

    return failed ? DCGM_ST_GENERIC_ERROR : DCGM_ST_OK;
}


/**
 * Initializes CUDA contexts - one per physical CPU or one per MIG slice.
 *
 * @return Returns DCGM_ST_OK on success, other on error.
 */
dcgmReturn_t DcgmProfTester::InitializeGpuInstances(void)
{
    dcgmMigHierarchy_v2 hierarchy {};

    hierarchy.version = dcgmMigHierarchy_version2;

    dcgmReturn_t ret = m_dcgmOps.dcgmGetGpuInstanceHierarchy(m_dcgmHandle, &hierarchy);
    if (ret != DCGM_ST_OK)
    {
        DCGM_LOG_ERROR << "Failed to enumerate GPU instances: " << errorString(ret);

        return ret;
    }

    try
    {
        if (hierarchy.count > 0)
        {
            std::unordered_map<dcgm_field_eid_t, dcgmMigHierarchyInfo_v2 *> gpuInstances;

            // Count GPU instances and per-GPU instance Compute instances.
            for (auto *p = hierarchy.entityList; p < hierarchy.entityList + hierarchy.count; p++)
            {
                m_entities.emplace_back(dcgmGroupEntityPair_t { p->entity.entityGroupId, p->entity.entityId });

                if ((p->entity.entityGroupId == DCGM_FE_GPU_I) && (p->parent.entityGroupId == DCGM_FE_GPU)
                    && (m_gpus.find(p->parent.entityId) != m_gpus.end()))
                {
                    gpuInstances[p->entity.entityId] = p;
                }
                else if ((p->entity.entityGroupId == DCGM_FE_GPU_CI) && (p->parent.entityGroupId == DCGM_FE_GPU_I)
                         && (gpuInstances.find(p->parent.entityId) != gpuInstances.end()))
                {
                    m_gpuInstances.emplace_back(gpuInstances[p->parent.entityId]->parent.entityId,
                                                gpuInstances[p->parent.entityId]->entity.entityId,
                                                p->entity.entityId);
                }
            }
        }

        // Pick up non-MIG GPUs.
        for (auto &[gpuId, gpu] : m_gpus)
        {
            // GPUs are not reported as entities in mig hierarchy. Add the GPU
            // here regardless of the condition below
            m_entities.emplace_back(dcgmGroupEntityPair_t { DCGM_FE_GPU, gpuId });

            if (!gpu->IsMIG())
            {
                m_gpuInstances.emplace_back(gpuId);
            }
        }
    }
    catch (...) // Generally std::bad_alloc but we catch all.
    {
        DCGM_LOG_ERROR << "Cannot allocate CUDA worker processes";
        return DCGM_ST_GENERIC_ERROR;
    }

    return DCGM_ST_OK;
}

/**
 * Shuts down CUDA contexts - one per physical CPU or one per MIG slice.
 *
 * @return Returns DCGM_ST_OK on success, other on error.
 */
dcgmReturn_t DcgmProfTester::ShutdownGpuInstances(void)
{
    m_entities.clear();
    m_gpuInstances.clear();

    return DCGM_ST_OK;
}

std::expected<std::vector<dcgm_field_eid_t>, std::string> DcgmProfTester::GetMaxwellPascalVoltaArchGpus()
{
    bool const allGpuIds = m_argumentSet.GetGpuIdsString() == "all";
    std::vector<dcgm_field_eid_t> gpuIds;

    if (allGpuIds)
    {
        int count = 0;
        unsigned int gpuIdList[DCGM_MAX_NUM_DEVICES];
        dcgmReturn_t dcgmReturn = m_dcgmOps.dcgmGetAllDevices(m_dcgmHandle, gpuIdList, &count);

        if (dcgmReturn != DCGM_ST_OK)
        {
            std::string errorString = fmt::format("failed to get all devices from DCGM, error: {}", dcgmReturn);
            log_error(errorString);
            return std::unexpected(errorString);
        }
        for (int i = 0; i < count; i++)
        {
            gpuIds.push_back(gpuIdList[i]);
        }
    }
    else
    {
        auto gpuIdsStr = m_argumentSet.GetGpuIdsString();
        std::vector<std::string> gpuIdsStrs;
        dcgmTokenizeString(gpuIdsStr, ",", gpuIdsStrs);
        for (auto const &gpuIdStr : gpuIdsStrs)
        {
            try
            {
                gpuIds.push_back(std::stoi(gpuIdStr));
            }
            catch (std::invalid_argument const &)
            {
                std::string errorString = fmt::format("Invalid GPU ID: {}", gpuIdStr);
                log_error(errorString);
                return std::unexpected(errorString);
            }
            catch (std::out_of_range const &)
            {
                std::string errorString = fmt::format("GPU ID out of range: {}", gpuIdStr);
                log_error(errorString);
                return std::unexpected(errorString);
            }
        }
    }

    std::vector<dcgm_field_eid_t> foundGpus;
    for (auto const entityId : gpuIds)
    {
        dcgmChipArchitecture_t chipArchitecture;
        dcgmReturn_t ret = m_dcgmOps.dcgmGetGpuChipArchitecture(m_dcgmHandle, entityId, &chipArchitecture);
        if (ret != DCGM_ST_OK)
        {
            std::string errorString
                = fmt::format("failed to get chip architecture for GPU ID {}, error: {}", entityId, ret);
            log_error(errorString);
            return std::unexpected(errorString);
        }
        if (chipArchitecture == DCGM_CHIP_ARCH_MAXWELL || chipArchitecture == DCGM_CHIP_ARCH_PASCAL
            || chipArchitecture == DCGM_CHIP_ARCH_VOLTA)
        {
            foundGpus.push_back(entityId);
        }
    }
    return foundGpus;
}

/*****************************************************************************/
dcgmReturn_t DcgmProfTester::Process(std::function<dcgmReturn_t(Arguments_t const &arguments)> processArgument)
{
    return m_argumentSet.Process([this, processArgument](Arguments_t const &arguments) {
        m_startDcgm = !arguments.m_parameters.m_noDcgmValidation;

        return processArgument(arguments);
    });
}

void DcgmProfTester::InitializeLogging(std::string logFile, DcgmLoggingSeverity_t logLevel)
{
    /**
     * Right now, we can only initialize once.
     */
    if (!m_isLoggingInitialized)
    {
        const DcgmLoggingSeverity_t consoleSeverity = DcgmLoggingSeverityWarning;
        DcgmLoggingInit(logFile.c_str(), logLevel, consoleSeverity);
        RouteLogToConsoleLogger(BASE_LOGGER);
        m_isLoggingInitialized = true;
    }
    else
    {
        SetLoggerSeverity(BASE_LOGGER, logLevel);
    }
}

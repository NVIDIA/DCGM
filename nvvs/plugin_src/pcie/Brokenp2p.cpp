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

#include <sstream>

#include "Brokenp2p.h"

#include "Pcie.h"

#define ERR_BUF_SIZE 2048

Brokenp2p::Brokenp2p(BusGrind *bg,
                     std::vector<PluginDevice *> &gpus,
                     size_t size,
                     DcgmNs::DcgmOpsAnyRef dcgmOps,
                     dcgmHandle_t handle,
                     CudaOpsAnyRef cudaOps)
    : m_bg(bg)
    , m_gpus(gpus)
    , m_size(size)
    , m_dcgmOps(dcgmOps)
    , m_handle(handle)
    , m_cudaOps(cudaOps)
    , m_func(nullptr)
{
    if (bg == nullptr)
    {
        DCGM_LOG_ERROR << "Cannot initialize the Broken P2P subtest without a plugin";
    }
}

#define CHECKRT(call)                                                                                          \
    do                                                                                                         \
    {                                                                                                          \
        cudaError_t _status = call;                                                                            \
        if (_status != cudaSuccess)                                                                            \
        {                                                                                                      \
            errStr = fmt::format(                                                                              \
                "Error on line {} {} {}: {}", __FILE__, __LINE__, #call, m_cudaOps.cudaGetErrorName(_status)); \
            passed = false;                                                                                    \
            goto cleanup;                                                                                      \
        }                                                                                                      \
    } while (0)

void Brokenp2p::ResetCudaDevices(int cudaId1, int cudaId2)
{
    m_cudaOps.cudaSetDevice(cudaId1);
    m_cudaOps.cudaDeviceReset();
    m_cudaOps.cudaSetDevice(cudaId2);
    m_cudaOps.cudaDeviceReset();
}

bool Brokenp2p::PerformP2PWrite(void *bufferd1,
                                int cudaId1,
                                void *bufferd2,
                                int cudaId2,
                                void *hostBuf,
                                void *expected,
                                size_t size,
                                std::string &errStr)
{
    cudaError_t status = m_cudaOps.cudaMemcpyPeer(bufferd1, cudaId1, bufferd2, cudaId2, size);
    if (status != cudaSuccess)
    {
        errStr = fmt::format(
            "Failed on cudaMemcpyPeer when copying {} bytes: {}", size, m_cudaOps.cudaGetErrorName(status));
        return false;
    }

    status = m_cudaOps.cudaDeviceSynchronize();
    if (status != cudaSuccess)
    {
        errStr = fmt::format("Failed on cudaDeviceSynchronize after cudaMemcpyPeer ({} bytes): {}",
                             size,
                             m_cudaOps.cudaGetErrorName(status));
        return false;
    }

    status = m_cudaOps.cudaMemcpy(hostBuf, bufferd1, size, cudaMemcpyDefault);
    if (status != cudaSuccess)
    {
        errStr = fmt::format("Failed on cudaMemcpy when reading {} bytes to host (cudaMemcpyDefault): {}",
                             size,
                             m_cudaOps.cudaGetErrorName(status));
        return false;
    }

    status = m_cudaOps.cudaDeviceSynchronize();
    if (status != cudaSuccess)
    {
        errStr = fmt::format("Failed on cudaDeviceSynchronize after cudaMemcpy ({} bytes): {}",
                             size,
                             m_cudaOps.cudaGetErrorName(status));
        return false;
    }

    if (memcmp(hostBuf, expected, size) != 0)
    {
        errStr = fmt::format("P2P write verification failed: buffer mismatch after {}-byte peer copy.", size);
        return false;
    }
    return true;
}

bool Brokenp2p::CheckPairP2pWindow(int cudaId1, int cudaId2, std::string &errStr)
{
    m_cudaOps.cudaSetDevice(cudaId1);
    cudaError_t status = m_cudaOps.cudaDeviceEnablePeerAccess(cudaId2, 0);
    if (status != cudaSuccess)
    {
        // Peer access isn't possible - skip testing these two GPUs
        log_info("Skipping the p2p copy test for CUDA GPUs {} and {}: can't enable peer access for GPU {}",
                 cudaId1,
                 cudaId2,
                 cudaId2);
        return true;
    }
    m_cudaOps.cudaSetDevice(cudaId2);
    status = m_cudaOps.cudaDeviceEnablePeerAccess(cudaId1, 0);
    if (status != cudaSuccess)
    {
        // Peer access isn't possible - skip testing these two GPUs
        log_info("Skipping the p2p copy test for CUDA GPUs {} and {}: can't enable peer access for GPU {}",
                 cudaId1,
                 cudaId2,
                 cudaId1);
        return true;
    }
    m_cudaOps.cudaSetDevice(cudaId1);

    bool passed = true;

    int *bufferd1      = nullptr;
    int *bufferd2      = nullptr;
    int *hostBufferSrc = (int *)calloc(1, m_size);
    int *hostBufferDst = (int *)calloc(1, m_size);

    size_t stride      = 64 * 1024 / sizeof(int);
    size_t offset_size = m_size / sizeof(int);

    CHECKRT(m_cudaOps.cudaMalloc(reinterpret_cast<void **>(&bufferd1), m_size));
    CHECKRT(m_cudaOps.cudaMemset(bufferd1, -1, m_size));
    CHECKRT(m_cudaOps.cudaDeviceSynchronize());

    // Initialize device 2's buffer
    m_cudaOps.cudaSetDevice(cudaId2);
    CHECKRT(m_cudaOps.cudaMalloc(reinterpret_cast<void **>(&bufferd2), m_size));

    for (size_t offset = 0; offset < offset_size; offset += stride)
    {
        hostBufferSrc[offset] = offset * 4;
    }
    m_cudaOps.cudaMemcpy(bufferd2, hostBufferSrc, m_size, cudaMemcpyDefault);
    CHECKRT(m_cudaOps.cudaDeviceSynchronize());

    // Perform a small write from device 2 to device 1.
    static const int EIGHT_BYTES = 8;
    if (PerformP2PWrite(bufferd1, cudaId1, bufferd2, cudaId2, hostBufferDst, hostBufferSrc, EIGHT_BYTES, errStr))
    {
        passed = PerformP2PWrite(bufferd1, cudaId1, bufferd2, cudaId2, hostBufferDst, hostBufferSrc, m_size, errStr);
        if (!passed)
        {
            log_error("Failed when attempting to perform a write of {} bytes: '{}'.", m_size, errStr);
        }
    }
    else
    {
        log_error("Failed when attempting to perform a small write of {} bytes: '{}'.", EIGHT_BYTES, errStr);
        passed = false;
    }

cleanup:
    m_cudaOps.cudaFree(bufferd1);
    m_cudaOps.cudaFree(bufferd2);
    free(hostBufferSrc);
    free(hostBufferDst);

    ResetCudaDevices(cudaId1, cudaId2);

    return passed;
}

void GetP2PError(timelib64_t const &startTime,
                 unsigned int const &gpuId,
                 dcgmError_t &memoryError,
                 dcgmError_t &writerError,
                 DcgmNs::DcgmOpsAnyRef dcgmOps,
                 dcgmHandle_t handle)
{
    auto fieldId                                 = DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND;
    dcgmFieldSummaryRequest_t nvlinkFieldRequest = { .version         = dcgmFieldSummaryRequest_version1,
                                                     .fieldId         = DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND,
                                                     .entityGroupId   = DCGM_FE_GPU,
                                                     .entityId        = gpuId,
                                                     .summaryTypeMask = DCGM_SUMMARY_MAX,
                                                     .startTime       = static_cast<uint64_t>(startTime),
                                                     .endTime         = 0,
                                                     .response        = {} };
    enum class P2pLink : std::uint8_t
    {
        NvLink,
        Pcie,
        NoInfo
    };
    P2pLink p2pLink = P2pLink::Pcie;

    DCGM_LOG_DEBUG << "Requesting field summary max for field " << fieldId << " from start time " << startTime;
    dcgmReturn_t dcgmRet = dcgmOps.dcgmGetFieldSummary(handle, &nvlinkFieldRequest);
    if (dcgmRet == DCGM_ST_NOT_WATCHED)
    {
        log_debug("Field {} is not watched; cannot determine link type", fieldId);
        p2pLink = P2pLink::NoInfo;
    }
    else if (dcgmRet == DCGM_ST_OK)
    {
        DCGM_LOG_DEBUG << "Field " << fieldId << " summary value read for GPU " << gpuId << " : "
                       << nvlinkFieldRequest.response.values[0].i64;
        if (nvlinkFieldRequest.response.values[0].i64 != 0
            && nvlinkFieldRequest.response.values[0].i64 != DCGM_INT64_BLANK)
        {
            p2pLink = P2pLink::NvLink;
        }
    }
    else if (dcgmRet == DCGM_ST_NO_DATA)
    {
        log_debug("No data available for field {} for GPU {}", fieldId, gpuId);
    }
    else
    {
        log_warning("Error getting field summary for field {} for GPU {}: {}", fieldId, gpuId, dcgmRet);
        p2pLink = P2pLink::NoInfo;
    }
    switch (p2pLink)
    {
        case P2pLink::NvLink:
            memoryError = DCGM_FR_BROKEN_P2P_NVLINK_MEMORY_DEVICE;
            writerError = DCGM_FR_BROKEN_P2P_NVLINK_WRITER_DEVICE;
            break;
        case P2pLink::Pcie:
            memoryError = DCGM_FR_BROKEN_P2P_PCIE_MEMORY_DEVICE;
            writerError = DCGM_FR_BROKEN_P2P_PCIE_WRITER_DEVICE;
            break;
        case P2pLink::NoInfo:
            memoryError = DCGM_FR_BROKEN_P2P_MEMORY_DEVICE;
            writerError = DCGM_FR_BROKEN_P2P_WRITER_DEVICE;
            break;
    }
}

nvvsPluginResult_t Brokenp2p::RunTest()
{
    if (m_gpus.size() < 2)
    {
        return NVVS_RESULT_PASS;
    }

    nvvsPluginResult_t ret = NVVS_RESULT_PASS;

    for (size_t d1 = 0; d1 < m_gpus.size(); d1++)
    {
        for (size_t d2 = 0; d2 < m_gpus.size(); d2++)
        {
            if (d1 == d2)
            {
                continue;
            }

            DCGM_LOG_DEBUG << "Testing GPUs " << m_gpus[d1]->gpuId << " and " << m_gpus[d2]->gpuId
                           << " for p2p issues.";

            timelib64_t startTime = timelib_usecSince1970();
            std::string errStr;
            bool passed = CheckPairP2pWindow(m_gpus[d1]->cudaDeviceIdx, m_gpus[d2]->cudaDeviceIdx, errStr);

            if (!passed)
            {
                dcgmError_t memoryError, writerError;
                GetP2PError(startTime, m_gpus[d2]->gpuId, memoryError, writerError, m_dcgmOps, m_handle);

                log_debug("Memory device {} and p2p writer device {} failed: \"{}\"",
                          m_gpus[d1]->gpuId,
                          m_gpus[d2]->gpuId,
                          errStr);
                DcgmError d1Err { m_gpus[d1]->gpuId };
                DCGM_ERROR_FORMAT_MESSAGE(memoryError, d1Err, m_gpus[d1]->gpuId, m_gpus[d2]->gpuId, errStr.c_str());
                m_bg->AddError(m_bg->GetPcieTestName(), d1Err);
                DcgmError d2Err { m_gpus[d2]->gpuId };
                DCGM_ERROR_FORMAT_MESSAGE(writerError, d2Err, m_gpus[d2]->gpuId, m_gpus[d1]->gpuId, errStr.c_str());
                m_bg->AddError(m_bg->GetPcieTestName(), d2Err);
                m_bg->SetResultForGpu(m_bg->GetPcieTestName(), m_gpus[d1]->gpuId, NVVS_RESULT_FAIL);
                m_bg->SetResultForGpu(m_bg->GetPcieTestName(), m_gpus[d2]->gpuId, NVVS_RESULT_FAIL);
                ret = NVVS_RESULT_FAIL;
            }
            else
            {
                log_debug("Memory device {} and p2p writer device {} passed.", m_gpus[d1]->gpuId, m_gpus[d2]->gpuId);
            }
        }
    }

    return ret;
}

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
#ifndef _NVVS_NVVS_Plugin_common_H_
#define _NVVS_NVVS_Plugin_common_H_

#include "DcgmRecorder.h"
#include "Plugin.h"
#include <DcgmLogging.h>
#include <expected>

#define RUN_CUDA_KERNEL_REC \
    "Please check if a CUDA sample program can be run successfully on this host. Refer to https://github.com/nvidia/cuda-samples"

double constexpr DEFAULT_MIN_ALLOCATION_PERCENTAGE = 75.0;

/********************************************************************/
/*
 * Sets the result for the GPU based on the value of 'passed'. Logs warnings from 'errorList' if the result is fail.
 * Sets 'allPassed' to false if the result is failed for this GPU.
 *
 * 'i' is the index of the GPU in 'gpuList'; the GPU ID is the value in the vector (i.e. gpuList[i] is GPU ID).
 * If 'dcgmCommError' is true, sets result for all GPUs starting at index 'i' to fail and adds a warning to
 * 'errorListAllGpus'.
 */
void CheckAndSetResult(Plugin *p,
                       std::string const &testName,
                       const std::vector<unsigned int> &gpuList,
                       size_t i,
                       bool passed,
                       const std::vector<DcgmError> &errorList,
                       bool &allPassed,
                       bool dcgmCommError);

/********************************************************************/
/*
 * Returns whether the environmental variable for Small FrameBuffer mode
 * is set. This is a hint that we're not testing the plugins in their entirety
 * but just want them to run minimally to test something else.
 *
 * Startup time for plugins scales linearly with the number of GPUs we have and
 * how much FB (FrameBuffer) we allocate per GPU. Setting this will cause plugins
 * that allocate a lot of FB to start faster. This should only be used from the
 * DCGM test framework.
 */
bool IsSmallFrameBufferModeSet(void);

/********************************************************************/
/**
 * Gets the CUDA driver major and minor versions from DCGM.
 *
 * @param[in] dcgmRecorder Recorder used to read @c DCGM_FI_CUDA_DRIVER_VERSION
 * @param[in] gpuId GPU ID to query
 * @return Pair of (major, minor) versions on success, or the recorder error on failure.
 *         The minor version is the human-readable value (e.g., 3 for CUDA 12.3), not scaled by 10.
 */
std::expected<std::pair<unsigned int, unsigned int>, dcgmReturn_t> GetCudaDriverVersions(DcgmRecorderBase &dcgmRecorder,
                                                                                         unsigned int gpuId);

/********************************************************************/
/**
 * Sets the CUDA driver versions from a DCGM field value.
 *
 * On success, writes the parsed versions. On failure, writes the default versions
 * and returns the recorder error.
 *
 * @param[in] dcgmRecorder Recorder used to read @c DCGM_FI_CUDA_DRIVER_VERSION
 * @param[in] gpuId GPU ID to query
 * @param[in] defaultMajorVersion Default major version to use if query fails
 * @param[in] defaultMinorVersion Default minor version to use if query fails
 * @param[out] cudaDriverMajorVersion The major version of the CUDA driver
 * @param[out] cudaDriverMinorVersion The minor version of the CUDA driver
 * @return
 *         - `DCGM_ST_OK` if the versions were read
 *         - the recorder error if the field read failed
 */
dcgmReturn_t SetCudaDriverVersions(DcgmRecorderBase &dcgmRecorder,
                                   unsigned int gpuId,
                                   unsigned int defaultMajorVersion,
                                   unsigned int defaultMinorVersion,
                                   unsigned int &cudaDriverMajorVersion,
                                   unsigned int &cudaDriverMinorVersion);

/********************************************************************/
/**
 * Sets the CUDA driver major version from a DCGM field value.
 *
 * On success, writes the parsed major version. On failure, writes
 * @p defaultMajorVersion and returns the recorder error.
 *
 * @param[in] dcgmRecorder Recorder used to read @c DCGM_FI_CUDA_DRIVER_VERSION
 * @param[in] gpuId GPU ID to query
 * @param[in] defaultMajorVersion Default major version to use if query fails
 * @param[out] cudaDriverMajorVersion The major version of the CUDA driver
 * @return
 *         - `DCGM_ST_OK` if the version was read
 *         - the recorder error if the field read failed
 */
dcgmReturn_t SetCudaDriverMajorVersion(DcgmRecorderBase &dcgmRecorder,
                                       unsigned int gpuId,
                                       unsigned int defaultMajorVersion,
                                       unsigned int &cudaDriverMajorVersion);

/********************************************************************/
std::expected<std::string, dcgmReturn_t> FindExecutable(std::string_view executableName,
                                                        unsigned int cudaDriverMajorVersion,
                                                        bool useUpdatedPath,
                                                        std::string &executableDir);

/********************************************************************/
/**
 * Get default search paths
 *
 * @param cudaDriverMajorVersion CUDA driver major version
 * @param useUpdatedPath Whether to use updated path
 * @return std::vector<std::string> Default search paths
 */
std::vector<std::string> GetDefaultSearchPaths(unsigned int cudaDriverMajorVersion, bool useUpdatedPath);

namespace DcgmNs::Nvvs
{
/** Validate the common pointer requirements of the RunTest plugin entry point.
 *
 * @param[in] testName Test name, which must not be null.
 * @param[in] numParameters Number of entries in testParameters.
 * @param[in] testParameters Parameter array, which may be null only when numParameters is zero.
 * @param[in] entityInfo Entity list, which must not be null.
 * @param[in] userData Plugin instance, which must not be null.
 * @return DCGM_ST_OK when the pointer requirements hold, or DCGM_ST_BADPARAM otherwise.
 * @note Pointers are not dereferenced. Plugin-specific validation remains the caller's responsibility.
 * @note Internal linkage keeps diagnostics in the calling plugin's locally initialized logger.
 */
[[nodiscard, maybe_unused]] static dcgmReturn_t ValidateRunTestParameters(
    char const *testName,
    unsigned int numParameters,
    dcgmDiagPluginTestParameter_t const *testParameters,
    dcgmDiagPluginEntityList_v1 const *entityInfo,
    void const *userData)
{
    if (testName == nullptr || entityInfo == nullptr || userData == nullptr
        || (numParameters != 0 && testParameters == nullptr))
    {
        log_error("The RunTest function was called with invalid parameters: {}{}{}{}",
                  (testName == nullptr ? "[testName is null]" : ""),
                  (entityInfo == nullptr ? "[entityInfo is null]" : ""),
                  (userData == nullptr ? "[userData is null]" : ""),
                  (numParameters != 0 && testParameters == nullptr ? "[testParameters is null]" : ""));
        return DCGM_ST_BADPARAM;
    }
    return DCGM_ST_OK;
}
} // namespace DcgmNs::Nvvs

/********************************************************************/
/*
 * Initializes the plugin to be able to write logs to the NVVS log file.
 * This is a macro that allows each plugin to initialize its own locally visible instance of the logger singleton.
 * If this were a function, each plugin would initialize the logger in the common plugin address space.
 * However, when actual log_* functions are called, the logger from the local plugin address space would be used.
 */
#define InitializeLoggingCallbacks(severity, callback, pluginName) \
    do                                                             \
    {                                                              \
        InitLogToHostengine(severity);                             \
        LoggingSetHostEngineCallback(callback);                    \
        LoggingSetHostEngineComponentName(pluginName);             \
    } while (0)

#endif // _NVVS_NVVS_Plugin_common_H_

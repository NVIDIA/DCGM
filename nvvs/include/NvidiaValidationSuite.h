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
/*
 * Defines the class structure for the highest level
 * object in the Nvidia Validation Suite.
 *
 * Add other docs in here as methods get defined
 *
 */

#pragma once

#include "Allowlist.h"
#include "ConfigFileParser_v2.h"
#include "DcgmHandle.h"
#include "DcgmSystem.h"
#include "Gpu.h"
#include "NvvsCommon.h"
#include "ParameterValidator.h"
#include "Test.h"
#include "TestFramework.h"
#include "TestParameters.h"

#include <DcgmErrorThresholds.hpp>
#include <DcgmOpsAnyRef.hpp>
#include <HangDetect.h>
#include <HangDetectMonitor.h>
#include <array>
#include <memory>
#include <string>
#include <vector>

#define MIN_MAJOR_VERSION 346
#define MAX_MAJOR_VERSION 2000

namespace DcgmNs::Nvvs
{
class NvidiaValidationSuite
{
public:
    // ctor/dtor
    NvidiaValidationSuite(NvvsCommon &nvvsCommon, DcgmHandle dcgmHandle, DcgmSystem dcgmSystem);
    ~NvidiaValidationSuite();

    /*
     * This method does all of the work: processing the command line, loading the config file,
     * loading the plugins, and running the plugins
     *
     * @return         "" on success
     *                 an error string on failure
     */
    std::string Go(int argc, char *argv[]);

    /*
     * Add the list of GPUs for the test to NvvsCommon
     * @param gpuIndices[in/out] - a set of GPU indicies to use for this run, this is populated if passed in empty
     * @param visibleGpus[in]    - the GPUs visible to NVVS
     * @return an error string if an error occurred, or an empty string on success
     **/
    std::string BuildCommonGpusList(std::vector<unsigned int> &gpuIndices, const std::vector<Gpu *> &visibleGpus);

    /**
     * Determines whether or not a GPU is included in this run of the diagnostic.
     *
     * @param gpuIndex[in]   - the index of the GPU in question
     * @param gpuIndices[in] - a set of the user-specified indices for this run. If this is empty, then the GPU is
     *                         always included.
     * @return true if the GPU is to be included, false otherwise.
     **/
    bool IsGpuIncluded(unsigned int gpuIndex, std::vector<unsigned int> &gpuIndices) const;

    /**
     * Builds a CUDA_VISIBLE_DEVICES string from GPU indices and UUIDs.
     * This is a pure helper function extracted for testability.
     *
     * Static because it's a pure function that only depends on its parameters,
     * not on object state. This makes it easier to test and signals the function's
     * independence from instance state.
     *
     * @param[in] gpuIndices: The DCGM GPU indices being tested
     * @param[in] gpuVect: Vector of GPU objects to look up UUIDs
     * @param[in] uuidGetter: Function to extract UUID from Gpu pointer (for testing)
     *
     * @returns: CUDA_VISIBLE_DEVICES string (comma-separated UUIDs), or empty string if no valid GPUs found
     */
    static std::string BuildCudaVisibleDevicesString(
        std::vector<unsigned int> const &gpuIndices,
        std::vector<Gpu *> const &gpuVect,
        std::function<std::string(Gpu *)> uuidGetter = [](Gpu *g) { return g->getDeviceGpuUuid(); });

    /** Threshold names the nvvs tests need; LoadErrorThresholds fails when one is missing. */
    static constexpr std::array c_requiredThresholds { DcgmNs::ErrorThresholds::c_volatileDbe,
                                                       DcgmNs::ErrorThresholds::c_pendingPageRetirements,
                                                       DcgmNs::ErrorThresholds::c_maxRetiredPages,
                                                       DcgmNs::ErrorThresholds::c_rowRemapFailure,
                                                       DcgmNs::ErrorThresholds::c_maxRowRemapUncorrectable,
                                                       DcgmNs::ErrorThresholds::c_faultyMemory,
                                                       DcgmNs::ErrorThresholds::c_inforomValid,
                                                       DcgmNs::ErrorThresholds::c_thermalViolation,
                                                       DcgmNs::ErrorThresholds::c_nvSwitchFatalError,
                                                       DcgmNs::ErrorThresholds::c_nvSwitchNonFatalError,
                                                       DcgmNs::ErrorThresholds::c_sramThresholdExceeded,
                                                       DcgmNs::ErrorThresholds::c_pendingRowRemap,
                                                       DcgmNs::ErrorThresholds::c_uncorrectableRowRemap,
                                                       DcgmNs::ErrorThresholds::c_eccMode,
                                                       DcgmNs::ErrorThresholds::c_nvLinkRecoveryError,
                                                       DcgmNs::ErrorThresholds::c_nvLinkRxSymbolError };


    // not private so they can be called in tests
protected:
    // methods
    void processCommandLine(int argc, char *argv[]);
    void EnumerateAllVisibleGpus();
    void enumerateAllVisibleTests();
    void ValidateSubtestParameters();
    void DistributeTests(std::vector<std::unique_ptr<EntitySet>> &entitySets);
    void banner();
    void CheckDriverVersion();
    std::vector<Gpu *> decipherProperties(GpuSet *set);
    std::vector<Test *>::iterator FindTestName(std::string testName);
    bool FillTestVectors(suiteNames_enum suite, Test::testClasses_enum testClass, EntitySet *set);
    void overrideParameters(TestParameters *tp, const std::string &lowerCaseTestName);
    bool HasGenericSupport(const std::string &gpuBrand, uint64_t gpuArch);
    void InitializeAndCheckGpuObjs(GpuSet *set);
    void InitializeParameters(const std::string &parms, const ParameterValidator &pv);
    void ThrowTestNotFoundExecption() const;

    /**
     * Sets CUDA_VISIBLE_DEVICES environment variable to only the GPUs being tested.
     * This ensures CUDA device indices map correctly to the GPUs we're testing.
     *
     * @param[in] gpuIndices: The DCGM GPU indices being tested
     */
    void SetCudaVisibleDevicesForTesting(std::vector<unsigned int> const &gpuIndices);

    /**
     * Load the DCGM error-threshold YAML file and check its checksum against the passed one.
     *
     * If no checksum is passed, the comparison is skipped, assuming nvvs was started standalone.
     *
     * @throws std::runtime_error when the file cannot be loaded, or when its
     *         checksum differs from the passed one.
     */
    void LoadErrorThresholds();

    // vars
    bool logInit;
    NvvsCommon &m_nvvsCommon;  //!< NVVS common state
    DcgmNs::DcgmOps m_dcgmOps; //!< DCGM API interface.
    DcgmHandle m_dcgmHandle;   //!< DCGM connection handle.
    DcgmSystem m_dcgmSystem;   //!< DCGM system interface.
    std::vector<Gpu *> m_gpuVect;
    std::vector<Test *> testVect;
    std::vector<TestParameters *> tpVect;
    std::unique_ptr<Allowlist> m_allowlist;
    FrameworkConfig fwcfg;
    std::unique_ptr<HangDetectMonitor> m_monitor;
    std::unique_ptr<HangDetect> m_detector;

    // classes
    ConfigFileParser_v2 *parser;
    TestFramework *m_tf;

    // parsing variables
    std::string configFile;
    std::string debugFile;
    std::string debugLogLevel;
    std::string hwDiagLogFile;
    std::string m_errorThresholdsChecksum;

    bool listTests;
    bool listGpus;
    ParameterValidator m_pv;

    static unsigned int constexpr DEFAULT_HANG_DETECT_CHECK_INTERVAL { 60 };
    static unsigned int constexpr DEFAULT_HANG_DETECT_EXPIRY_SEC { 600 };
};
} // namespace DcgmNs::Nvvs

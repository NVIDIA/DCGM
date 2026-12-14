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
#ifndef _NVVS_NVVS_Software_H_
#define _NVVS_NVVS_Software_H_

#include "Gpu.h"
#include "Plugin.h"
#include "PluginInterface.h"
#include "PluginStrings.h"
#include "TestParameters.h"
#include <DcgmOpsAnyRef.hpp>
#include <DcgmRecorder.h>
#include <DcgmSystem.h>
#include <NvvsStructs.h>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

class Software : public Plugin
{
public:
    /**
     * Creates the software checks plugin.
     *
     * @param[in] handle DCGM connection handle.
     * @param[in] dcgmOps Non-owned DCGM API interface.
     * @param[in] nvvsCommon Non-owned NVVS runtime configuration.
     * @param[in] dcgmSystem Non-owned DCGM system interface.
     */
    Software(dcgmHandle_t handle, DcgmNs::DcgmOpsAnyRef dcgmOps, NvvsCommon &nvvsCommon, DcgmSystemBase &dcgmSystem);
    ~Software()
    {}

    void Go(std::string const &testName,
            dcgmDiagPluginEntityList_v1 const *entityInfo,
            unsigned int numParameters,
            const dcgmDiagPluginTestParameter_t *testParameters) override;
    void setArgs(std::string args)
    {
        myArgs = args;
    }

    /*
     * Returns true if we should count the specified entry in /dev as an nvidia device.
     *
     * @param entryName - the name of the entry we're evaluating.
     * @return true if the entry follows the pattern nvidia[0-9]+, false otherwise
     */
    bool CountDevEntry(const std::string &entryName);

    std::string GetSoftwareTestName() const;
    std::string GetSoftwareTestCategory() const;

protected:
    enum libraryCheck_t
    {
        CHECK_NVML,   // NVML library
        CHECK_CUDA,   // CUDA library (installed as part of driver)
        CHECK_CUDATK, // CUDA toolkit libraries (blas, fft, etc.)
    };

    // variables
    std::string myArgs;
    std::string m_subtestName;
    TestParameters tp;
    DcgmRecorder m_dcgmRecorder;
    NvvsCommon &m_nvvsCommon;     // NVVS runtime configuration.
    DcgmSystemBase &m_dcgmSystem; // DCGM system interface.
    dcgmHandle_t m_handle;
    std::unique_ptr<dcgmDiagPluginEntityList_v1> m_entityInfo;

    // methods
    void addError(DcgmError &d);
    bool checkPermissions(bool checkFileCreation, bool skipDevTest);
    bool checkLibraries(libraryCheck_t libs);
    bool checkDenylist();
    int checkDriverPathDenylist(std::string, std::vector<std::string> const &);
    int checkPersistenceMode(dcgmDiagPluginEntityList_v1 const &entityList);
    int checkForSramThreshold();
    int checkForGraphicsProcesses();
    int checkForBadEnvVaribles();
    int checkPageRetirement();
    int checkRowRemapping();
    int checkUnrepairableMemory();
    int checkInforom();
    void checkFabricManager();
    void checkGpuRecoveryState();
    void LogAndSetFMError(unsigned int gpuId, dcgmFabricManagerStatus_t status);
    void setSubtestName(std::string const &name);

    // virtual methods
    virtual std::string GetDeviceDirectory() const
    {
        static std::string const deviceDir = "/dev";
        return deviceDir;
    }

    /**
     * Attempts to locate and load the specified library.
     *
     * @param[in]  library  Name of the library to find.
     * @param[out] error    Populated with an error message on failure.
     * @return true if the library was found, false otherwise.
     */
    virtual bool findLib(std::string library, std::string &error);
};

std::vector<dcgmDiagPluginParameterInfo_t> GetSwParameterInfo();

#endif // _NVVS_NVVS_Software_H_

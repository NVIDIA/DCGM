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

#pragma once

#include "DcgmCoreProxyBase.h"
#include "MnDiagMpiRunnerBase.h"
#include <MnDiagSkuConfig.h>
#include <dcgm_multinode_internal.h>
#include <sys/types.h>
/**
 * @brief Base class for creating MnDiagMpiRunner instances
 */
class MnDiagMpiRunnerFactoryBase
{
public:
    virtual ~MnDiagMpiRunnerFactoryBase() = default;

    /**
     * Create a new MnDiagMpiRunner instance for the given test type
     *
     * @param[in] coreProxy    Core proxy for GPU queries
     * @param[in] testType     The test to run; determines which concrete runner is created
     * @param[in] effectiveUid Effective UID of the caller
     * @param[in] ubergemmBin  GEMM binary to run for the `mnubergemm` test type; ignored for other test types
     * @return Owning pointer to the runner, or nullptr if the test type is unknown
     */
    virtual std::unique_ptr<MnDiagMpiRunnerBase> CreateMpiRunner(DcgmCoreProxyBase &coreProxy,
                                                                 dcgmMultinodeTestType_t testType,
                                                                 uid_t effectiveUid,
                                                                 DcgmNs::MnDiag::MnDiagUbergemmBin ubergemmBin) = 0;
};

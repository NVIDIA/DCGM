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

#include "MnDiagMpiMnubergemmRunner.h"
#include "MnDiagMpiNvbandwidthRunner.h"
#include "MnDiagMpiNvloomRunner.h"
#include "MnDiagMpiRunnerAdapter.h"
#include "MnDiagMpiRunnerFactoryBase.h"
#include "MnDiagMpiUbergemm2Runner.h"

#include <DcgmLogging.h>

/**
 * @brief Factory that instantiates the correct MnDiagMpiRunner subclass for a given test type.
 *        Add a new case here when introducing a new MPI test type.
 *
 * For `mnubergemm`, the caller passes the GEMM binary selected by the local SKU's
 * `mndiag.ubergemm_bin` entry in diag-skus.yaml, and the factory creates:
 * - `MnDiagUbergemmBin::Ubergemm2`: `MnDiagMpiUbergemm2Runner`
 * - `MnDiagUbergemmBin::Mnubergemm` (default): `MnDiagMpiMnubergemmRunner`
 */
class MnDiagMpiRunnerFactory : public MnDiagMpiRunnerFactoryBase
{
public:
    /**
     * Create a MnDiagMpiRunnerAdapter wrapping the runner for the requested test type.
     *
     * @param[in] coreProxy    Reference to the DCGM core proxy for GPU interactions.
     * @param[in] testType     The multinode test type to create a runner for.
     * @param[in] effectiveUid Effective UID of the caller.
     * @param[in] ubergemmBin  GEMM binary to run for the `mnubergemm` test type; ignored for other test types.
     *
     * @return Owning pointer to the adapter for known test types, or nullptr if testType is unrecognized.
     */
    [[nodiscard]] std::unique_ptr<MnDiagMpiRunnerBase> CreateMpiRunner(
        DcgmCoreProxyBase &coreProxy,
        dcgmMultinodeTestType_t testType,
        uid_t effectiveUid,
        DcgmNs::MnDiag::MnDiagUbergemmBin ubergemmBin) override
    {
        switch (testType)
        {
            case dcgmMultinodeTestType_t::mnubergemm:
                return CreateMnubergemmRunner(coreProxy, effectiveUid, ubergemmBin);
            case dcgmMultinodeTestType_t::nvloom:
                return std::make_unique<MnDiagMpiRunnerAdapter>(
                    std::make_unique<MnDiagMpiNvloomRunner>(coreProxy, effectiveUid));
            case dcgmMultinodeTestType_t::mnnvbandwidth:
                return std::make_unique<MnDiagMpiRunnerAdapter>(
                    std::make_unique<MnDiagMpiNvbandwidthRunner>(coreProxy, effectiveUid));
            default:
                return nullptr;
        }
    }

private:
    /**
     * Create the mnubergemm runner variant for the selected GEMM binary.
     *
     * @param[in] coreProxy    Reference to the DCGM core proxy for GPU interactions.
     * @param[in] effectiveUid Effective UID of the caller.
     * @param[in] ubergemmBin  GEMM binary selected by the SKU's diag-skus.yaml entry.
     * @return `MnDiagMpiUbergemm2Runner` for `MnDiagUbergemmBin::Ubergemm2`,
     *         `MnDiagMpiMnubergemmRunner` otherwise.
     */
    [[nodiscard]] std::unique_ptr<MnDiagMpiRunnerBase> CreateMnubergemmRunner(
        DcgmCoreProxyBase &coreProxy,
        uid_t effectiveUid,
        DcgmNs::MnDiag::MnDiagUbergemmBin ubergemmBin)
    {
        switch (ubergemmBin)
        {
            case DcgmNs::MnDiag::MnDiagUbergemmBin::Ubergemm2:
                log_info("Selecting ubergemm2 runner for SKU per diag-skus.yaml ubergemm_bin");
                return std::make_unique<MnDiagMpiRunnerAdapter>(
                    std::make_unique<MnDiagMpiUbergemm2Runner>(coreProxy, effectiveUid));
            case DcgmNs::MnDiag::MnDiagUbergemmBin::Mnubergemm:
                break;
        }

        log_info("Selecting mnubergemm runner for SKU per diag-skus.yaml ubergemm_bin");
        return std::make_unique<MnDiagMpiRunnerAdapter>(
            std::make_unique<MnDiagMpiMnubergemmRunner>(coreProxy, effectiveUid));
    }
};

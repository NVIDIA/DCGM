/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "PluginStrings.h"

#include <string>
#include <unordered_set>

namespace DcgmNs::Nvvs
{

/**
 * Returns the set of NVVS plugin names recognized by the Allowlist parser.
 *
 * When adding a new *_PLUGIN_NAME constant to PluginStrings.h, add the
 * corresponding entry here.
 */
inline std::unordered_set<std::string> const &KnownPluginNames()
{
    static std::unordered_set<std::string> const names = {
        SW_PLUGIN_NAME,
        PCIE_PLUGIN_NAME,
        TP_PLUGIN_NAME,
        TS_PLUGIN_NAME,
        MEMORY_PLUGIN_NAME,
        MEMTEST_PLUGIN_NAME,
        SMSTRESS_PLUGIN_NAME,
        DIAGNOSTIC_PLUGIN_NAME,
        CTXCREATE_PLUGIN_NAME,
        MEMBW_PLUGIN_NAME,
        PULSE_TEST_PLUGIN_NAME,
        EUD_PLUGIN_NAME,
        NVBANDWIDTH_PLUGIN_NAME,
        NCCL_TESTS_PLUGIN_NAME,
        RIST_PLUGIN_NAME,
        CPU_SDC_PLUGIN_NAME,
        HARDWARE_PLUGIN_INTERNAL_NAME,
    };
    return names;
}

/**
 * Returns the set of non-NVVS subsystem keys that may appear under a SKU
 * entry in diag-skus.yaml. These keys are intentionally skipped by
 * Allowlist::FillMap() and are owned by other subsystems (e.g. mndiag).
 *
 * When a new subsystem adds keys to diag-skus.yaml, add them here.
 */
inline std::unordered_set<std::string> const &KnownNonNvvsSkuKeys()
{
    static std::unordered_set<std::string> const names = {
        "mndiag",
    };
    return names;
}

} // namespace DcgmNs::Nvvs

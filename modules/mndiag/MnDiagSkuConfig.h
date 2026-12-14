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

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace DcgmNs::MnDiag
{

/**
 * GEMM binary used by the mnubergemm test type, selected by the
 * mndiag.ubergemm_bin field of a SKU in diag-skus.yaml.
 */
enum class MnDiagUbergemmBin
{
    Mnubergemm, //!< Legacy mnubergemm binary (default when ubergemm_bin is absent).
    Ubergemm2,  //!< ubergemm2 binary.
};

/**
 * Per-SKU mndiag settings read from the mndiag section of diag-skus.yaml.
 */
struct MnDiagSkuSettings
{
    MnDiagUbergemmBin ubergemmBin = MnDiagUbergemmBin::Mnubergemm; //!< Binary for the mnubergemm test type.

    bool operator==(MnDiagSkuSettings const &) const = default;
};

/**
 * Parses diag-skus YAML content and returns the settings of each SKU where
 * mndiag.is_allowed is true.
 *
 * A SKU whose mndiag.ubergemm_bin is present but is not @c mnubergemm or
 * @c ubergemm2 is treated as malformed and skipped.
 *
 * @param[in] yamlContent The YAML string to parse.
 * @return Map from lowercase SKU ID to its settings for SKUs that have
 *         mndiag enabled on success, including an empty map when no SKUs
 *         are enabled. Returns @c std::nullopt when the YAML cannot be
 *         parsed or has no @c skus sequence.
 */
[[nodiscard]] std::optional<std::unordered_map<std::string, MnDiagSkuSettings>> ParseMnDiagAllowedSkus(
    std::string_view yamlContent);

/**
 * Loads mndiag-allowed SKUs and their settings from the installed
 * diag-skus.yaml file, falling back to the baked-in YAML if the file is not
 * available.
 *
 * @return Map from lowercase SKU ID to its settings for SKUs that have
 *         mndiag enabled.
 */
[[nodiscard]] std::unordered_map<std::string, MnDiagSkuSettings> LoadMnDiagAllowedSkus();

} // namespace DcgmNs::MnDiag

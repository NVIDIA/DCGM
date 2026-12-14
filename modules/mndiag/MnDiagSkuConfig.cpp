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

#include "MnDiagSkuConfig.h"

#include "MnDiagFallbackSkuConfig.h"
#include <DcgmLogging.h>

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace DcgmNs::MnDiag
{

namespace
{

    constexpr char c_configFileName[] = "diag-skus.yaml";

    // Production: <prefix>/libexec/<pkg>/module.so  → <prefix>/share/<pkg>/diag-skus.yaml
    // Tests:      <root>/apps/<arch>/module.so      → <root>/share/nvvs/diag-skus.yaml
    std::vector<std::filesystem::path> GetPackageYamlCandidates()
    {
        Dl_info info {};
        if (dladdr(reinterpret_cast<void const *>(&ParseMnDiagAllowedSkus), &info) == 0 || info.dli_fname == nullptr)
        {
            return {};
        }

        auto const modulePath = std::filesystem::path { info.dli_fname };
        auto const moduleDir  = modulePath.parent_path();
        auto const prefix     = moduleDir.parent_path().parent_path();

        return {
            prefix / "share" / moduleDir.filename() / c_configFileName,
            prefix / "share" / "nvvs" / c_configFileName,
        };
    }

} // namespace

std::optional<std::unordered_map<std::string, MnDiagSkuSettings>> ParseMnDiagAllowedSkus(std::string_view yamlContent)
{
    YAML::Node root;
    try
    {
        root = YAML::Load(std::string(yamlContent));
    }
    catch (YAML::Exception const &e)
    {
        log_error("Failed to parse diag-skus YAML: {}", e.what());
        return std::nullopt;
    }

    if (!root["skus"] || !root["skus"].IsSequence())
    {
        log_warning("diag-skus YAML has no 'skus' sequence");
        return std::nullopt;
    }

    std::unordered_map<std::string, MnDiagSkuSettings> result;

    for (auto const &sku : root["skus"])
    {
        try
        {
            if (!sku["id"])
            {
                continue;
            }

            auto const &mndiagNode = sku["mndiag"];
            if (!mndiagNode || !mndiagNode["is_allowed"])
            {
                continue;
            }

            if (!mndiagNode["is_allowed"].as<bool>())
            {
                continue;
            }

            auto id = sku["id"].as<std::string>();
            std::ranges::transform(id, id.begin(), ::tolower);

            MnDiagSkuSettings settings;
            if (auto const &binNode = mndiagNode["ubergemm_bin"]; binNode)
            {
                auto const bin = binNode.as<std::string>();
                if (bin == "ubergemm2")
                {
                    settings.ubergemmBin = MnDiagUbergemmBin::Ubergemm2;
                }
                else if (bin != "mnubergemm")
                {
                    log_warning(
                        "Skipping malformed SKU entry {} in diag-skus YAML: unknown ubergemm_bin '{}'", id, bin);
                    continue;
                }
            }

            result.emplace(std::move(id), settings);
        }
        catch (YAML::Exception const &e)
        {
            log_warning("Skipping malformed SKU entry in diag-skus YAML: {}", e.what());
        }
    }

    return result;
}

std::unordered_map<std::string, MnDiagSkuSettings> LoadMnDiagAllowedSkus()
{
    for (auto const &yamlPath : GetPackageYamlCandidates())
    {
        try
        {
            std::ifstream file(yamlPath);
            if (!file.is_open())
            {
                log_debug("Candidate path not found: {}", yamlPath.string());
                continue;
            }

            std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            log_info("Loading mndiag SKU config from {}", yamlPath.string());
            auto skus = ParseMnDiagAllowedSkus(contents);
            if (skus.has_value())
            {
                return std::move(*skus);
            }
            log_warning("Failed to parse {}; falling back to baked-in config", yamlPath.string());
        }
        catch (std::exception const &e)
        {
            log_warning("Could not read {}: {}; falling back to baked-in config", yamlPath.string(), e.what());
        }
    }

    auto fallback = ParseMnDiagAllowedSkus(c_mndiagFallbackSkuYaml);
    return fallback.value_or(std::unordered_map<std::string, MnDiagSkuSettings> {});
}

} // namespace DcgmNs::MnDiag

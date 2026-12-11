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

#include "DcgmLogging.h"

#include <Defer.hpp>

#include <dcgm_fields.h>

#include <MurmurHash3.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace DcgmNs::ErrorThresholds
{
namespace detail
{

    template <typename Deps>
    template <typename T, std::size_t N>
    std::optional<T> Loader<Deps>::LookupKeyword(std::string_view key, ThresholdKeywordTable<T, N> const &table)
    {
        auto const it = std::ranges::find_if(table, [&](auto const &pair) { return pair.first == key; });
        if (it == table.end())
        {
            return std::nullopt;
        }
        return it->second;
    }

    template <typename Deps>
    template <typename T>
    dcgmReturn_t Loader<Deps>::ReadYamlValue(YAML::Node const &node,
                                             std::string_view key,
                                             std::string_view context,
                                             T &out)
    {
        try
        {
            out = node.as<T>();
            return DCGM_ST_OK;
        }
        catch (YAML::Exception const &e)
        {
            log_error("{} has an invalid type for {}: {}", context, key, e.what());
            return DCGM_ST_BADPARAM;
        }
        catch (std::exception const &e)
        {
            log_error("{}: unexpected error while reading {}: {}", context, key, e.what());
            return DCGM_ST_GENERIC_ERROR;
        }
    }

    template <typename Deps>
    dcgmReturn_t Loader<Deps>::ParseThresholdEntry(YAML::Node const &nameNode,
                                                   YAML::Node const &entryNode,
                                                   std::size_t entryIndex,
                                                   Threshold &threshold)
    {
        auto const entryContext = fmt::format("Threshold entry #{} (line {})", entryIndex, nameNode.Mark().line + 1);

        // Structural validation: required keys are present with the expected node kinds.
        if (!entryNode.IsMap())
        {
            log_error("{} is not a set of key-value pairs.", entryContext);
            return DCGM_ST_BADPARAM;
        }

        auto const metadataNode = entryNode[c_yamlKeyMetadata];
        if (!metadataNode)
        {
            log_error("{} is missing required key {}.", entryContext, c_yamlKeyMetadata);
            return DCGM_ST_BADPARAM;
        }
        if (!metadataNode.IsMap())
        {
            log_error("{}'s {} key is not a set of key-value pairs.", entryContext, c_yamlKeyMetadata);
            return DCGM_ST_BADPARAM;
        }

        auto const systemNode   = metadataNode[c_yamlKeySystem];
        auto const severityNode = metadataNode[c_yamlKeySeverity];
        if (auto const missingMetaKey = !systemNode     ? c_yamlKeySystem
                                        : !severityNode ? c_yamlKeySeverity
                                                        : std::string_view {};
            !missingMetaKey.empty())
        {
            log_error("{}'s {} is missing required key {}.", entryContext, c_yamlKeyMetadata, missingMetaKey);
            return DCGM_ST_BADPARAM;
        }

        // Besides metadata, the entry holds exactly one key: the comparison.
        auto const comparisonItem = std::find_if(entryNode.begin(), entryNode.end(), [](auto const &entryItem) {
            return entryItem.first.IsScalar() && entryItem.first.Scalar() != c_yamlKeyMetadata;
        });
        if (entryNode.size() != 2 || comparisonItem == entryNode.end())
        {
            log_error("{} must have exactly one comparison key besides {}.", entryContext, c_yamlKeyMetadata);
            return DCGM_ST_BADPARAM;
        }

        auto const comparisonName      = comparisonItem->first.Scalar();
        YAML::Node const conditionNode = comparisonItem->second;
        auto const comparison          = LookupKeyword(std::string_view { comparisonName }, c_thresholdComparisons);
        if (!comparison)
        {
            log_error("{} has an unknown comparison: '{}'", entryContext, comparisonName);
            return DCGM_ST_BADPARAM;
        }
        if (!conditionNode.IsMap())
        {
            log_error("{}'s {} key is not a set of key-value pairs.", entryContext, comparisonName);
            return DCGM_ST_BADPARAM;
        }

        auto const fieldsKey  = ComparesFieldList(*comparison) ? c_yamlKeyFieldIds : c_yamlKeyFieldId;
        auto const valueNode  = conditionNode[c_yamlKeyValue];
        auto const fieldsNode = conditionNode[fieldsKey];
        if (auto const missingKey = !valueNode    ? c_yamlKeyValue
                                    : !fieldsNode ? fieldsKey
                                                  : std::string_view {};
            !missingKey.empty())
        {
            log_error("{}'s {} is missing required key {}.", entryContext, comparisonName, missingKey);
            return DCGM_ST_BADPARAM;
        }

        // A multi-field comparison takes a list of at least two fields. A single-field comparison's
        // field_id is checked when it is read as a string below.
        if (ComparesFieldList(*comparison) && (!fieldsNode.IsSequence() || fieldsNode.size() < 2))
        {
            log_error(
                "{}'s {} key {} must list at least two field identifiers.", entryContext, comparisonName, fieldsKey);
            return DCGM_ST_BADPARAM;
        }

        // Extraction: read the name and each key into the Threshold and validate them.

        // Name: the key the entry sits under in common_thresholds.
        if (!nameNode.IsScalar() || nameNode.Scalar().empty())
        {
            log_error("{} is not keyed by a threshold name.", entryContext);
            return DCGM_ST_BADPARAM;
        }
        threshold.name = nameNode.Scalar();

        auto const namedContext = fmt::format(
            "Threshold entry #{} (line {}, name='{}')", entryIndex, nameNode.Mark().line + 1, threshold.name);

        // Value: a finite number from the comparison block.
        if (auto const status = ReadYamlValue(valueNode, c_yamlKeyValue, namedContext, threshold.value);
            status != DCGM_ST_OK)
        {
            return status;
        }
        if (!std::isfinite(threshold.value))
        {
            log_error("{} has a non-finite {}: {}", namedContext, c_yamlKeyValue, threshold.value);
            return DCGM_ST_BADPARAM;
        }

        // Field identifiers: field_id, or each element of field_ids; each must be a known DCGM_FI_* name,
        // listed once.
        std::vector<YAML::Node> fieldNodes;
        if (ComparesFieldList(*comparison))
        {
            for (YAML::Node const &fieldNode : fieldsNode)
            {
                fieldNodes.push_back(fieldNode);
            }
        }
        else
        {
            fieldNodes.push_back(fieldsNode);
        }

        std::vector<std::string> fieldNames;
        fieldNames.reserve(fieldNodes.size());
        threshold.fieldIds.clear();
        threshold.fieldIds.reserve(fieldNodes.size());
        for (auto const &fieldNode : fieldNodes)
        {
            std::string fieldName;
            if (auto const status = ReadYamlValue(fieldNode, fieldsKey, namedContext, fieldName); status != DCGM_ST_OK)
            {
                return status;
            }
            auto const fieldId = LookupKeyword(std::string_view { fieldName }, c_thresholdFieldIds);
            if (!fieldId)
            {
                log_error("{} references an unknown field identifier: '{}'", namedContext, fieldName);
                return DCGM_ST_BADPARAM;
            }
            if (std::ranges::find(threshold.fieldIds, *fieldId) != threshold.fieldIds.end())
            {
                log_error("{} lists field identifier '{}' more than once.", namedContext, fieldName);
                return DCGM_ST_BADPARAM;
            }
            threshold.fieldIds.push_back(*fieldId);
            fieldNames.push_back(std::move(fieldName));
        }

        // System and severity: keywords from metadata, mapped to their DCGM enumerators.
        std::string systemName;
        std::string severityName;
        if (auto const status = ReadYamlValue(systemNode, c_yamlKeySystem, namedContext, systemName);
            status != DCGM_ST_OK)
        {
            return status;
        }
        if (auto const status = ReadYamlValue(severityNode, c_yamlKeySeverity, namedContext, severityName);
            status != DCGM_ST_OK)
        {
            return status;
        }

        auto const system   = LookupKeyword(std::string_view { systemName }, c_thresholdSystems);
        auto const severity = LookupKeyword(std::string_view { severityName }, c_thresholdSeverities);

        if (auto const [unknownKey, unknownValue]
            = !system     ? std::pair { c_yamlKeySystem, std::string_view { systemName } }
              : !severity ? std::pair { c_yamlKeySeverity, std::string_view { severityName } }
                          : std::pair { std::string_view {}, std::string_view {} };
            !unknownKey.empty())
        {
            log_error("{} has an unknown value for key {}: '{}'", namedContext, unknownKey, unknownValue);
            return DCGM_ST_BADPARAM;
        }

        threshold.comparison = *comparison;
        threshold.system     = *system;
        threshold.severity   = *severity;
        log_info("Loaded threshold entry #{} (name='{}', comparison={}, {}={}, {}=[{}], {}={}, {}={}).",
                 entryIndex,
                 threshold.name,
                 comparisonName,
                 c_yamlKeyValue,
                 threshold.value,
                 fieldsKey,
                 fmt::join(fieldNames, ", "),
                 c_yamlKeySystem,
                 systemName,
                 c_yamlKeySeverity,
                 severityName);
        return DCGM_ST_OK;
    }

    template <typename Deps>
    dcgmReturn_t Loader<Deps>::ReadThresholdFile(std::string_view filePath, std::string &content)
    {
        std::filesystem::path const path { filePath };
        std::error_code ec;

        auto const status = std::filesystem::symlink_status(path, ec);
        if (ec == std::errc::no_such_file_or_directory)
        {
            log_error("DCGM error-threshold YAML file does not exist: '{}'", filePath);
            return DCGM_ST_FILE_IO_ERROR;
        }
        if (ec)
        {
            log_error("Failed to inspect DCGM error-threshold YAML file '{}': {}", filePath, ec.message());
            return DCGM_ST_FILE_IO_ERROR;
        }
        if (std::filesystem::is_symlink(status))
        {
            log_error("DCGM error-threshold YAML file must not be a symlink: '{}'", filePath);
            return DCGM_ST_FILE_IO_ERROR;
        }

        auto const fileSize = std::filesystem::file_size(path, ec);
        if (ec)
        {
            log_error(
                "Failed to determine the size of DCGM error-threshold YAML file '{}': {}", filePath, ec.message());
            return DCGM_ST_FILE_IO_ERROR;
        }
        if (fileSize > c_maxThresholdFileSize)
        {
            log_error("DCGM error-threshold YAML file '{}' is too large: {} byte(s), maximum is {}.",
                      filePath,
                      fileSize,
                      c_maxThresholdFileSize);
            return DCGM_ST_FILE_IO_ERROR;
        }

        // Read the whole file as bytes so the checksum covers exactly what is parsed.
        std::ifstream file { path, std::ios::binary };
        if (!file.is_open())
        {
            log_error("Failed to open DCGM error-threshold YAML file: '{}'", filePath);
            return DCGM_ST_FILE_IO_ERROR;
        }
        content.assign(std::istreambuf_iterator<char> { file }, std::istreambuf_iterator<char> {});
        if (file.bad())
        {
            log_error("Error while reading DCGM error-threshold YAML file: '{}'", filePath);
            return DCGM_ST_FILE_IO_ERROR;
        }
        log_debug("Read {} byte(s) from DCGM error-threshold YAML file: '{}'", content.size(), filePath);
        return DCGM_ST_OK;
    }

    template <typename Deps>
    dcgmReturn_t Loader<Deps>::ParseThresholdYaml(std::string const &content,
                                                  std::string_view filePath,
                                                  std::string &version,
                                                  YAML::Node &entriesNode)
    {
        YAML::Node rootNode;
        try
        {
            rootNode = YAML::Load(content);
        }
        catch (YAML::Exception const &e)
        {
            log_error("Failed to parse DCGM error-threshold YAML file '{}': {}", filePath, e.what());
            return DCGM_ST_BADPARAM;
        }
        catch (std::exception const &e)
        {
            log_error("Unexpected error while parsing DCGM error-threshold YAML file '{}': {}", filePath, e.what());
            return DCGM_ST_GENERIC_ERROR;
        }

        if (rootNode.IsNull())
        {
            log_error("DCGM error-threshold YAML file '{}' is empty.", filePath);
            return DCGM_ST_BADPARAM;
        }
        if (!rootNode.IsMap())
        {
            log_error("DCGM error-threshold YAML file '{}' top level is not a set of key-value pairs; "
                      "expected a mapping containing key {}.",
                      filePath,
                      c_yamlKeyCommonThresholds);
            return DCGM_ST_BADPARAM;
        }

        auto const fileContext = fmt::format("DCGM error-threshold YAML file '{}'", filePath);

        auto const specNode = rootNode[c_yamlKeySpec];
        if (!specNode)
        {
            log_error("{} is missing the key {}.", fileContext, c_yamlKeySpec);
            return DCGM_ST_BADPARAM;
        }
        std::string spec;
        if (auto const status = ReadYamlValue(specNode, c_yamlKeySpec, fileContext, spec); status != DCGM_ST_OK)
        {
            return status;
        }
        if (spec != c_thresholdFileSpec)
        {
            log_error(
                "{} declares {} '{}'; this DCGM reads '{}'.", fileContext, c_yamlKeySpec, spec, c_thresholdFileSpec);
            return DCGM_ST_BADPARAM;
        }

        auto const versionNode = rootNode[c_yamlKeyVersion];
        if (!versionNode)
        {
            log_error("{} is missing the key {}.", fileContext, c_yamlKeyVersion);
            return DCGM_ST_BADPARAM;
        }
        if (auto const status = ReadYamlValue(versionNode, c_yamlKeyVersion, fileContext, version);
            status != DCGM_ST_OK)
        {
            return status;
        }
        if (version.empty())
        {
            log_error("{} has an empty {}.", fileContext, c_yamlKeyVersion);
            return DCGM_ST_BADPARAM;
        }

        entriesNode = rootNode[c_yamlKeyCommonThresholds];
        if (!entriesNode)
        {
            log_error(
                "DCGM error-threshold YAML file '{}' is missing the key {}.", filePath, c_yamlKeyCommonThresholds);
            return DCGM_ST_BADPARAM;
        }
        if (!entriesNode.IsMap())
        {
            log_error("DCGM error-threshold YAML file '{}' key {} is not a mapping of threshold names to entries.",
                      filePath,
                      c_yamlKeyCommonThresholds);
            return DCGM_ST_BADPARAM;
        }
        return DCGM_ST_OK;
    }

    template <typename Deps>
    dcgmReturn_t Loader<Deps>::CollectThresholdEntries(YAML::Node const &entriesNode,
                                                       std::string_view filePath,
                                                       std::vector<Threshold> &thresholds,
                                                       std::map<std::string, std::size_t, std::less<>> &nameToIndex)
    {
        thresholds.reserve(entriesNode.size());
        std::size_t entryIndex = 0;
        for (auto const &entry : entriesNode)
        {
            Threshold threshold {};
            auto const parseStatus = ParseThresholdEntry(entry.first, entry.second, entryIndex, threshold);
            if (parseStatus != DCGM_ST_OK)
            {
                log_error("Aborting load of '{}' due to error in threshold entry #{}.", filePath, entryIndex);
                return parseStatus;
            }

            if (!nameToIndex.emplace(threshold.name, thresholds.size()).second)
            {
                log_error("DCGM error-threshold YAML file '{}' contains duplicate threshold name: '{}'",
                          filePath,
                          threshold.name);
                return DCGM_ST_BADPARAM;
            }
            thresholds.push_back(std::move(threshold));
            ++entryIndex;
        }
        return DCGM_ST_OK;
    }

    template <typename Deps>
    std::string Loader<Deps>::ComputeFileChecksum(std::string const &content)
    {
        std::array<std::uint64_t, 2> hash {};
        static_assert(sizeof(hash) == c_checksumBytes, "The size of the hash must match c_checksumBytes.");
        MurmurHash3_x64_128(content.data(), static_cast<int>(content.size()), c_thresholdChecksumSeed, hash.data());
        return fmt::format("{:016x}{:016x}", hash[0], hash[1]);
    }

    template <typename Deps>
    dcgmReturn_t Loader<Deps>::Load(std::string_view filePath)
    {
        log_debug("Loading DCGM error-threshold YAML file: '{}'", filePath);

        // Any failure below leaves no thresholds loaded.
        auto const clear = [this] {
            m_thresholds.clear();
            m_thresholdsByName.clear();
            m_checksum.clear();
        };
        clear();
        Defer resetOnFailure { [&] { clear(); } };

        std::string content;
        if (auto const status = ReadThresholdFile(filePath, content); status != DCGM_ST_OK)
        {
            return status;
        }

        std::string version;
        YAML::Node entriesNode;
        if (auto const status = ParseThresholdYaml(content, filePath, version, entriesNode); status != DCGM_ST_OK)
        {
            return status;
        }

        if (auto const status = CollectThresholdEntries(entriesNode, filePath, m_thresholds, m_thresholdsByName);
            status != DCGM_ST_OK)
        {
            return status;
        }

        m_checksum = ComputeFileChecksum(content);
        resetOnFailure.Disarm();
        log_info("Loaded {} threshold(s) from DCGM error-threshold YAML file '{}'; {}={}, {}={}, checksum={}.",
                 m_thresholds.size(),
                 filePath,
                 c_yamlKeyVersion,
                 version,
                 c_yamlKeySpec,
                 c_thresholdFileSpec,
                 m_checksum);
        return DCGM_ST_OK;
    }

    template <typename Deps>
    std::optional<Threshold> Loader<Deps>::GetThresholdByName(std::string_view name) const
    {
        auto const it = m_thresholdsByName.find(name);
        if (it == m_thresholdsByName.end())
        {
            log_debug("GetThresholdByName: '{}' not found (loaded={}).", name, m_thresholds.size());
            return std::nullopt;
        }
        return m_thresholds[it->second];
    }

    template <typename Deps>
    double Loader<Deps>::GetThresholdValueByName(std::string_view name) const
    {
        auto const threshold = GetThresholdByName(name);
        if (!threshold.has_value())
        {
            log_error("No '{}' threshold was loaded.", name);
            return 0.0;
        }
        return threshold->value;
    }

    template <typename Deps>
    std::vector<Threshold> Loader<Deps>::GetThresholdsForSystem(dcgmErrorCategory_t category) const
    {
        std::vector<Threshold> matches;
        std::ranges::copy_if(
            m_thresholds, std::back_inserter(matches), [&](Threshold const &t) { return t.system == category; });
        if (matches.empty())
        {
            log_debug("GetThresholdsForSystem: no thresholds matched category {} (loaded={}).",
                      static_cast<int>(category),
                      m_thresholds.size());
        }
        return matches;
    }

    template <typename Deps>
    std::vector<std::filesystem::path> Loader<Deps>::GetThresholdsSearchPaths() const
    {
        std::vector<std::filesystem::path> searchPaths;

        auto const addSearchPath = [&searchPaths](std::filesystem::path const &path) {
            std::error_code ec;
            auto canonicalPath = std::filesystem::weakly_canonical(path, ec);
            if (ec)
            {
                log_debug("Failed to canonicalize the search path '{}': {}", path.string(), ec.message());
                return;
            }
            searchPaths.push_back(std::move(canonicalPath));
        };

        // Searched in order:
        //   1. the override copy
        //   2. the default copy, for a package installed at a custom prefix
        //   3. the default copy at /usr, as a fallback
        searchPaths.push_back(m_deps.GetOverrideThresholdsDirectory());

        // The module sits two directories below the package root on DEB, one on RPM, and at the
        // package root in a build tree.
        if (auto const moduleDir = m_deps.GetCurrentModuleDirectory(); moduleDir.is_absolute())
        {
            addSearchPath(moduleDir / ".." / ".." / c_relativeDirectory);
            addSearchPath(moduleDir / ".." / c_relativeDirectory);
            addSearchPath(moduleDir / c_relativeDirectory);
        }

        searchPaths.push_back(m_deps.GetDefaultThresholdsDirectory());

        return searchPaths;
    }

    template <typename Deps>
    std::optional<std::string> Loader<Deps>::GetThresholdsFilePath() const
    {
        if (auto const *overridePath = std::getenv(c_fileEnvVar); overridePath != nullptr && *overridePath != '\0')
        {
            log_debug(
                "Using DCGM error-threshold YAML file from environment variable {}: '{}'", c_fileEnvVar, overridePath);
            return overridePath;
        }

        auto const searchPaths = GetThresholdsSearchPaths();
        for (auto const &searchPath : searchPaths)
        {
            auto const candidate = searchPath / c_defaultFileName;

            std::error_code ec;
            if (std::filesystem::is_regular_file(candidate, ec) && !ec)
            {
                log_debug("Found the DCGM error-threshold YAML file at '{}'.", candidate.string());
                return candidate.string();
            }

            if (ec)
            {
                log_error("Failed to determine whether '{}' is a regular file: {}", candidate.string(), ec.message());
            }
        }

        log_error("No DCGM error-threshold YAML file in any of: {}", fmt::join(searchPaths, ", "));

        return std::nullopt;
    }

} // namespace detail
} // namespace DcgmNs::ErrorThresholds

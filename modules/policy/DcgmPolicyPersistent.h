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

#include "DcgmPolicy.h"
#include "DcgmPolicyRegistry.h"
#include "dcgm_policy_structs.h"

#include <dcgm_structs.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

class DcgmCoreProxy;

namespace YAML
{
class Node;
}

/** Parse outcome counts returned to import callers on success or validation failure. */
struct DcgmPolicyParseStats
{
    unsigned int parsedCount  = 0;
    unsigned int skippedCount = 0;
};

/**
 * Optional FILE-channel settings as they appeared in policies.yaml.
 *
 * Persistence only stores what was loaded from YAML. Environment overrides and
 * built-in defaults are applied by DcgmPolicyResolveViolationFileConfig.
 */
struct DcgmPolicyViolationFileYamlSettings
{
    std::optional<std::filesystem::path> path;
    std::optional<std::size_t> maxBytes;
    std::optional<unsigned int> maxBackups;
};

/**
 * Policy Persistence - Serialization layer for policy configuration
 *
 * Provides YAML-based persistent storage for monitoring policies. Handles
 * loading policies at startup and saving policies when they are created,
 * modified, or deleted. Uses DcgmPolicyRegistry to create and manage policies,
 * ensuring policies are properly registered when loaded from disk.
 */
class DcgmPolicyPersistence
{
public:
    /**
     * Constructs persistence layer
     *
     * @param[in] registry Reference to policy registry for policy management
     * @param[in] configFilePath Path to YAML config file (empty = use default path resolution)
     */
    explicit DcgmPolicyPersistence(DcgmPolicyRegistry &registry, std::filesystem::path configFilePath = {});

    ~DcgmPolicyPersistence();

    /**
     * Parse YAML file and replace all registry policies with the parsed set.
     *
     * @param[in]  rejectEmptyPoliciesSequence  When true, returns DCGM_ST_BADPARAM if the
     *                                          policies sequence is present but empty.
     * @param[out] parseStats                   Optional. When non-NULL, populated with the
     *                                          number of entries successfully parsed and the
     *                                          number skipped due to errors.
     * @param[in]  coreProxy                    Optional core proxy used to resolve UUIDs to runtime entity IDs.
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_BADPARAM if path is outside allowed directories, file too large,
     *         schema version unsupported, YAML is malformed, any policy entry is invalid,
     *         or policies sequence is empty when rejectEmptyPoliciesSequence is true
     * @return DCGM_ST_FILE_IO_ERROR if file doesn't exist, is a symlink, or is not a regular file
     */
    dcgmReturn_t LoadPolicies(bool rejectEmptyPoliciesSequence = false,
                              DcgmPolicyParseStats *parseStats = nullptr,
                              DcgmCoreProxy *coreProxy         = nullptr);

    /**
     * Save registered policies to YAML file (atomic write)
     *
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_BADPARAM if path is outside allowed directories
     * @return DCGM_ST_GENERIC_ERROR if registry retrieval or YAML serialization fails
     * @return DCGM_ST_FILE_IO_ERROR if directory creation, symlink check, temp write, or rename fails
     */
    dcgmReturn_t SavePolicies();

    /**
     * Set the config file path for subsequent operations.
     * Validates the path via ValidatePath before storing it.
     * On failure the existing path is preserved unchanged.
     *
     * @param[in] path New path to use
     *
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_BADPARAM if path is outside allowed directories or cannot be canonicalized
     */
    dcgmReturn_t SetConfigPath(std::filesystem::path const &path);

    /**
     * Get configured/default config file path.
     *
     * @return Path that will be used
     */
    [[nodiscard]] std::filesystem::path GetConfigPath() const;

    /**
     * FILE-channel settings loaded from policies.yaml, if any.
     *
     * Unset fields were absent or malformed in YAML. LoadPolicies must run first.
     * Callers resolve environment overrides and defaults via DcgmPolicyResolveViolationFileConfig.
     *
     * @return YAML-sourced optional settings
     */
    [[nodiscard]] DcgmPolicyViolationFileYamlSettings GetViolationFileYamlSettings() const;

    /**
     * Replace the in-memory violation_file YAML settings (e.g. after ImportPolicies).
     *
     * Does not open the FILE channel or write disk; callers that need those side effects must
     * invoke InitializeViolationFile / SavePolicies separately.
     *
     * @param[in] settings Settings to store
     */
    void SetViolationFileYamlSettings(DcgmPolicyViolationFileYamlSettings settings);

    /**
     * Validate that a FILE-channel path lies within the allowed policy directories.
     *
     * @param[in] path Path to validate
     *
     * @return DCGM_ST_OK if valid
     * @return DCGM_ST_BADPARAM if the path cannot be canonicalized or is outside allowed directories
     */
    [[nodiscard]] dcgmReturn_t ValidateViolationFilePath(std::filesystem::path const &path) const;

    /**
     * Ensure the parent directory of @p filePath exists, creating intermediates if needed.
     *
     * @param[in] filePath File path whose parent directory should exist
     *
     * @return DCGM_ST_OK on success or if the directory already exists
     * @return DCGM_ST_FILE_IO_ERROR if directory creation fails
     */
    [[nodiscard]] dcgmReturn_t EnsureDirectoryExists(std::filesystem::path const &filePath);

private:
    // Non-owning; the registry outlives this persistence object.
    DcgmPolicyRegistry *m_registry;
    std::filesystem::path m_configFilePath;
    DcgmPolicyViolationFileYamlSettings m_violationFileYaml;

    /**
     * Validate path for security (no traversal, within allowed directories).
     *
     * Accepts paths under the built-in production directories, plus any directories named in the
     * DCGM_POLICY_ALLOWED_DIRS environment variable (colon-separated). The override is intended for
     * admin/test use and never relaxes the built-in directories.
     *
     * @param[in] path Path to validate
     *
     * @return DCGM_ST_OK if valid
     * @return DCGM_ST_BADPARAM if path cannot be canonicalized or is outside allowed directories
     */
    dcgmReturn_t ValidatePath(std::filesystem::path const &path) const;

    /**
     * Parse YAML file into a vector of DcgmPolicy objects (no registry interaction).
     *
     * @param[in]  filePath                     Path to YAML file
     * @param[out] policies                     Parsed policies appended here
     * @param[in]  rejectEmptyPoliciesSequence  When true, returns DCGM_ST_BADPARAM if the
     *                                          policies sequence is present but empty.
     * @param[out] parseStats                   Optional. When non-NULL, populated with the
     *                                          number of entries successfully parsed and the
     *                                          number skipped due to errors.
     * @param[in]  coreProxy                    Optional core proxy used to resolve UUIDs to runtime entity IDs.
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_FILE_IO_ERROR if file doesn't exist, is a symlink, or is not a regular file
     * @return DCGM_ST_BADPARAM if file too large, schema version unsupported, YAML is malformed,
     *         any policy entry is invalid, or policies sequence is empty when
     *         rejectEmptyPoliciesSequence is true
     */
    dcgmReturn_t ParseYamlFile(std::filesystem::path const &filePath,
                               std::vector<DcgmPolicy> &policies,
                               bool rejectEmptyPoliciesSequence = false,
                               DcgmPolicyParseStats *parseStats = nullptr,
                               DcgmCoreProxy *coreProxy         = nullptr);

    /**
     * Read the optional violation_file block from a parsed config root into m_violationFileYaml.
     *
     * Individually malformed settings are logged and left unset so they fall back to the
     * environment or the default; a malformed block never fails the surrounding policy load.
     *
     * @param[in] root Root YAML map node of the config file
     */
    void ParseViolationFileNode(YAML::Node const &root);

    /**
     * Parse a single YAML policy node into a DcgmPolicy.
     *
     * @param[in] node YAML map node for one policy entry
     * @param[out] policy Populated on success
     * @param[in] coreProxy Optional core proxy used to resolve UUIDs to runtime entity IDs.
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_BADPARAM if operator or channel string is unrecognised
     */
    dcgmReturn_t ParsePolicyNode(YAML::Node const &node, DcgmPolicy &policy, DcgmCoreProxy *coreProxy);

    /**
     * Serialize policies to YAML string
     *
     * @param[in] first Iterator to the first policy to serialize
     * @param[in] last Iterator one past the last policy to serialize
     * @param[out] yamlContent YAML string content
     *
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_GENERIC_ERROR if YAML emitter throws an exception
     */
    dcgmReturn_t SerializeToYaml(DcgmPolicy const *first, DcgmPolicy const *last, std::string &yamlContent);

    /**
     * Atomic write: write to temp file then rename
     *
     * @param[in] filePath Target file path
     * @param[in] content Content to write
     *
     * @return DCGM_ST_OK on success
     * @return DCGM_ST_FILE_IO_ERROR if target is a symlink, temp file write fails,
     *         or atomic rename fails
     */
    dcgmReturn_t AtomicWriteFile(std::filesystem::path const &filePath, std::string_view content);
};

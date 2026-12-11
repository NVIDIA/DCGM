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

/**
 * Expected YAML File Format:
 *
 * The on-disk schema consists of two top-level keys:
 *   - schema_version: major/minor map written by SerializeToYaml (currently 2.0).
 *     LoadPolicies rejects files whose schema_version exceeds CURRENT_SCHEMA_VERSION
 *     and logs a migration notice for older versions.
 *   - policies: sequence of policy entries (see below).
 *
 * schema_version:                        # Written by SerializeToYaml when saving policies
 *   major: 2
 *   minor: 0
 * policies:
 *   - fieldId: 150                           # DCGM field ID (DCGM_FI_DEV_GPU_TEMP)
 *     name: "GPU Temperature Warning"        # Human-readable policy name
 *     operator: "GREATER_THAN"               # Comparison operator
 *     threshold: 85.0                        # Threshold value
 *     entities:
 *       GPU:
 *         componentUuids: ["GPU-..."]
 *     channels: ["CONSOLE", "FILE"]          # Notification channels
 *     status: "ENABLED"                      # ENABLED or DISABLED
 *     rateLimitSeconds: 60                   # Minimum seconds between notifications
 *
 *   - fieldId: 155                           # DCGM_FI_DEV_POWER_USAGE
 *     name: "Power Limit Exceeded"
 *     operator: "GREATER_THAN"
 *     threshold: 300.0
 *     entities:
 *       GPU:
 *         all: true
 *     channels: ["CONSOLE", "CALLBACK"]
 *     status: "ENABLED"
 *     rateLimitSeconds: 30
 *
 * Supported Operators:
 *   EQUAL, NOT_EQUAL, GREATER_THAN, LESS_THAN, GREATER_THAN_OR_EQUAL, LESS_THAN_OR_EQUAL, CHANGED
 *
 * Supported Channels:
 *   CONSOLE (dcgmi policy watch), FILE (JSON logs), CALLBACK (programmatic notifications)
 */

#include "DcgmPolicyPersistent.h"
#include "DcgmPolicyRegistry.h"
#include "DcgmPolicyUtils.h"

#include <DcgmCoreProxy.h>
#include <DcgmSettings.h>
#include <DcgmStringHelpers.h>
#include <Defer.hpp>
#include <FileHandle.hpp>

#include <DcgmLogging.h>

#include <boost/iostreams/device/file_descriptor.hpp>
#include <boost/iostreams/restrict.hpp>
#include <boost/iostreams/stream.hpp>
#include <dcgm_fields.h>
#include <fmt/format.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <utility>

namespace io = boost::iostreams;

// Default config path following Linux FHS (package name: datacenter-gpu-manager-4)
static constexpr std::string_view DEFAULT_CONFIG_PATH = "/etc/datacenter-gpu-manager-4/policies.yaml";

// Allowed directories for policy configuration files
static constexpr std::array<std::string_view, 2> ALLOWED_DIRECTORIES
    = { "/etc/datacenter-gpu-manager-4/", "/var/log/nvidia-dcgm/" };

struct PolicySchemaVersion
{
    unsigned int major;
    unsigned int minor;
};

// Current schema version for YAML files (for upgrade/downgrade support)
static constexpr PolicySchemaVersion CURRENT_SCHEMA_VERSION { .major = 2, .minor = 0 };

// File permissions for policy files (owner read/write only)
static constexpr mode_t FILE_PERMISSIONS = 0600;

// Environment variable for the policy configuration file path
static constexpr std::string_view CONFIG_PATH_ENV = "DCGM_POLICY_CONFIG_PATH";

// Admin/test override: colon-separated extra allowed directories, on top of the built-in ones.
static constexpr std::string_view ALLOWED_DIRS_ENV = "DCGM_POLICY_ALLOWED_DIRS";

// Maximum size of the policy configuration file (10 MB)
static constexpr std::size_t MAX_CONFIG_FILE_SIZE = 10 * 1024 * 1024; // 10 MB

// YAML key names — shared between ParseYamlFile (read) and SerializeToYaml (write)
static constexpr std::string_view YAML_KEY_SCHEMA_VERSION  = "schema_version";
static constexpr std::string_view YAML_KEY_VERSION_MAJOR   = "major";
static constexpr std::string_view YAML_KEY_VERSION_MINOR   = "minor";
static constexpr std::string_view YAML_KEY_POLICIES        = "policies";
static constexpr std::string_view YAML_KEY_FIELD_ID        = "fieldId";
static constexpr std::string_view YAML_KEY_NAME            = "name";
static constexpr std::string_view YAML_KEY_OPERATOR        = "operator";
static constexpr std::string_view YAML_KEY_THRESHOLD       = "threshold";
static constexpr std::string_view YAML_KEY_ENTITIES        = "entities";
static constexpr std::string_view YAML_KEY_GPU             = "GPU";
static constexpr std::string_view YAML_KEY_ALL             = "all";
static constexpr std::string_view YAML_KEY_COMPONENT_UUIDS = "componentUuids";
static constexpr std::string_view YAML_KEY_ENTITY_GROUP    = "entityGroupId";
static constexpr std::string_view YAML_KEY_COMPONENT_UUID  = "componentUuid";
static constexpr std::string_view YAML_KEY_CHANNELS        = "channels";
static constexpr std::string_view YAML_KEY_STATUS          = "status";
static constexpr std::string_view YAML_KEY_RATE_LIMIT      = "rateLimitSeconds";

// Top-level violation_file block: global settings for the FILE notification channel
static constexpr std::string_view YAML_KEY_VIOLATION_FILE             = "violation_file";
static constexpr std::string_view YAML_KEY_VIOLATION_FILE_PATH        = "path";
static constexpr std::string_view YAML_KEY_VIOLATION_FILE_MAX_BYTES   = "max_size_bytes";
static constexpr std::string_view YAML_KEY_VIOLATION_FILE_MAX_BACKUPS = "max_backups";

/*****************************************************************************/
DcgmPolicyPersistence::DcgmPolicyPersistence(DcgmPolicyRegistry &registry, std::filesystem::path configFilePath)
    : m_registry(&registry)
    , m_configFilePath(std::move(configFilePath))
{}

/*****************************************************************************/
DcgmPolicyPersistence::~DcgmPolicyPersistence() = default;

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::ValidatePath(std::filesystem::path const &path) const
{
    std::error_code ec;

    // Convert to canonical path (resolves symlinks and normalizes)
    std::filesystem::path canonicalPath = std::filesystem::weakly_canonical(path, ec);
    if (ec)
    {
        log_error("Failed to resolve canonical path: {}", path.native());
        return DCGM_ST_BADPARAM;
    }

    // native() returns const std::string& on Linux — no allocation
    std::string const &absStr = canonicalPath.native();

    // Require path to be under allowed directories
    bool isAllowed = false;
    for (auto const &allowedDir : ALLOWED_DIRECTORIES)
    {
        if (absStr.starts_with(allowedDir))
        {
            isAllowed = true;
            break;
        }
    }

    // Also accept directories from the DCGM_POLICY_ALLOWED_DIRS override (canonicalized prefixes).
    if (!isAllowed)
    {
        char const *allowedDirsEnv = getenv(ALLOWED_DIRS_ENV.data());
        if (allowedDirsEnv != nullptr && allowedDirsEnv[0] != '\0')
        {
            for (std::string_view const entry : DcgmNs::Split(allowedDirsEnv, ':'))
            {
                if (!entry.empty() && DcgmPolicyUtils::IsPathWithinDirectory(absStr, entry))
                {
                    log_warning(
                        "Allowing path under override directory from {} ({}): {}", ALLOWED_DIRS_ENV, entry, absStr);
                    isAllowed = true;
                    break;
                }
            }
        }
    }

    if (!isAllowed)
    {
        log_error("Path outside allowed directories: {}", absStr);
        return DCGM_ST_BADPARAM;
    }

    return DCGM_ST_OK;
}

std::filesystem::path DcgmPolicyPersistence::GetConfigPath() const
{
    if (!m_configFilePath.empty())
    {
        return m_configFilePath;
    }

    char const *envPath = getenv(CONFIG_PATH_ENV.data());
    if (envPath != nullptr && envPath[0] != '\0')
    {
        return std::filesystem::path(envPath);
    }

    return std::filesystem::path(DEFAULT_CONFIG_PATH);
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::SetConfigPath(std::filesystem::path const &path)
{
    // Canonicalize to resolve any relative components or symlinks
    std::error_code ec;
    std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
    if (ec)
    {
        log_error("Failed to canonicalize config path {}: {}", path.native(), ec.message());
        return DCGM_ST_BADPARAM;
    }

    // Reject paths outside allowed directories
    dcgmReturn_t ret = ValidatePath(canonical);
    if (ret != DCGM_ST_OK)
    {
        log_error("Config path rejected by validation: {}", canonical.native());
        return ret;
    }

    // Store after validation; persistence is owned by serialized module command handling.
    log_debug("Policy config path set to: {}", canonical.native());
    m_configFilePath = std::move(canonical);
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::ValidateViolationFilePath(std::filesystem::path const &path) const
{
    return ValidatePath(path);
}

/*****************************************************************************/
DcgmPolicyViolationFileYamlSettings DcgmPolicyPersistence::GetViolationFileYamlSettings() const
{
    return m_violationFileYaml;
}

/*****************************************************************************/
void DcgmPolicyPersistence::SetViolationFileYamlSettings(DcgmPolicyViolationFileYamlSettings settings)
{
    m_violationFileYaml = std::move(settings);
}

/*****************************************************************************/
void DcgmPolicyPersistence::ParseViolationFileNode(YAML::Node const &root)
{
    m_violationFileYaml = {};

    YAML::Node const node = root[YAML_KEY_VIOLATION_FILE.data()];
    if (!node || !node.IsMap())
    {
        return;
    }

    // Each setting is read independently so one bad value does not discard the others.
    try
    {
        if (YAML::Node const pathNode = node[YAML_KEY_VIOLATION_FILE_PATH.data()]; pathNode)
        {
            auto const path = pathNode.as<std::string>();
            if (path.empty())
            {
                log_warning("Ignoring empty {}.{}", YAML_KEY_VIOLATION_FILE, YAML_KEY_VIOLATION_FILE_PATH);
            }
            else
            {
                m_violationFileYaml.path = std::filesystem::path(path);
            }
        }
    }
    catch (std::exception const &e)
    {
        log_warning("Ignoring malformed {}.{}: {}", YAML_KEY_VIOLATION_FILE, YAML_KEY_VIOLATION_FILE_PATH, e.what());
    }

    try
    {
        if (YAML::Node const bytesNode = node[YAML_KEY_VIOLATION_FILE_MAX_BYTES.data()]; bytesNode)
        {
            m_violationFileYaml.maxBytes = bytesNode.as<std::size_t>();
        }
    }
    catch (std::exception const &e)
    {
        log_warning(
            "Ignoring malformed {}.{}: {}", YAML_KEY_VIOLATION_FILE, YAML_KEY_VIOLATION_FILE_MAX_BYTES, e.what());
    }

    try
    {
        if (YAML::Node const backupsNode = node[YAML_KEY_VIOLATION_FILE_MAX_BACKUPS.data()]; backupsNode)
        {
            auto const backups             = backupsNode.as<unsigned int>();
            m_violationFileYaml.maxBackups = std::min(backups, DcgmPolicyUtils::VIOLATION_FILE_MAX_BACKUPS_LIMIT);
        }
    }
    catch (std::exception const &e)
    {
        log_warning(
            "Ignoring malformed {}.{}: {}", YAML_KEY_VIOLATION_FILE, YAML_KEY_VIOLATION_FILE_MAX_BACKUPS, e.what());
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::LoadPolicies(bool rejectEmptyPoliciesSequence,
                                                 DcgmPolicyParseStats *parseStats,
                                                 DcgmCoreProxy *coreProxy)
{
    // Resolve and validate the target path
    std::filesystem::path filePath = GetConfigPath();
    dcgmReturn_t ret               = ValidatePath(filePath);
    if (ret != DCGM_ST_OK)
    {
        log_error("Invalid config path: {}", filePath.native());
        return ret;
    }

    log_debug("Loading policies from: {}", filePath.native());

    // Parse YAML into a local vector first — no registry interaction until we have a complete set
    std::vector<DcgmPolicy> parsed;
    ret = ParseYamlFile(filePath, parsed, rejectEmptyPoliciesSequence, parseStats, coreProxy);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to parse YAML file: {}", filePath.native());
        return ret;
    }

    // Replace registry contents only after the parsed set has passed batch validation.
    ret = m_registry->ReplaceAllPolicies(parsed.data(), parsed.data() + parsed.size());
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to replace registry with parsed policies");
        return ret;
    }

    log_debug("Successfully loaded policies from: {}", filePath.native());
    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::SavePolicies()
{
    // Resolve and validate the target path
    std::filesystem::path filePath = GetConfigPath();
    dcgmReturn_t ret               = ValidatePath(filePath);
    if (ret != DCGM_ST_OK)
    {
        log_error("Invalid config path: {}", filePath.native());
        return ret;
    }

    // Collect all registered policies to serialize
    std::vector<DcgmPolicy> policies;
    (void)m_registry->GetAllPolicies(std::back_inserter(policies));

    log_debug("Saving {} policies to: {}", policies.size(), filePath.native());

    // Create parent directory if it doesn't exist
    ret = EnsureDirectoryExists(filePath);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to create directory for: {}", filePath.native());
        return ret;
    }

    // Serialize policies to YAML string
    std::string yamlContent;
    ret = SerializeToYaml(policies.data(), policies.data() + policies.size(), yamlContent);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to serialize policies to YAML");
        return ret;
    }

    // Atomically write via temp file + rename to avoid partial writes
    ret = AtomicWriteFile(filePath, yamlContent);
    if (ret != DCGM_ST_OK)
    {
        log_error("Failed to write policies to file: {}", filePath.native());
        return ret;
    }

    log_debug("Saved {} policies to: {}", policies.size(), filePath.native());
    return DCGM_ST_OK;
}

namespace
{
dcgmReturn_t AddGpuEntity(std::string_view policyName,
                          std::string const &componentUuid,
                          std::vector<DcgmPolicyEntity> &entities,
                          DcgmCoreProxy *coreProxy)
{
    std::array<char, NVML_DEVICE_UUID_V2_BUFFER_SIZE> uuid {};
    if (componentUuid.empty() || componentUuid.size() >= uuid.size())
    {
        log_error("Policy '{}' entity has an empty or too long component UUID", policyName);
        return DCGM_ST_BADPARAM;
    }
    std::ranges::copy(componentUuid, uuid.begin());

    dcgm_field_eid_t entityId = DCGM_ENTITY_ID_BAD;
    if (coreProxy != nullptr)
    {
        auto resolvedEntityId = DcgmPolicyUtils::GetEntityId(*coreProxy, DCGM_FE_GPU, componentUuid);
        if (!resolvedEntityId.has_value())
        {
            return resolvedEntityId.error();
        }
        entityId = resolvedEntityId->value_or(DCGM_ENTITY_ID_BAD);
    }

    entities.push_back({ .entityGroupId = DCGM_FE_GPU, .entityId = entityId, .componentUuid = uuid });
    return DCGM_ST_OK;
}

dcgmReturn_t ParseFlatEntities(std::string_view policyName,
                               YAML::Node const &entitiesNode,
                               std::vector<DcgmPolicyEntity> &entities,
                               DcgmCoreProxy *coreProxy)
{
    for (auto const &entityNode : entitiesNode)
    {
        auto const entityGroupId = entityNode[YAML_KEY_ENTITY_GROUP.data()].as<unsigned int>();
        if (entityGroupId != DCGM_FE_GPU)
        {
            log_error("Unsupported policy entity group {}", entityGroupId);
            return DCGM_ST_BADPARAM;
        }

        if (!entityNode[YAML_KEY_COMPONENT_UUID.data()].IsDefined())
        {
            log_error("Policy '{}' entity is missing componentUuid", policyName);
            return DCGM_ST_BADPARAM;
        }

        auto const componentUuid = entityNode[YAML_KEY_COMPONENT_UUID.data()].as<std::string>();
        if (auto const ret = AddGpuEntity(policyName, componentUuid, entities, coreProxy); ret != DCGM_ST_OK)
        {
            return ret;
        }
    }

    return DCGM_ST_OK;
}

dcgmReturn_t ParseGroupedEntities(std::string_view policyName,
                                  YAML::Node const &entitiesNode,
                                  std::vector<DcgmPolicyEntity> &entities,
                                  DcgmCoreProxy *coreProxy)
{
    YAML::Node const gpuSelector = entitiesNode[YAML_KEY_GPU.data()];
    if (entitiesNode.size() != 1 || !gpuSelector.IsDefined())
    {
        log_error("Policy '{}' entities must contain only the GPU group", policyName);
        return DCGM_ST_BADPARAM;
    }
    if (!gpuSelector.IsMap())
    {
        log_error("Policy '{}' GPU selector must be a map", policyName);
        return DCGM_ST_BADPARAM;
    }

    YAML::Node const allNode            = gpuSelector[YAML_KEY_ALL.data()];
    YAML::Node const componentUuidsNode = gpuSelector[YAML_KEY_COMPONENT_UUIDS.data()];
    bool const hasAll                   = allNode.IsDefined();
    bool const hasComponentUuids        = componentUuidsNode.IsDefined();
    if (gpuSelector.size() != 1 || hasAll == hasComponentUuids)
    {
        log_error("Policy '{}' GPU selector must specify exactly one of 'all' or 'componentUuids'", policyName);
        return DCGM_ST_BADPARAM;
    }

    if (hasAll)
    {
        // Require an unquoted YAML 1.2 boolean true; as<bool>() would also accept "true", yes, on, etc.
        static constexpr std::array<std::string_view, 3> trueSpellings { "true", "True", "TRUE" };
        if (!allNode.IsScalar() || allNode.Tag() != "?" || !std::ranges::contains(trueSpellings, allNode.Scalar()))
        {
            log_error("Policy '{}' GPU selector 'all' must be the boolean true", policyName);
            return DCGM_ST_BADPARAM;
        }
        return DCGM_ST_OK;
    }

    if (!componentUuidsNode.IsSequence() || componentUuidsNode.size() == 0
        || componentUuidsNode.size() > DCGM_MAX_NUM_DEVICES)
    {
        log_error("Policy '{}' componentUuids must be a non-empty sequence with at most {} entries",
                  policyName,
                  DCGM_MAX_NUM_DEVICES);
        return DCGM_ST_BADPARAM;
    }

    std::unordered_set<std::string> componentUuids;
    for (auto const &componentUuidNode : componentUuidsNode)
    {
        auto componentUuid = componentUuidNode.as<std::string>();
        if (!componentUuids.insert(componentUuid).second)
        {
            log_error("Policy '{}' contains duplicate component UUID '{}'", policyName, componentUuid);
            return DCGM_ST_BADPARAM;
        }
        if (auto const ret = AddGpuEntity(policyName, componentUuid, entities, coreProxy); ret != DCGM_ST_OK)
        {
            return ret;
        }
    }

    return DCGM_ST_OK;
}

dcgmReturn_t ParseEntities(std::string_view policyName,
                           YAML::Node const &entitiesNode,
                           std::vector<DcgmPolicyEntity> &entities,
                           DcgmCoreProxy *coreProxy)
{
    if (!entitiesNode.IsDefined())
    {
        return DCGM_ST_OK;
    }
    if (entitiesNode.IsSequence())
    {
        return ParseFlatEntities(policyName, entitiesNode, entities, coreProxy);
    }
    if (entitiesNode.IsMap())
    {
        return ParseGroupedEntities(policyName, entitiesNode, entities, coreProxy);
    }

    log_error("Policy '{}' entities must be a grouped map or legacy sequence", policyName);
    return DCGM_ST_BADPARAM;
}
} // namespace

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::ParsePolicyNode(YAML::Node const &node,
                                                    DcgmPolicy &policy,
                                                    DcgmCoreProxy *coreProxy)
{
    int fieldId      = node[YAML_KEY_FIELD_ID.data()].as<int>();
    std::string name = node[YAML_KEY_NAME.data()].as<std::string>();

    if (fieldId < 0 || fieldId > std::numeric_limits<unsigned short>::max())
    {
        log_error("Skipping policy '{}': fieldId {} is outside the valid range", name, fieldId);
        return DCGM_ST_BADPARAM;
    }

    // Validate and map the operator string to enum
    auto opOpt = DcgmPolicyUtils::StringToOperator(node[YAML_KEY_OPERATOR.data()].as<std::string>());
    if (!opOpt.has_value())
    {
        log_error(
            "Skipping policy '{}': unknown operator '{}'", name, node[YAML_KEY_OPERATOR.data()].as<std::string>());
        return DCGM_ST_BADPARAM;
    }

    double threshold               = 0.0;
    YAML::Node const thresholdNode = node[YAML_KEY_THRESHOLD.data()];
    if (thresholdNode.IsDefined())
    {
        threshold = thresholdNode.as<double>();
    }
    else if (*opOpt != DCGM_POLICY_OP_CHANGED)
    {
        log_error("Skipping policy '{}': threshold is required for operator '{}'",
                  name,
                  node[YAML_KEY_OPERATOR.data()].as<std::string>());
        return DCGM_ST_BADPARAM;
    }

    std::vector<DcgmPolicyEntity> entities;
    YAML::Node const entitiesNode = node[YAML_KEY_ENTITIES.data()];
    if (auto const ret = ParseEntities(name, entitiesNode, entities, coreProxy); ret != DCGM_ST_OK)
    {
        return ret;
    }

    // Validate and map channel strings; collapse into a bitmask
    unsigned int channelMask = 0;
    for (auto const &ch : node[YAML_KEY_CHANNELS.data()])
    {
        auto chOpt = DcgmPolicyUtils::StringToChannel(ch.as<std::string>());
        if (!chOpt.has_value())
        {
            log_error("Skipping policy '{}': unknown channel '{}'", name, ch.as<std::string>());
            return DCGM_ST_BADPARAM;
        }
        channelMask |= static_cast<unsigned int>(*chOpt);
    }

    if (channelMask == 0)
    {
        log_error("Skipping policy '{}': at least one notification channel is required", name);
        return DCGM_ST_BADPARAM;
    }

    // Default to ENABLED only when status is omitted; a present but malformed value still throws.
    std::string status { DcgmPolicyUtils::POLICY_STATUS_ENABLED };
    if (YAML::Node const statusNode = node[YAML_KEY_STATUS.data()]; statusNode.IsDefined())
    {
        status = statusNode.as<std::string>();
    }
    if (status != DcgmPolicyUtils::POLICY_STATUS_ENABLED && status != DcgmPolicyUtils::POLICY_STATUS_DISABLED)
    {
        log_error("Skipping policy '{}': unknown status '{}'", name, status);
        return DCGM_ST_BADPARAM;
    }
    dcgmPolicyState_t const state
        = status == DcgmPolicyUtils::POLICY_STATUS_ENABLED ? DCGM_POLICY_STATE_ENABLED : DCGM_POLICY_STATE_DISABLED;
    // Default to 60s when rateLimitSeconds is omitted so older/hand-crafted configs keep loading.
    long long parsedRateLimit = 0;
    try
    {
        parsedRateLimit = node[YAML_KEY_RATE_LIMIT.data()].as<long long>(60LL);
    }
    catch (YAML::Exception const &e)
    {
        log_error("Skipping policy '{}': invalid rate limit: {}", name, e.what());
        return DCGM_ST_BADPARAM;
    }
    if (parsedRateLimit < 0
        || static_cast<unsigned long long>(parsedRateLimit) > std::numeric_limits<unsigned int>::max())
    {
        log_error("Skipping policy '{}': rate limit must fit in an unsigned int", name);
        return DCGM_ST_BADPARAM;
    }
    auto const rateLimit = static_cast<unsigned int>(parsedRateLimit);

    // Persisted YAML carries no live observed value — seed value to 0.0; the cache manager
    // updates it on the first sample.
    policy = DcgmPolicy(
        static_cast<unsigned short>(fieldId), name, 0.0, threshold, *opOpt, entities, channelMask, state, rateLimit);
    return DCGM_ST_OK;
}

/*****************************************************************************/
namespace
{
void SetParseStats(DcgmPolicyParseStats *parseStats, unsigned int parsedCount, unsigned int skippedCount)
{
    if (parseStats != nullptr)
    {
        parseStats->parsedCount  = parsedCount;
        parseStats->skippedCount = skippedCount;
    }
}
} // namespace

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::ParseYamlFile(std::filesystem::path const &filePath,
                                                  std::vector<DcgmPolicy> &policies,
                                                  bool rejectEmptyPoliciesSequence,
                                                  DcgmPolicyParseStats *parseStats,
                                                  DcgmCoreProxy *coreProxy)
{
    policies.clear();
    std::vector<DcgmPolicy> parsedPolicies;
    SetParseStats(parseStats, 0, 0);

    // Open once and validate the descriptor so the object we check is the object we parse.
    // O_NOFOLLOW rejects a symlink final component; O_NONBLOCK keeps a FIFO from blocking.
    int const fd = open(filePath.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0)
    {
        if (errno == ENOENT)
        {
            log_debug("Config file does not exist: {}", filePath.native());
        }
        else
        {
            log_error("Failed to open config file {} (errno: {})", filePath.native(), errno);
        }
        return DCGM_ST_FILE_IO_ERROR;
    }
    DcgmNs::Utils::FileHandle const file(fd);

    struct stat st = {};
    if (fstat(file.Get(), &st) != 0 || !S_ISREG(st.st_mode))
    {
        log_error("Config path is not a regular file: {}", filePath.native());
        return DCGM_ST_FILE_IO_ERROR;
    }

    int const flags = fcntl(file.Get(), F_GETFL);
    if (flags < 0 || fcntl(file.Get(), F_SETFL, flags & ~O_NONBLOCK) != 0)
    {
        log_error("Failed to clear non-blocking mode for config file {} (errno: {})", filePath.native(), errno);
        return DCGM_ST_FILE_IO_ERROR;
    }

    // Allow one byte past the limit so an oversized file is detected after parsing rather than silently truncated.
    auto constexpr maxSize = static_cast<std::streamoff>(MAX_CONFIG_FILE_SIZE);
    io::stream<io::restriction<io::file_descriptor_source>> istream(
        io::file_descriptor_source(file.Get(), io::never_close_handle), 0, maxSize + 1);

    try
    {
        YAML::Node root = YAML::Load(istream);
        // Load stops after the first document; drain the rest so the limit applies to the whole file.
        istream.clear();
        istream.ignore(std::numeric_limits<std::streamsize>::max());
        istream.clear();
        if (istream.tellg() > maxSize)
        {
            log_error("Config file too large: {}", filePath.native());
            return DCGM_ST_BADPARAM;
        }

        // Check schema version for compatibility. Scalar versions remain readable for backward compatibility.
        auto schemaVersion           = CURRENT_SCHEMA_VERSION;
        auto const schemaVersionNode = root[YAML_KEY_SCHEMA_VERSION.data()];
        if (schemaVersionNode)
        {
            if (schemaVersionNode.IsScalar())
            {
                schemaVersion.major = schemaVersionNode.as<unsigned int>();
                schemaVersion.minor = 0;
            }
            else if (schemaVersionNode.IsMap() && schemaVersionNode[YAML_KEY_VERSION_MAJOR.data()]
                     && schemaVersionNode[YAML_KEY_VERSION_MINOR.data()])
            {
                schemaVersion.major = schemaVersionNode[YAML_KEY_VERSION_MAJOR.data()].as<unsigned int>();
                schemaVersion.minor = schemaVersionNode[YAML_KEY_VERSION_MINOR.data()].as<unsigned int>();
            }
            else
            {
                log_error("Config file schema version must contain integer '{}' and '{}' components",
                          YAML_KEY_VERSION_MAJOR,
                          YAML_KEY_VERSION_MINOR);
                return DCGM_ST_BADPARAM;
            }
        }

        bool const isNewer = schemaVersion.major > CURRENT_SCHEMA_VERSION.major
                             || (schemaVersion.major == CURRENT_SCHEMA_VERSION.major
                                 && schemaVersion.minor > CURRENT_SCHEMA_VERSION.minor);
        if (isNewer)
        {
            log_error("Config file schema version {}.{} is newer than supported version {}.{}. "
                      "Please upgrade DCGM to read this file.",
                      schemaVersion.major,
                      schemaVersion.minor,
                      CURRENT_SCHEMA_VERSION.major,
                      CURRENT_SCHEMA_VERSION.minor);
            return DCGM_ST_BADPARAM;
        }
        bool const isOlder = schemaVersion.major < CURRENT_SCHEMA_VERSION.major
                             || (schemaVersion.major == CURRENT_SCHEMA_VERSION.major
                                 && schemaVersion.minor < CURRENT_SCHEMA_VERSION.minor);
        if (isOlder)
        {
            log_info("Migrating config file from schema version {}.{} to {}.{}",
                     schemaVersion.major,
                     schemaVersion.minor,
                     CURRENT_SCHEMA_VERSION.major,
                     CURRENT_SCHEMA_VERSION.minor);
        }

        // Read before the no-policies early return; the log block is independent of any policies.
        ParseViolationFileNode(root);

        if (!root[YAML_KEY_POLICIES.data()])
        {
            log_error("Config file missing required '{}' sequence", YAML_KEY_POLICIES);
            return DCGM_ST_BADPARAM;
        }
        if (!root[YAML_KEY_POLICIES.data()].IsSequence())
        {
            log_error("Config file '{}' must be a YAML sequence", YAML_KEY_POLICIES);
            return DCGM_ST_BADPARAM;
        }
        if (root[YAML_KEY_POLICIES.data()].size() == 0)
        {
            if (rejectEmptyPoliciesSequence)
            {
                log_error("Config file '{}' sequence is empty", YAML_KEY_POLICIES);
                return DCGM_ST_BADPARAM;
            }
            log_debug("Config file '{}' sequence is empty", YAML_KEY_POLICIES);
            return DCGM_ST_OK;
        }

        // Parse each policy node; skip invalid entries and track counts for summary
        unsigned int parsedCount  = 0;
        unsigned int skippedCount = 0;
        for (auto const &node : root[YAML_KEY_POLICIES.data()])
        {
            DcgmPolicy policy;
            dcgmReturn_t parseRet = DCGM_ST_BADPARAM;
            try
            {
                parseRet = ParsePolicyNode(node, policy, coreProxy);
            }
            catch (YAML::Exception const &e)
            {
                log_error("Skipping malformed policy entry: {}", e.what());
            }
            catch (std::exception const &e)
            {
                log_error("Skipping malformed policy entry: {}", e.what());
            }

            if (parseRet == DCGM_ST_OK)
            {
                parsedPolicies.push_back(std::move(policy));
                parsedCount++;
            }
            else
            {
                skippedCount++;
            }
        }

        if (skippedCount > 0)
        {
            SetParseStats(parseStats, parsedCount, skippedCount);
            log_error("Policy parse summary: {} parsed, {} skipped — refusing to load file", parsedCount, skippedCount);
            return DCGM_ST_BADPARAM;
        }

        SetParseStats(parseStats, parsedCount, 0);
        log_debug("Policy parse summary: {} parsed, {} skipped", parsedCount, skippedCount);

        policies = std::move(parsedPolicies);
        return DCGM_ST_OK;
    }
    catch (YAML::Exception const &e)
    {
        log_error("YAML parse error: {}", e.what());
        return DCGM_ST_BADPARAM;
    }
    catch (std::exception const &e)
    {
        log_error("Parse error: {}", e.what());
        return DCGM_ST_BADPARAM;
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::SerializeToYaml(DcgmPolicy const *first,
                                                    DcgmPolicy const *last,
                                                    std::string &yamlContent)
{
    try
    {
        YAML::Emitter out;

        // Write top-level map with schema version and policies sequence
        out << YAML::BeginMap;
        out << YAML::Key << YAML_KEY_SCHEMA_VERSION.data() << YAML::Value << YAML::BeginMap;
        out << YAML::Key << YAML_KEY_VERSION_MAJOR.data() << YAML::Value << CURRENT_SCHEMA_VERSION.major;
        out << YAML::Key << YAML_KEY_VERSION_MINOR.data() << YAML::Value << CURRENT_SCHEMA_VERSION.minor;
        out << YAML::EndMap;

        // Re-emit only the settings the file actually specified, so saving a policy change does
        // not drop an admin's violation_file block or bake environment overrides into the file.
        if (m_violationFileYaml.path.has_value() || m_violationFileYaml.maxBytes.has_value()
            || m_violationFileYaml.maxBackups.has_value())
        {
            out << YAML::Key << YAML_KEY_VIOLATION_FILE.data();
            out << YAML::Value << YAML::BeginMap;
            if (m_violationFileYaml.path.has_value())
            {
                out << YAML::Key << YAML_KEY_VIOLATION_FILE_PATH.data() << YAML::Value
                    << m_violationFileYaml.path->native();
            }
            if (m_violationFileYaml.maxBytes.has_value())
            {
                out << YAML::Key << YAML_KEY_VIOLATION_FILE_MAX_BYTES.data() << YAML::Value
                    << *m_violationFileYaml.maxBytes;
            }
            if (m_violationFileYaml.maxBackups.has_value())
            {
                out << YAML::Key << YAML_KEY_VIOLATION_FILE_MAX_BACKUPS.data() << YAML::Value
                    << *m_violationFileYaml.maxBackups;
            }
            out << YAML::EndMap;
        }

        out << YAML::Key << YAML_KEY_POLICIES.data();
        out << YAML::Value << YAML::BeginSeq;

        // Serialize each policy as a YAML map entry
        for (DcgmPolicy const *it = first; it != last; ++it)
        {
            DcgmPolicy const &policy = *it;

            out << YAML::BeginMap;
            out << YAML::Key << YAML_KEY_FIELD_ID.data() << YAML::Value << policy.GetFieldId();
            out << YAML::Key << YAML_KEY_NAME.data() << YAML::Value << policy.GetName();
            out << YAML::Key << YAML_KEY_OPERATOR.data() << YAML::Value
                << DcgmPolicyUtils::OperatorToString(policy.GetPolicyOperator()).value_or("unknown").data();
            out << YAML::Key << YAML_KEY_THRESHOLD.data() << YAML::Value << policy.GetThreshold();

            out << YAML::Key << YAML_KEY_ENTITIES.data() << YAML::Value << YAML::BeginMap;
            out << YAML::Key << YAML_KEY_GPU.data() << YAML::Value << YAML::BeginMap;
            if (policy.GetEntities().empty())
            {
                out << YAML::Key << YAML_KEY_ALL.data() << YAML::Value << true;
            }
            else
            {
                out << YAML::Key << YAML_KEY_COMPONENT_UUIDS.data() << YAML::Value << YAML::Flow << YAML::BeginSeq;
                for (auto const &entity : policy.GetEntities())
                {
                    if (entity.entityGroupId != DCGM_FE_GPU)
                    {
                        log_error("Cannot serialize unsupported policy entity group {}", entity.entityGroupId);
                        return DCGM_ST_BADPARAM;
                    }
                    out << entity.componentUuid.data();
                }
                out << YAML::EndSeq;
            }
            out << YAML::EndMap;
            out << YAML::EndMap;

            out << YAML::Key << YAML_KEY_CHANNELS.data() << YAML::Value << YAML::Flow << YAML::BeginSeq;
            for (auto const ch :
                 { DCGM_POLICY_CHANNEL_CONSOLE, DCGM_POLICY_CHANNEL_FILE, DCGM_POLICY_CHANNEL_CALLBACK })
            {
                if (policy.GetChannelMask() & static_cast<unsigned int>(ch))
                {
                    out << DcgmPolicyUtils::ChannelToString(ch).value_or("unknown").data();
                }
            }
            out << YAML::EndSeq;

            out << YAML::Key << YAML_KEY_STATUS.data() << YAML::Value
                << (policy.IsEnabled() ? DcgmPolicyUtils::POLICY_STATUS_ENABLED.data()
                                       : DcgmPolicyUtils::POLICY_STATUS_DISABLED.data());
            out << YAML::Key << YAML_KEY_RATE_LIMIT.data() << YAML::Value << policy.GetRateLimit().count();
            out << YAML::EndMap;
        }

        out << YAML::EndSeq;
        out << YAML::EndMap;

        if (!out.good())
        {
            log_error("YAML serialization error: {}", out.GetLastError());
            return DCGM_ST_GENERIC_ERROR;
        }

        std::string result = out.c_str();
        if (result.size() > MAX_CONFIG_FILE_SIZE)
        {
            log_error(
                "Serialized YAML exceeds maximum allowed size ({} > {} bytes)", result.size(), MAX_CONFIG_FILE_SIZE);
            return DCGM_ST_BADPARAM;
        }

        yamlContent = std::move(result);
        return DCGM_ST_OK;
    }
    catch (YAML::Exception const &e)
    {
        log_error("YAML serialize error: {}", e.what());
        return DCGM_ST_GENERIC_ERROR;
    }
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::AtomicWriteFile(std::filesystem::path const &filePath, std::string_view content)
{
    std::error_code ec;

    // Write content to a sibling .tmp file first
    std::filesystem::path tempPath = filePath;
    tempPath += ".tmp";

    // O_NOFOLLOW rejects a symlink planted at tempPath (open fails with ELOOP); O_TRUNC replaces a
    // stale regular temp file. This avoids a TOCTOU pre-check while keeping symlink swaps out.
    int fd = open(tempPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, FILE_PERMISSIONS);
    if (fd < 0)
    {
        log_error("Failed to create temp file: {} (errno: {})", tempPath.native(), errno);
        return DCGM_ST_FILE_IO_ERROR;
    }

    // RAII guards: close the fd and unlink the temp file on any early return.
    DcgmNs::Defer closeFd([&] {
        if (fd >= 0)
        {
            close(fd);
        }
    });

    DcgmNs::Defer removeTemp([&] {
        std::error_code rmEc;
        std::filesystem::remove(tempPath, rmEc);
    });

    // Write the content to the temp file.
    char const *data      = content.data();
    std::size_t remaining = content.size();
    while (remaining > 0)
    {
        ssize_t const written = write(fd, data, remaining);
        if (written < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            log_error("Failed to write temp file: {} (errno: {})", tempPath.native(), errno);
            return DCGM_ST_FILE_IO_ERROR;
        }
        if (written == 0)
        {
            // write() wrote nothing and made no progress; bail out instead of looping forever.
            log_error("Failed to write temp file: {} (no bytes written)", tempPath.native());
            return DCGM_ST_FILE_IO_ERROR;
        }
        data += written;
        remaining -= static_cast<std::size_t>(written);
    }

    if (fsync(fd) != 0)
    {
        log_error("Failed to fsync temp file: {} (errno: {})", tempPath.native(), errno);
        return DCGM_ST_FILE_IO_ERROR;
    }

    // Explicit checked close (can surface deferred write errors); fd = -1 disarms the closeFd guard.
    int const closeRc = close(fd);
    fd                = -1;
    if (closeRc != 0)
    {
        log_error("Failed to close temp file: {} (errno: {})", tempPath.native(), errno);
        return DCGM_ST_FILE_IO_ERROR;
    }

    // Reject symlink targets to prevent symlink-swap attacks
    auto status = std::filesystem::symlink_status(filePath, ec);
    if (!ec && std::filesystem::is_symlink(status))
    {
        log_error("Config path must not be a symlink: {}", filePath.native());
        return DCGM_ST_FILE_IO_ERROR;
    }

    // Atomically replace the target file via rename
    std::filesystem::rename(tempPath, filePath, ec);
    if (ec)
    {
        log_error("Failed to rename {} to {}: {}", tempPath.native(), filePath.native(), ec.message());
        return DCGM_ST_FILE_IO_ERROR;
    }

    // The temp file is now the live config; nothing left to clean up.
    removeTemp.Disarm();

    status = std::filesystem::symlink_status(filePath, ec);
    if (ec || std::filesystem::is_symlink(status))
    {
        log_error("Config path verification failed after rename: {}", filePath.native());
        return DCGM_ST_FILE_IO_ERROR;
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
dcgmReturn_t DcgmPolicyPersistence::EnsureDirectoryExists(std::filesystem::path const &filePath)
{
    std::filesystem::path dirPath = filePath.parent_path();

    // Nothing to do if directory already exists or path has no parent
    std::error_code ec;
    if (dirPath.empty() || std::filesystem::exists(dirPath, ec))
    {
        return DCGM_ST_OK;
    }

    // Create all missing intermediate directories (reuse ec — prior call's state is no longer needed)
    ec.clear();
    std::filesystem::create_directories(dirPath, ec);
    if (ec)
    {
        log_error("Failed to create directory {}: {}", dirPath.native(), ec.message());
        return DCGM_ST_FILE_IO_ERROR;
    }

    log_debug("Created directory: {}", dirPath.native());
    return DCGM_ST_OK;
}

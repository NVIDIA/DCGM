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

#include <dcgm_errors.h>
#include <dcgm_fields.h>
#include <dcgm_structs.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace YAML
{
class Node;
} // namespace YAML

namespace DcgmNs::ErrorThresholds
{

/**
 * Name of the default DCGM error-threshold YAML file.
 */
inline constexpr std::string_view c_defaultFileName = "error_thresholds.yaml";

/**
 * Directory holding the error-threshold YAML file, relative to the package root.
 */
inline constexpr std::string_view c_relativeDirectory = "share/datacenter-gpu-manager-4";

/**
 * Package root holding the error-threshold YAML file at the default location.
 */
inline constexpr std::string_view c_defaultPackageRoot = "/usr";

/**
 * Directory holding the override copy of the error-threshold YAML file.
 */
inline constexpr std::string_view c_overrideDirectory = "/etc/datacenter-gpu-manager-4";

/**
 * Environment variable that overrides the default path of the error-threshold YAML file.
 */
inline constexpr char const *c_fileEnvVar = "DCGM_ERROR_THRESHOLDS_FILE";

/**
 * Size of the hash behind the DCGM error-threshold file checksum.
 */
inline constexpr std::size_t c_checksumBytes = 16;

/**
 * Length of the DCGM error-threshold file checksum, two hex characters per hash byte.
 */
inline constexpr std::size_t c_checksumLength = c_checksumBytes * 2;

/**
 * Names of the entries the DCGM error-threshold YAML file declares.
 */
inline constexpr std::string_view c_volatileDbe                 = "volatile_dbe";
inline constexpr std::string_view c_pendingPageRetirements      = "pending_page_retirements";
inline constexpr std::string_view c_maxRetiredPages             = "max_retired_pages";
inline constexpr std::string_view c_maxDbeRetiredPagesSoftLimit = "max_dbe_retired_pages_soft_limit";
inline constexpr std::string_view c_maxDbeRetiredPagesPerWeek   = "max_dbe_retired_pages_per_week";
inline constexpr std::string_view c_rowRemapFailure             = "row_remap_failure";
inline constexpr std::string_view c_maxRowRemapUncorrectable    = "max_row_remap_uncorrectable";
inline constexpr std::string_view c_faultyMemory                = "faulty_memory";
inline constexpr std::string_view c_inforomValid                = "inforom_valid";
inline constexpr std::string_view c_thermalViolation            = "thermal_violation";
inline constexpr std::string_view c_powerViolation              = "power_violation";
inline constexpr std::string_view c_maxNvLink4Error             = "max_nvlink4_error";
inline constexpr std::string_view c_maxNvLinkCrcErrorRate       = "max_nvlink_crc_error_rate";
inline constexpr std::string_view c_maxNvLink5Error             = "max_nvlink5_error";
inline constexpr std::string_view c_nvSwitchFatalError          = "nvswitch_fatal_error";
inline constexpr std::string_view c_nvSwitchNonFatalError       = "nvswitch_non_fatal_error";
inline constexpr std::string_view c_nvLinkBlackwellError        = "nvlink_blackwell_error";
inline constexpr std::string_view c_nvLinkPreBlackwellError     = "nvlink_pre_blackwell_error";
inline constexpr std::string_view c_sramThresholdExceeded       = "sram_threshold_exceeded";
inline constexpr std::string_view c_pendingRowRemap             = "pending_row_remap";
inline constexpr std::string_view c_uncorrectableRowRemap       = "uncorrectable_row_remap";
inline constexpr std::string_view c_eccMode                     = "ecc_mode";
inline constexpr std::string_view c_nvLinkRecoveryError         = "nvlink_recovery_error";
inline constexpr std::string_view c_nvLinkRxSymbolError         = "nvlink_rx_symbol_error";

/**
 * Comparison operations used to evaluate a threshold.
 *
 * Each enumerator names the mathematical relation between the measured DCGM
 * field values and the threshold's numeric `value` that constitutes a
 * violation.
 */
enum class Comparison
{
    GT,      //!< Violation when the field value is greater than `value`.
    GTE,     //!< Violation when the field value is greater than or equal to `value`.
    EQ,      //!< Violation when the field value equals `value`.
    NOT_EQ,  //!< Violation when the field value differs from `value`.
    SUM_GTE, //!< Violation when the sum of the field values is greater than or equal to `value`.
    ANY_GT,  //!< Violation when any of the field values is greater than `value`.
    ANY_GTE, //!< Violation when any of the field values is greater than or equal to `value`.
};

/**
 * A single threshold entry loaded from the DCGM error-threshold YAML file.
 */
struct Threshold
{
    std::string name;                     //!< Unique identifier such as `max_retired_pages`.
    double value;                         //!< Numeric threshold value. The only customer-tunable field.
    std::vector<unsigned short> fieldIds; //!< DCGM_FI_* field identifiers whose values are compared against `value`.
    Comparison comparison;                //!< How the field values relate to `value`.
    dcgmErrorCategory_t system;           //!< DCGM error category classifying the threshold.
    dcgmErrorSeverity_t severity;         //!< DCGM error severity classifying the threshold.
};

namespace detail
{

    /**
     * Production implementations of the external dependencies used by the loader.
     */
    struct LoaderDeps
    {
        /**
         * Directory of the module that contains this code.
         *
         * @return The module directory, or an empty path when it cannot be determined.
         */
        [[nodiscard]] static std::filesystem::path GetCurrentModuleDirectory();

        /**
         * Directory holding the error-threshold YAML file when it is installed at the default location.
         *
         * @return The default directory.
         */
        [[nodiscard]] static std::filesystem::path GetDefaultThresholdsDirectory();

        /**
         * Directory holding the override copy of the error-threshold YAML file.
         *
         * @return The override directory.
         */
        [[nodiscard]] static std::filesystem::path GetOverrideThresholdsDirectory();
    };

    /**
     * Templated implementation of the DCGM error-threshold class.
     *
     * Production code uses the derived class `DcgmNs::ErrorThresholds::Loader`,
     * which fixes `Deps` to `LoaderDeps`. Unit tests can
     * instantiate this template directly with test dependencies.
     *
     * Not thread-safe. A successful `Load()` replaces all loaded state, so
     * references returned by the accessors must not be retained across it.
     */
    template <typename Deps>
    class Loader
    {
    public:
        Loader() = default;

        explicit Loader(Deps deps) noexcept(std::is_nothrow_move_constructible_v<Deps>)
            : m_deps(std::move(deps))
        {}

        /**
         * Load the thresholds from the DCGM error-threshold YAML file at the given path.
         *
         * Replaces any thresholds loaded by a previous call. On failure no
         * thresholds remain loaded.
         *
         * @param[in] filePath   Path to the YAML file to load.
         *
         * @return DCGM_ST_OK on success.
         *         DCGM_ST_FILE_IO_ERROR when the file cannot be opened.
         *         DCGM_ST_BADPARAM when the YAML is malformed or an entry
         *         contains an unrecognized value.
         *         DCGM_ST_GENERIC_ERROR when a non-YAML exception is thrown
         *         while reading or parsing the file.
         */
        dcgmReturn_t Load(std::string_view filePath);

        /**
         * Look up a single threshold by name.
         *
         * @param[in] name   The `name` field of the desired entry.
         *
         * @return The matching threshold, or `std::nullopt` when no entry
         *         with the given name has been loaded.
         */
        [[nodiscard]] std::optional<Threshold> GetThresholdByName(std::string_view name) const;

        /**
         * Value of a single threshold, looked up by name.
         *
         * A returned 0.0 cannot be told apart from a threshold whose value is 0.0,
         * so callers must validate the names they need once the file is loaded and
         * treat a missing name as a load failure rather than relying on this value.
         *
         * @param[in] name   The `name` field of the desired entry.
         *
         * @return The matching threshold's value, or 0.0 when no entry with the
         *         given name has been loaded. Logs an error in that case.
         */
        [[nodiscard]] double GetThresholdValueByName(std::string_view name) const;

        /**
         * Return every threshold whose `system` matches the given category.
         *
         * @param[in] category   The DCGM error category to match.
         *
         * @return A vector of matching thresholds; empty when no loaded threshold has the given category.
         */
        [[nodiscard]] std::vector<Threshold> GetThresholdsForSystem(dcgmErrorCategory_t category) const;

        /**
         * Provides every threshold loaded from the YAML file.
         *
         * @return Every loaded threshold. Empty until `Load()` succeeds.
         */
        [[nodiscard]] std::vector<Threshold> const &GetAllThresholds() const noexcept
        {
            return m_thresholds;
        }

        /**
         * Provides the checksum computed for the loaded YAML file.
         *
         * The checksum is the 128-bit MurmurHash3 of the file's bytes,
         * formatted as a 32-character lowercase hex string.
         *
         * @return The checksum of the loaded YAML file. Empty until `Load()` succeeds.
         */
        [[nodiscard]] std::string const &GetChecksum() const noexcept
        {
            return m_checksum;
        }

        /**
         * Path of the DCGM error-threshold YAML file to load.
         *
         * @return The value of DCGM_ERROR_THRESHOLDS_FILE when it is set and not
         *         empty; otherwise the path of the file that was found.
         * @return std::nullopt when no file was found.
         */
        [[nodiscard]] std::optional<std::string> GetThresholdsFilePath() const;

    private:
        /**
         * Directories that can hold the error-threshold YAML file.
         *
         * @return The candidate directories.
         */
        [[nodiscard]] std::vector<std::filesystem::path> GetThresholdsSearchPaths() const;

        /**
         * Fixed seed that ensures processes which load the same file bytes
         * independently produce identical checksums.
         */
        static constexpr std::uint32_t c_thresholdChecksumSeed = 0x4443474Du; // ASCII 'D','C','G','M'

        /**
         * Largest DCGM error-threshold YAML file the loader will read.
         */
        static constexpr std::uintmax_t c_maxThresholdFileSize = 10 * 1024 * 1024; // 10MB

        /**
         * DCGM error-threshold YAML file spec.
         */
        static constexpr std::string_view c_thresholdFileSpec = "dcgm-error-thresholds-v1";

        /**
         * YAML keys recognized in the DCGM error-threshold YAML file.
         */
        static constexpr std::string_view c_yamlKeySpec             = "spec";
        static constexpr std::string_view c_yamlKeyVersion          = "version";
        static constexpr std::string_view c_yamlKeyCommonThresholds = "common_thresholds";
        static constexpr std::string_view c_yamlKeyValue            = "value";
        static constexpr std::string_view c_yamlKeyMetadata         = "metadata";
        static constexpr std::string_view c_yamlKeyFieldId          = "field_id";
        static constexpr std::string_view c_yamlKeyFieldIds         = "field_ids";
        static constexpr std::string_view c_yamlKeySystem           = "system";
        static constexpr std::string_view c_yamlKeySeverity         = "severity";

        /**
         * Compile-time table of recognized keywords a threshold entry may
         * use in the YAML, mapped to the typed value each keyword represents.
         */
        template <typename T, std::size_t N>
        using ThresholdKeywordTable = std::array<std::pair<std::string_view, T>, N>;

        /**
         * Builds a keyword table, deducing its size from the entries.
         *
         * @param[in] entries   The keyword/value pairs the table holds.
         *
         * @return The table.
         */
        template <typename T, std::size_t N>
        [[nodiscard]] static constexpr ThresholdKeywordTable<T, N> MakeKeywordTable(
            std::pair<std::string_view, T> const (&entries)[N])
        {
            return std::to_array(entries);
        }

        /**
         * Every DCGM_FI_* field identifier the DCGM error-threshold YAML file may
         * reference, together with its numeric identifier. Extend this list when a
         * new threshold is added to the YAML.
         *
         * Table keys are the exact `DCGM_FI_*` macro spellings.
         */
#define DCGM_THRESHOLD_FIELD_ENTRY(NAME)        \
    std::pair<std::string_view, unsigned short> \
    {                                           \
        #NAME, NAME                             \
    }

        static constexpr auto c_thresholdFieldIds = MakeKeywordTable<unsigned short>({
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_PAGE_RETIRED_PENDING),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_ROW_REMAP_FAILED),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_MEMORY_UNREPAIRABLE),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_INFOROM_VALID),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_THERMAL_VIOLATION),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_POWER_VIOLATION),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_REPLAY_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_SXID_FATAL_ERROR),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_SXID_NON_FATAL_ERROR),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RX_SYMBOL_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RX_PACKET_MALFORMED_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RX_PACKET_DROPPED_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RX_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RX_REMOTE_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RX_GENERAL_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_INTEGRITY_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RECOVERY_EVENT_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_ECC_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RECOVERY_FAILED_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_RECOVERY_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_NVLINK_REPLAY_TOTAL),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_ROW_REMAP_PENDING),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_SRAM_EXCEEDED),
            DCGM_THRESHOLD_FIELD_ENTRY(DCGM_FI_DEV_ECC_MODE),
        });

#undef DCGM_THRESHOLD_FIELD_ENTRY

        /**
         * Every comparison key recognized in a threshold entry, mapped to its
         * enumerator. Extend this list when a new comparison operation is
         * supported.
         */
        static constexpr auto c_thresholdComparisons = MakeKeywordTable<Comparison>({
            { "GT", Comparison::GT },
            { "GTE", Comparison::GTE },
            { "EQ", Comparison::EQ },
            { "NOT_EQ", Comparison::NOT_EQ },
            { "SUM_GTE", Comparison::SUM_GTE },
            { "ANY_GT", Comparison::ANY_GT },
            { "ANY_GTE", Comparison::ANY_GTE },
        });

        /**
         * Whether a comparison is evaluated over a list of fields.
         *
         * @param[in] comparison   The comparison to classify.
         *
         * @return true when the comparison reads its fields from `field_ids`;
         *         false when it reads a single field from `field_id`.
         */
        [[nodiscard]] static constexpr bool ComparesFieldList(Comparison comparison) noexcept
        {
            return comparison == Comparison::SUM_GTE || comparison == Comparison::ANY_GT
                   || comparison == Comparison::ANY_GTE;
        }

        /**
         * Every `system` value recognized in the YAML, mapped to its
         * dcgmErrorCategory_t enumerator.
         */
        static constexpr auto c_thresholdSystems = MakeKeywordTable<dcgmErrorCategory_t>({
            { "memory", DCGM_FR_EC_HARDWARE_MEMORY },
            { "nvlink", DCGM_FR_EC_HARDWARE_NVLINK },
            { "nvswitch", DCGM_FR_EC_HARDWARE_NVSWITCH },
            { "thermal", DCGM_FR_EC_HARDWARE_THERMAL },
            { "power", DCGM_FR_EC_HARDWARE_POWER },
            { "other", DCGM_FR_EC_HARDWARE_OTHER },
        });

        /**
         * Every `severity` value recognized in the YAML, mapped to its
         * dcgmErrorSeverity_t enumerator.
         */
        static constexpr auto c_thresholdSeverities = MakeKeywordTable<dcgmErrorSeverity_t>({
            { "monitor", DCGM_ERROR_MONITOR },
            { "isolate", DCGM_ERROR_ISOLATE },
            { "triage", DCGM_ERROR_TRIAGE },
            { "config", DCGM_ERROR_CONFIG },
            { "reset", DCGM_ERROR_RESET },
            { "none", DCGM_ERROR_NONE },
        });

        /**
         * Look up a keyword in one of the ThresholdKeywordTable instances.
         *
         * @param[in] key     The keyword to match, compared case-sensitively.
         * @param[in] table   The keyword table.
         *
         * @return The mapped value on success, or `std::nullopt` when `key` is not
         *         present in the table.
         */
        template <typename T, std::size_t N>
        static std::optional<T> LookupKeyword(std::string_view key, ThresholdKeywordTable<T, N> const &table);

        /**
         * Read the value of a YAML node.
         *
         * @param[in]  node      The node to read.
         * @param[in]  key       YAML key being read, used in log messages.
         * @param[in]  context   Describes the element holding the key, used in log messages.
         * @param[out] out       The value read on success; unchanged on failure.
         *
         * @return DCGM_ST_OK on success. DCGM_ST_BADPARAM when the node cannot be
         *         converted to T. DCGM_ST_GENERIC_ERROR when a non-YAML exception
         *         is thrown while converting it.
         */
        template <typename T>
        static dcgmReturn_t ReadYamlValue(YAML::Node const &node,
                                          std::string_view key,
                                          std::string_view context,
                                          T &out);

        /**
         * Parse a single threshold entry into a Threshold record.
         *
         * @param[in]  nameNode    YAML key naming the threshold entry.
         * @param[in]  entryNode   YAML node describing the threshold entry.
         * @param[in]  entryIndex  Position of the entry in the threshold mapping.
         * @param[out] threshold   Populated Threshold on success; unspecified on
         *                         failure.
         *
         * @return DCGM_ST_OK on success. DCGM_ST_BADPARAM when the entry is
         *         missing a required key, contains a value of the wrong type, or
         *         contains an unrecognized value.
         */
        static dcgmReturn_t ParseThresholdEntry(YAML::Node const &nameNode,
                                                YAML::Node const &entryNode,
                                                std::size_t entryIndex,
                                                Threshold &threshold);

        /**
         * Read the DCGM error-threshold YAML file at the given path.
         *
         * @param[in]  filePath   Path to the YAML file to read.
         * @param[out] content    File contents on success; unspecified on failure.
         *
         * @return DCGM_ST_OK on success. DCGM_ST_FILE_IO_ERROR when the file
         *         cannot be inspected or read.
         */
        static dcgmReturn_t ReadThresholdFile(std::string_view filePath, std::string &content);

        /**
         * Parse the file contents and locate the mapping of threshold entries.
         *
         * @param[in]  content       Contents of the DCGM error-threshold YAML file.
         * @param[in]  filePath      Path the contents were read from, used in log messages.
         * @param[out] version       The file's `version` field; unspecified on failure.
         * @param[out] entriesNode   Mapping of threshold names to entries on success; unspecified on failure.
         *
         * @return DCGM_ST_OK on success. DCGM_ST_BADPARAM when the YAML is
         *         malformed or the top-level structure is not as expected.
         *         DCGM_ST_GENERIC_ERROR when a non-YAML exception is thrown while
         *         parsing it.
         */
        static dcgmReturn_t ParseThresholdYaml(std::string const &content,
                                               std::string_view filePath,
                                               std::string &version,
                                               YAML::Node &entriesNode);

        /**
         * Parse every entry in the mapping into the given containers.
         *
         * @param[in]  entriesNode   Mapping of threshold names to entries.
         * @param[in]  filePath      Path the entries were read from, used in log messages.
         * @param[out] thresholds    Parsed thresholds, appended in file order.
         * @param[out] nameToIndex   Threshold name to its index in `thresholds`; unspecified on failure.
         *
         * @return DCGM_ST_OK on success, or the status of the first entry that
         *         could not be parsed.
         */
        static dcgmReturn_t CollectThresholdEntries(YAML::Node const &entriesNode,
                                                    std::string_view filePath,
                                                    std::vector<Threshold> &thresholds,
                                                    std::map<std::string, std::size_t, std::less<>> &nameToIndex);

        /**
         * Compute the checksum of the file contents.
         *
         * @param[in] content   Contents of the DCGM error-threshold YAML file.
         *
         * @return Lowercase hex string with no `0x` prefix.
         */
        static std::string ComputeFileChecksum(std::string const &content);

        [[no_unique_address]] Deps m_deps;
        std::vector<Threshold> m_thresholds;
        std::map<std::string, std::size_t, std::less<>> m_thresholdsByName;
        std::string m_checksum;
    };

} // namespace detail

extern template class detail::Loader<detail::LoaderDeps>;

/**
 * Production loader for the DCGM error-threshold YAML file.
 */
using Loader = detail::Loader<detail::LoaderDeps>;

} // namespace DcgmNs::ErrorThresholds

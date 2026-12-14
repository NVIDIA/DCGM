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

#include <DcgmErrorThresholds.hpp>
#include <DcgmErrorThresholds.inl>

#include <ScopedEnvVars.hpp>
#include <TempDir.hpp>
#include <TempFile.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace
{

using DcgmNs::ErrorThresholds::Comparison;

class DcgmErrorThresholdsTestFixture
{
protected:
    /**
     * Absolute path to a test YAML file under thresholds_yaml/.
     */
    static std::string YamlPath(std::string_view fileName)
    {
        return std::string(TEST_THRESHOLDS_YAML_DIR) + "/" + std::string(fileName);
    }

    DcgmNs::ErrorThresholds::Loader loader;
};

/**
 * Test dependencies that place the searched directories anywhere the test chooses.
 */
struct TestLoaderDeps
{
    std::filesystem::path moduleDir;
    std::filesystem::path defaultDir;
    std::filesystem::path overrideDir;

    [[nodiscard]] std::filesystem::path GetCurrentModuleDirectory() const
    {
        return moduleDir;
    }

    [[nodiscard]] std::filesystem::path GetDefaultThresholdsDirectory() const
    {
        return defaultDir;
    }

    [[nodiscard]] std::filesystem::path GetOverrideThresholdsDirectory() const
    {
        return overrideDir;
    }
};

using TestLoader = DcgmNs::ErrorThresholds::detail::Loader<TestLoaderDeps>;

class DcgmErrorThresholdsPathTestFixture
{
protected:
    static TempFile CreateThresholdsFile(std::filesystem::path const &directory)
    {
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        REQUIRE_FALSE(error);

        return TempFile::Fixed(directory / std::string(DcgmNs::ErrorThresholds::c_defaultFileName), "version: '1.0'\n");
    }

    [[nodiscard]] TestLoader MakeLoader(std::filesystem::path moduleDir) const
    {
        return TestLoader { TestLoaderDeps { std::move(moduleDir), defaultDir, overrideDir } };
    }

    TempDir tempDir                   = TempDir::Random("dcgm-thresholds-");
    std::filesystem::path packageDir  = tempDir.Path() / "package";
    std::filesystem::path defaultDir  = tempDir.Path() / "default";
    std::filesystem::path overrideDir = tempDir.Path() / "override";
    ScopedEnvVars envVars { DcgmNs::ErrorThresholds::c_fileEnvVar, std::nullopt };
};

} // namespace

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: Load populates the threshold from a single-entry YAML file")
{
    GIVEN("a valid single-entry YAML file")
    {
        WHEN("Load is called")
        {
            auto const loadStatus = loader.Load(YamlPath("single_entry.yaml"));

            THEN("Load returns DCGM_ST_OK and the threshold is available")
            {
                REQUIRE(loadStatus == DCGM_ST_OK);
                REQUIRE(loader.GetAllThresholds().size() == 1);

                auto const &threshold = loader.GetAllThresholds().front();
                CHECK(threshold.name == "volatile_dbe");
                CHECK(threshold.value == 42.0);
                CHECK(threshold.comparison == Comparison::GT);
                CHECK(threshold.system == DCGM_FR_EC_HARDWARE_MEMORY);
                CHECK(threshold.severity == DCGM_ERROR_ISOLATE);
                REQUIRE(threshold.fieldIds.size() == 1);
                CHECK(threshold.fieldIds.front() == DCGM_FI_DEV_ECC_DBE_VOL_TOTAL);
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture,
                "Loader: Load populates a threshold for every entry in a multi-entry YAML file")
{
    GIVEN("a valid multi-entry YAML file")
    {
        WHEN("Load is called")
        {
            REQUIRE(loader.Load(YamlPath("multi_entry.yaml")) == DCGM_ST_OK);

            THEN("every entry is available as a threshold")
            {
                REQUIRE(loader.GetAllThresholds().size() == 3);
                CHECK(loader.GetThresholdByName("volatile_dbe_memory").has_value());
                CHECK(loader.GetThresholdByName("volatile_dbe_nvlink").has_value());
                CHECK(loader.GetThresholdByName("volatile_dbe_nvswitch").has_value());
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: GetThresholdByName returns nullopt for unknown names")
{
    GIVEN("a loader that has loaded a single-entry YAML file")
    {
        REQUIRE(loader.Load(YamlPath("single_entry.yaml")) == DCGM_ST_OK);

        WHEN("a name that was not loaded is looked up")
        {
            auto const result = loader.GetThresholdByName("no_such_threshold");

            THEN("the lookup returns nullopt")
            {
                CHECK_FALSE(result.has_value());
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: GetThresholdsForSystem returns only matching thresholds")
{
    GIVEN("a loader that has loaded a multi-entry YAML file with three distinct systems")
    {
        REQUIRE(loader.Load(YamlPath("multi_entry.yaml")) == DCGM_ST_OK);

        WHEN("thresholds for a category present in the YAML file are requested")
        {
            auto const memoryThresholds   = loader.GetThresholdsForSystem(DCGM_FR_EC_HARDWARE_MEMORY);
            auto const nvlinkThresholds   = loader.GetThresholdsForSystem(DCGM_FR_EC_HARDWARE_NVLINK);
            auto const nvswitchThresholds = loader.GetThresholdsForSystem(DCGM_FR_EC_HARDWARE_NVSWITCH);

            THEN("only thresholds with the matching system are returned")
            {
                REQUIRE(memoryThresholds.size() == 1);
                CHECK(memoryThresholds.front().name == "volatile_dbe_memory");

                REQUIRE(nvlinkThresholds.size() == 1);
                CHECK(nvlinkThresholds.front().name == "volatile_dbe_nvlink");

                REQUIRE(nvswitchThresholds.size() == 1);
                CHECK(nvswitchThresholds.front().name == "volatile_dbe_nvswitch");
            }
        }

        WHEN("thresholds for a category not present in the YAML file are requested")
        {
            auto const otherThresholds = loader.GetThresholdsForSystem(DCGM_FR_EC_HARDWARE_OTHER);

            THEN("the result is empty")
            {
                CHECK(otherThresholds.empty());
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: Load rejects a YAML file it cannot use")
{
    auto const [caseName, fileName, expectedStatus] = GENERATE(table<char const *, char const *, dcgmReturn_t>({
        { "file cannot be read", "does_not_exist.yaml", DCGM_ST_FILE_IO_ERROR },
        { "file is a symlink", "invalid_symlink.yaml", DCGM_ST_FILE_IO_ERROR },
        { "malformed YAML", "invalid_malformed.yaml", DCGM_ST_BADPARAM },
        { "empty file", "invalid_empty_file.yaml", DCGM_ST_BADPARAM },
        { "spec is missing", "invalid_missing_spec.yaml", DCGM_ST_BADPARAM },
        { "spec is not recognized", "invalid_unknown_spec.yaml", DCGM_ST_BADPARAM },
        { "spec is not a string", "invalid_spec_not_string.yaml", DCGM_ST_BADPARAM },
        { "version is missing", "invalid_missing_version.yaml", DCGM_ST_BADPARAM },
        { "version is empty", "invalid_empty_version.yaml", DCGM_ST_BADPARAM },
        { "version is not a string", "invalid_version_not_string.yaml", DCGM_ST_BADPARAM },
        { "root is not a mapping", "invalid_root_not_mapping.yaml", DCGM_ST_BADPARAM },
        { "missing common_thresholds key", "invalid_missing_common_thresholds.yaml", DCGM_ST_BADPARAM },
        { "common_thresholds is not a mapping", "invalid_common_thresholds_not_mapping.yaml", DCGM_ST_BADPARAM },
        { "entry is not a mapping", "invalid_entry_not_mapping.yaml", DCGM_ST_BADPARAM },
        { "entry missing metadata", "invalid_missing_metadata.yaml", DCGM_ST_BADPARAM },
        { "entry name is empty", "invalid_empty_name.yaml", DCGM_ST_BADPARAM },
        { "entry name is not a scalar", "invalid_name_not_scalar.yaml", DCGM_ST_BADPARAM },
        { "entry missing comparison", "invalid_missing_comparison.yaml", DCGM_ST_BADPARAM },
        { "entry has more than one comparison", "invalid_multiple_comparisons.yaml", DCGM_ST_BADPARAM },
        { "comparison is not a string", "invalid_comparison_not_string.yaml", DCGM_ST_BADPARAM },
        { "unknown comparison", "invalid_unknown_comparison.yaml", DCGM_ST_BADPARAM },
        { "comparison in another letter case", "invalid_comparison_wrong_case.yaml", DCGM_ST_BADPARAM },
        { "comparison is not a mapping", "invalid_condition_not_mapping.yaml", DCGM_ST_BADPARAM },
        { "comparison missing value", "invalid_missing_value.yaml", DCGM_ST_BADPARAM },
        { "value is not a number", "invalid_value_not_a_number.yaml", DCGM_ST_BADPARAM },
        { "value is NaN", "invalid_value_nan.yaml", DCGM_ST_BADPARAM },
        { "value is infinite", "invalid_value_inf.yaml", DCGM_ST_BADPARAM },
        { "single-field comparison missing field_id", "invalid_missing_field_id.yaml", DCGM_ST_BADPARAM },
        { "field_id is not a scalar", "invalid_field_id_not_scalar.yaml", DCGM_ST_BADPARAM },
        { "unknown field identifier", "invalid_unknown_field_id.yaml", DCGM_ST_BADPARAM },
        { "field identifier in another letter case", "invalid_field_id_wrong_case.yaml", DCGM_ST_BADPARAM },
        { "multi-field comparison missing field_ids", "invalid_missing_field_ids.yaml", DCGM_ST_BADPARAM },
        { "field_ids is not a list", "invalid_field_ids_not_sequence.yaml", DCGM_ST_BADPARAM },
        { "field_ids is empty", "invalid_empty_field_ids.yaml", DCGM_ST_BADPARAM },
        { "field_ids lists one field", "invalid_single_field_ids.yaml", DCGM_ST_BADPARAM },
        { "field_ids repeats a field", "invalid_duplicate_field_ids.yaml", DCGM_ST_BADPARAM },
        { "field_ids element is not a string", "invalid_field_ids_element_not_string.yaml", DCGM_ST_BADPARAM },
        { "metadata is not a mapping", "invalid_metadata_not_mapping.yaml", DCGM_ST_BADPARAM },
        { "metadata missing system", "invalid_missing_system.yaml", DCGM_ST_BADPARAM },
        { "metadata missing severity", "invalid_missing_severity.yaml", DCGM_ST_BADPARAM },
        { "unknown system value", "invalid_unknown_system.yaml", DCGM_ST_BADPARAM },
        { "system in another letter case", "invalid_system_wrong_case.yaml", DCGM_ST_BADPARAM },
        { "unknown severity value", "invalid_unknown_severity.yaml", DCGM_ST_BADPARAM },
        { "severity in another letter case", "invalid_severity_wrong_case.yaml", DCGM_ST_BADPARAM },
        { "duplicate threshold names", "invalid_duplicate_names.yaml", DCGM_ST_BADPARAM },
    }));
    CAPTURE(caseName);

    CHECK(loader.Load(YamlPath(fileName)) == expectedStatus);
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: a failed Load leaves no thresholds loaded")
{
    GIVEN("a loader that has successfully loaded a YAML file")
    {
        REQUIRE(loader.Load(YamlPath("single_entry.yaml")) == DCGM_ST_OK);
        REQUIRE(loader.GetAllThresholds().size() == 1);

        WHEN("a later Load fails")
        {
            REQUIRE(loader.Load(YamlPath("invalid_malformed.yaml")) != DCGM_ST_OK);

            THEN("nothing from the earlier file remains")
            {
                CHECK(loader.GetAllThresholds().empty());
                CHECK(loader.GetChecksum().empty());
                CHECK_FALSE(loader.GetThresholdByName("volatile_dbe").has_value());
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: GetChecksum identifies the loaded YAML file contents")
{
    GIVEN("a loader that has loaded a single-entry YAML file")
    {
        REQUIRE(loader.Load(YamlPath("single_entry.yaml")) == DCGM_ST_OK);
        auto const checksum = loader.GetChecksum();

        THEN("the checksum is a 32-character lowercase hex string")
        {
            REQUIRE(checksum.size() == DcgmNs::ErrorThresholds::c_checksumLength);
            CHECK(checksum.find_first_not_of("0123456789abcdef") == std::string::npos);
        }

        THEN("loading the same YAML file again yields the same checksum")
        {
            DcgmNs::ErrorThresholds::Loader other;
            REQUIRE(other.Load(YamlPath("single_entry.yaml")) == DCGM_ST_OK);
            CHECK(other.GetChecksum() == checksum);
        }

        THEN("loading a YAML file with different contents yields a different checksum")
        {
            DcgmNs::ErrorThresholds::Loader other;
            REQUIRE(other.Load(YamlPath("multi_entry.yaml")) == DCGM_ST_OK);
            CHECK(other.GetChecksum() != checksum);
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: Load accepts a YAML file that declares no thresholds")
{
    GIVEN("a YAML file with an empty common_thresholds list")
    {
        THEN("Load succeeds and no thresholds are available")
        {
            REQUIRE(loader.Load(YamlPath("empty_thresholds.yaml")) == DCGM_ST_OK);
            CHECK(loader.GetAllThresholds().empty());
        }
    }
}

SCENARIO("Loader: Load accepts the default YAML file")
{
    GIVEN("the default error_thresholds.yaml")
    {
        auto const defaultYaml
            = std::filesystem::path(DEFAULT_THRESHOLDS_YAML_DIR) / DcgmNs::ErrorThresholds::c_defaultFileName;
        DcgmNs::ErrorThresholds::Loader loader;

        THEN("Load succeeds")
        {
            REQUIRE(loader.Load(defaultYaml.string()) == DCGM_ST_OK);
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsPathTestFixture,
                "Loader: GetThresholdsFilePath honors the override environment variable")
{
    constexpr char const *c_envOverridePath = "/tmp/custom_thresholds.yaml";

    auto const thresholdsFile = CreateThresholdsFile(defaultDir);

    GIVEN("the override environment variable is unset")
    {
        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the file found in the search paths is returned")
            {
                CHECK(filePath == thresholdsFile.Path().string());
            }
        }
    }

    GIVEN("the override environment variable names a file")
    {
        ScopedEnvVars envVars(DcgmNs::ErrorThresholds::c_fileEnvVar, c_envOverridePath);

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the environment variable override is returned instead of the file in the search paths")
            {
                CHECK(filePath == c_envOverridePath);
            }
        }
    }

    GIVEN("the override environment variable is set but empty")
    {
        ScopedEnvVars envVars(DcgmNs::ErrorThresholds::c_fileEnvVar, "");

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the file found in the search paths is returned")
            {
                CHECK(filePath == thresholdsFile.Path().string());
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsPathTestFixture,
                "Loader: GetThresholdsFilePath locates the YAML file relative to the module")
{
    GIVEN("the file is below the package root and the module is two directories below it")
    {
        auto const thresholdsFile
            = CreateThresholdsFile(packageDir / std::string(DcgmNs::ErrorThresholds::c_relativeDirectory));

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib/x86_64-linux-gnu").GetThresholdsFilePath();

            THEN("the file below the package root is returned")
            {
                CHECK(filePath == thresholdsFile.Path().string());
            }
        }
    }

    GIVEN("the file is below the package root and the module is one directory below it")
    {
        auto const thresholdsFile
            = CreateThresholdsFile(packageDir / std::string(DcgmNs::ErrorThresholds::c_relativeDirectory));

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the file below the package root is returned")
            {
                CHECK(filePath == thresholdsFile.Path().string());
            }
        }
    }

    GIVEN("the file is present only in the default directory")
    {
        auto const thresholdsFile = CreateThresholdsFile(defaultDir);

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the default path is returned")
            {
                CHECK(filePath == thresholdsFile.Path().string());
            }
        }
    }

    GIVEN("the module location cannot be determined")
    {
        auto const thresholdsFile = CreateThresholdsFile(defaultDir);

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader({}).GetThresholdsFilePath();

            THEN("the default path is returned")
            {
                CHECK(filePath == thresholdsFile.Path().string());
            }
        }
    }

    GIVEN("the file is present nowhere")
    {
        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("no path is returned")
            {
                CHECK_FALSE(filePath.has_value());
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsPathTestFixture,
                "Loader: GetThresholdsFilePath prefers the override directory over the installed file")
{
    auto const overrideFile = CreateThresholdsFile(overrideDir);

    GIVEN("the file is present in the override directory and below the package root")
    {
        auto const packageFile
            = CreateThresholdsFile(packageDir / std::string(DcgmNs::ErrorThresholds::c_relativeDirectory));

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the file in the override directory is returned")
            {
                CHECK(filePath == overrideFile.Path().string());
            }
        }
    }

    GIVEN("the file is present in the override directory and in the default directory")
    {
        auto const defaultFile = CreateThresholdsFile(defaultDir);

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the file in the override directory is returned")
            {
                CHECK(filePath == overrideFile.Path().string());
            }
        }
    }

    GIVEN("the file is present in the override directory and the override environment variable names a file")
    {
        constexpr char const *c_envOverridePath = "/tmp/custom_thresholds.yaml";

        ScopedEnvVars envVars(DcgmNs::ErrorThresholds::c_fileEnvVar, c_envOverridePath);

        WHEN("the file path is resolved")
        {
            auto const filePath = MakeLoader(packageDir / "lib64").GetThresholdsFilePath();

            THEN("the environment variable override is returned instead of the file in the override directory")
            {
                CHECK(filePath == c_envOverridePath);
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: Load recognizes every comparison the schema declares")
{
    GIVEN("a YAML file using each comparison keyword")
    {
        WHEN("it is loaded")
        {
            REQUIRE(loader.Load(YamlPath("all_comparisons.yaml")) == DCGM_ST_OK);

            THEN("each keyword maps to its enumerator")
            {
                using DcgmNs::ErrorThresholds::Comparison;

                auto comparisonOf = [this](std::string_view name) {
                    auto const threshold = loader.GetThresholdByName(name);
                    REQUIRE(threshold.has_value());
                    return threshold->comparison;
                };

                CHECK(comparisonOf("comparison_gt") == Comparison::GT);
                CHECK(comparisonOf("comparison_gte") == Comparison::GTE);
                CHECK(comparisonOf("comparison_eq") == Comparison::EQ);
                CHECK(comparisonOf("comparison_not_eq") == Comparison::NOT_EQ);
                CHECK(comparisonOf("comparison_sum_gte") == Comparison::SUM_GTE);
                CHECK(comparisonOf("comparison_any_gt") == Comparison::ANY_GT);
                CHECK(comparisonOf("comparison_any_gte") == Comparison::ANY_GTE);
            }

            THEN("a multi-field comparison keeps its fields in the listed order")
            {
                auto const threshold = loader.GetThresholdByName("comparison_sum_gte");
                REQUIRE(threshold.has_value());
                CHECK(threshold->fieldIds
                      == std::vector<unsigned short> { DCGM_FI_DEV_PAGE_RETIRED_DBE_TOTAL,
                                                       DCGM_FI_DEV_PAGE_RETIRED_SBE_TOTAL });
            }
        }
    }
}

SCENARIO_METHOD(DcgmErrorThresholdsTestFixture, "Loader: GetThresholdValueByName reports a loaded threshold's value")
{
    constexpr std::string_view c_loadedName  = "volatile_dbe";
    constexpr double c_expectedValue         = 42.0;
    constexpr std::string_view c_unknownName = "no_such_threshold";

    GIVEN("a loader that has loaded a single-entry YAML file")
    {
        REQUIRE(loader.Load(YamlPath("single_entry.yaml")) == DCGM_ST_OK);

        WHEN("a loaded name is looked up")
        {
            auto const value = loader.GetThresholdValueByName(c_loadedName);

            THEN("the entry's value is returned")
            {
                CHECK(value == c_expectedValue);
            }
        }

        WHEN("a name that was not loaded is looked up")
        {
            auto const value = loader.GetThresholdValueByName(c_unknownName);

            THEN("zero is returned")
            {
                CHECK(value == 0.0);
            }
        }
    }
}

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

#include <DcgmLogging.h>
#include <DcgmPolicyNotificationRouter.h>
#include <DcgmPolicyPersistent.h>
#include <DcgmPolicyRegistry.h>
#include <DcgmSettings.h>
#include <ScopedEnvVars.hpp>
#include <TempDir.hpp>

#include <catch2/catch_all.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

// Test helper: snapshot all policies from the registry.
static std::vector<DcgmPolicy> GetAllPoliciesOrFail(DcgmPolicyRegistry &registry)
{
    std::vector<DcgmPolicy> policies;
    (void)registry.GetAllPolicies(std::back_inserter(policies));
    std::sort(policies.begin(), policies.end(), [](DcgmPolicy const &a, DcgmPolicy const &b) {
        return a.GetFieldId() < b.GetFieldId();
    });
    return policies;
}

/**
 * Test fixture for DcgmPolicyPersistence tests
 */
class TestPolicyPersistence
{
public:
    // clang-format off
    static constexpr std::string_view VALID_POLICIES_YAML = R"(policies:
  - fieldId: 150
    name: "GPU Temperature Warning"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities:
      GPU:
        componentUuids: ["GPU-0", "GPU-1", "GPU-2", "GPU-3"]
    channels: ["CONSOLE", "FILE"]
    status: "ENABLED"
    rateLimitSeconds: 60

  - fieldId: 155
    name: "Power Limit Exceeded"
    operator: "GREATER_THAN"
    threshold: 300.0
    entities:
      GPU:
        all: true
    channels: ["CONSOLE", "CALLBACK"]
    status: "ENABLED"
    rateLimitSeconds: 30
)";
    // clang-format on

    DcgmPolicyRegistry m_registry;

    TestPolicyPersistence()
        : m_tempDir(TempDir::Random("dcgm_policy_test_"))
        , m_testDir(m_tempDir.Path())
        , m_testFile(m_testDir / "test_policies.yaml")
    {
        // Permit the /tmp scratch area for tests via the allowed-directories override
        m_env.Add("DCGM_POLICY_ALLOWED_DIRS", "/tmp");
    }

    std::filesystem::path CreateValidYamlFile(std::filesystem::path const &path = {})
    {
        std::filesystem::path filePath = path.empty() ? m_testFile : path;

        std::ofstream file(filePath);
        file << VALID_POLICIES_YAML;
        file.close();
        return filePath;
    }

    std::filesystem::path CreateMalformedYamlFile()
    {
        std::ofstream file(m_testFile);
        file << "policies:\n  - fieldId: invalid_value\n";
        file.close();
        return m_testFile;
    }

    TempDir m_tempDir;
    std::filesystem::path m_testDir;
    std::filesystem::path m_testFile;
    ScopedEnvVars m_env;
};

class DcgmPolicyPersistenceTestFixture : public TestPolicyPersistence
{};

TEST_CASE("DcgmPolicyPersistence")
{
    SECTION("Path resolution")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence defaultPersistence(fixture.m_registry);
        REQUIRE(defaultPersistence.GetConfigPath()
                == std::filesystem::path("/etc/datacenter-gpu-manager-4/policies.yaml"));

        DcgmPolicyPersistence constructorPersistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(constructorPersistence.GetConfigPath() == fixture.m_testFile);

        REQUIRE(defaultPersistence.SetConfigPath(fixture.m_testFile) == DCGM_ST_OK);
        REQUIRE(defaultPersistence.GetConfigPath() == fixture.m_testFile);

        fixture.m_env.Add("DCGM_POLICY_CONFIG_PATH", fixture.m_testFile.string());
        DcgmPolicyPersistence envPersistence(fixture.m_registry);
        REQUIRE(envPersistence.GetConfigPath() == fixture.m_testFile);
    }

    SECTION("Path validation - allowed directories")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence tmpPersistence(fixture.m_registry, "/tmp/test.yaml");
        REQUIRE(tmpPersistence.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
        // Paths under allowed directories should fail only because the files don't exist
        std::array<std::string_view, 2> const allowedDirs
            = { "/etc/datacenter-gpu-manager-4/", "/var/log/nvidia-dcgm/" };
        for (auto const &dir : allowedDirs)
        {
            DcgmPolicyPersistence persistence(fixture.m_registry, std::filesystem::path(dir) / "test.yaml");
            REQUIRE(persistence.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
        }
    }

    SECTION("Path validation - disallowed directories")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence etcPersistence(fixture.m_registry, "/etc/passwd");
        REQUIRE(etcPersistence.LoadPolicies() == DCGM_ST_BADPARAM);

        DcgmPolicyPersistence homePersistence(fixture.m_registry, "/home/user/test.yaml");
        REQUIRE(homePersistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Violation file YAML settings - empty when unconfigured")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        auto const yaml = persistence.GetViolationFileYamlSettings();

        CHECK_FALSE(yaml.path.has_value());
        CHECK_FALSE(yaml.maxBytes.has_value());
        CHECK_FALSE(yaml.maxBackups.has_value());

        auto const config = DcgmPolicyResolveViolationFileConfig(yaml.path, yaml.maxBytes, yaml.maxBackups);
        CHECK(config.path == std::filesystem::path("/var/log/nvidia-dcgm/policy-violations.jsonl"));
        CHECK(config.maxBytes == 10UL * 1024 * 1024);
        CHECK(config.maxBackups == 5);
        CHECK_FALSE(config.pathIsExplicit);
    }

    SECTION("Violation file resolve - environment overrides YAML")
    {
        TestPolicyPersistence fixture;
        std::filesystem::path const envPath { "/tmp/violations.log" };
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_PATH", envPath.native());
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_MAX_BYTES", "4096");
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_MAX_BACKUPS", "2");

        auto const config = DcgmPolicyResolveViolationFileConfig(std::nullopt, std::nullopt, std::nullopt);

        CHECK(config.path == envPath);
        CHECK(config.maxBytes == 4096);
        CHECK(config.maxBackups == 2);
        CHECK(config.pathIsExplicit);
    }

    SECTION("Violation file resolve - size-only env override is explicit")
    {
        TestPolicyPersistence fixture;
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_MAX_BYTES", "2048");

        auto const config = DcgmPolicyResolveViolationFileConfig(std::nullopt, std::nullopt, std::nullopt);

        CHECK(config.path == std::filesystem::path("/var/log/nvidia-dcgm/policy-violations.jsonl"));
        CHECK(config.maxBytes == 2048);
        CHECK(config.maxBackups == 5);
        CHECK(config.pathIsExplicit);
    }

    SECTION("Violation file resolve - rejects signed size env values")
    {
        TestPolicyPersistence fixture;
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_MAX_BYTES", "-1");

        auto const config = DcgmPolicyResolveViolationFileConfig(std::nullopt, std::nullopt, std::nullopt);

        CHECK(config.maxBytes == 10UL * 1024 * 1024);
        CHECK_FALSE(config.pathIsExplicit);
    }

    SECTION("Violation file resolve - environment wins over YAML path")
    {
        TestPolicyPersistence fixture;
        std::filesystem::path const yamlPath { "/tmp/from-yaml.log" };
        std::filesystem::path const envPath { "/tmp/from-env.log" };

        // YAML path must lose to the environment so operators can override without editing the file.
        {
            std::ofstream yamlFile(fixture.m_testFile);
            yamlFile << "schema_version: 1\n"
                        "violation_file:\n"
                        "  path: \""
                     << yamlPath.native()
                     << "\"\n"
                        "policies: []\n";
        }
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_PATH", envPath.native());
        fixture.m_env.Add("DCGM_POLICY_VIOLATION_FILE_MAX_BYTES", "8192");

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto const yaml   = persistence.GetViolationFileYamlSettings();
        auto const config = DcgmPolicyResolveViolationFileConfig(yaml.path, yaml.maxBytes, yaml.maxBackups);
        CHECK(config.path == envPath);
        CHECK(config.maxBytes == 8192);
        CHECK(config.maxBackups == 5);
        CHECK(yaml.path == yamlPath);
    }

    SECTION("Violation file configuration - survives a policy save")
    {
        TestPolicyPersistence fixture;
        std::filesystem::path const keptPath { "/tmp/keep-me.log" };

        {
            std::ofstream yamlFile(fixture.m_testFile);
            yamlFile << "schema_version: 1\n"
                        "violation_file:\n"
                        "  path: \""
                     << keptPath.native()
                     << "\"\n"
                        "  max_size_bytes: 2048\n"
                        "  max_backups: 4\n"
                        "policies: []\n";
        }

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);

        // Saving a policy change rewrites the whole file; the log block must not be dropped.
        DcgmPolicyPersistence reloaded(fixture.m_registry, fixture.m_testFile);
        REQUIRE(reloaded.LoadPolicies() == DCGM_ST_OK);

        auto const yaml = reloaded.GetViolationFileYamlSettings();
        REQUIRE(yaml.path.has_value());
        CHECK(*yaml.path == keptPath);
        REQUIRE(yaml.maxBytes.has_value());
        CHECK(*yaml.maxBytes == 2048);
        REQUIRE(yaml.maxBackups.has_value());
        CHECK(*yaml.maxBackups == 4);
    }

    SECTION("Violation file configuration - malformed settings fall back without failing the load")
    {
        TestPolicyPersistence fixture;

        std::ofstream(fixture.m_testFile) << R"(schema_version: 1
violation_file:
  path: ""
  max_size_bytes: "not-a-number"
policies: []
)";

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto const yaml = persistence.GetViolationFileYamlSettings();
        CHECK_FALSE(yaml.path.has_value());
        CHECK_FALSE(yaml.maxBytes.has_value());

        auto const config = DcgmPolicyResolveViolationFileConfig(yaml.path, yaml.maxBytes, yaml.maxBackups);
        CHECK(config.path == std::filesystem::path("/var/log/nvidia-dcgm/policy-violations.jsonl"));
        CHECK(config.maxBytes == 10UL * 1024 * 1024);
    }

    SECTION("Path validation - directory traversal attacks")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence etcTraversal(fixture.m_registry, "/tmp/../etc/passwd");
        REQUIRE(etcTraversal.LoadPolicies() == DCGM_ST_BADPARAM);

        DcgmPolicyPersistence rootTraversal(fixture.m_registry, "/tmp/../../root/.ssh/id_rsa");
        REQUIRE(rootTraversal.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Load policies successfully - verifies fields, operators and channels")
    {
        TestPolicyPersistence fixture;

        fixture.CreateValidYamlFile();
        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 2);
        REQUIRE(policies[0].GetFieldId() == 150);
        REQUIRE(policies[0].GetThreshold() == 85.0f);
        REQUIRE(policies[0].GetPolicyOperator() == DCGM_POLICY_OP_GT);
        REQUIRE(policies[0].GetEntities().size() == 4);
        REQUIRE(policies[1].GetFieldId() == 155);
        REQUIRE(policies[1].GetEntities().empty());

        unsigned int channelMask = policies[0].GetChannelMask();
        REQUIRE((channelMask & DCGM_POLICY_CHANNEL_CONSOLE) != 0);
        REQUIRE((channelMask & DCGM_POLICY_CHANNEL_FILE) != 0);
        REQUIRE(channelMask == (DCGM_POLICY_CHANNEL_CONSOLE | DCGM_POLICY_CHANNEL_FILE));
    }

    SECTION("Load policies rejects out-of-range field ID")
    {
        TestPolicyPersistence fixture;
        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 65536
    name: "Out of Range"
    operator: "GREATER_THAN"
    threshold: 70.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Load policies - file not found")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testDir / "nonexistent.yaml");
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
    }

    SECTION("Load policies - malformed YAML")
    {
        TestPolicyPersistence fixture;

        fixture.CreateMalformedYamlFile();
        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Load policies - unsupported entity group")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Unsupported Entity Group"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities:
      NVSWITCH:
        componentUuids: ["GPU-0"]
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Load policies - rejects invalid grouped entity selectors")
    {
        struct TestCase
        {
            std::string_view description;
            std::string_view entities;
        };
        constexpr std::array<TestCase, 9> testCases = {
            TestCase { "empty entities map", "    entities: {}\n" },
            TestCase { "all false", "    entities: { GPU: { all: false } }\n" },
            TestCase { "all quoted true", "    entities: { GPU: { all: \"true\" } }\n" },
            TestCase { "all yes", "    entities: { GPU: { all: yes } }\n" },
            TestCase { "all on", "    entities: { GPU: { all: on } }\n" },
            TestCase { "empty UUID list", "    entities: { GPU: { componentUuids: [] } }\n" },
            TestCase { "both selectors", "    entities: { GPU: { all: true, componentUuids: [GPU-0] } }\n" },
            TestCase { "duplicate UUIDs", "    entities: { GPU: { componentUuids: [GPU-0, GPU-0] } }\n" },
            TestCase { "unknown selector", "    entities: { GPU: { unexpected: true } }\n" },
        };

        for (auto const &testCase : testCases)
        {
            DYNAMIC_SECTION(testCase.description)
            {
                TestPolicyPersistence fixture;
                std::ofstream file(fixture.m_testFile);
                file << R"(schema_version: 2
policies:
  - fieldId: 150
    name: "Invalid Grouped Selector"
    operator: "GREATER_THAN"
    threshold: 85.0
)" << testCase.entities
                     << R"(    channels: ["CONSOLE"]
    status: "ENABLED"
)";
                file.close();

                DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
                REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
                REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
            }
        }
    }

    SECTION("Load policies - preserves double precision threshold")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Precise Threshold"
    operator: "GREATER_THAN"
    threshold: 300.123456789
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        DcgmPolicyParseStats parseStats;
        REQUIRE(persistence.LoadPolicies(false, &parseStats) == DCGM_ST_OK);

        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        REQUIRE(policies[0].GetThreshold() == Catch::Approx(300.123456789));
        REQUIRE(parseStats.parsedCount == 1);
        REQUIRE(parseStats.skippedCount == 0);
    }

    SECTION("Load policies - malformed policy node rejects file with invalid entries")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - name: "Missing Field ID"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60

  - fieldId: 155
    name: "Power Limit Exceeded"
    operator: "GREATER_THAN"
    threshold: 300.0
    entities: []
    channels: ["CONSOLE", "CALLBACK"]
    status: "ENABLED"
    rateLimitSeconds: 30
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        DcgmPolicyParseStats parseStats;
        REQUIRE(persistence.LoadPolicies(false, &parseStats) == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
        REQUIRE(parseStats.parsedCount == 1);
        REQUIRE(parseStats.skippedCount == 1);
    }

    SECTION("Load policies - missing entities key means all GPUs")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "GPU Temperature Warning"
    operator: "GREATER_THAN"
    threshold: 85.0
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        REQUIRE(policies[0].GetEntities().empty());
    }

    SECTION("Load policies - symlink rejection")
    {
        TestPolicyPersistence fixture;

        fixture.CreateValidYamlFile();
        std::filesystem::path symlinkPath = fixture.m_testDir / "symlink.yaml";
        std::filesystem::create_symlink(fixture.m_testFile, symlinkPath);

        DcgmPolicyPersistence persistence(fixture.m_registry, symlinkPath);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
    }

    SECTION("Load policies - FIFO rejection")
    {
        TestPolicyPersistence fixture;

        REQUIRE(mkfifo(fixture.m_testFile.c_str(), 0600) == 0);

        // No writer ever attaches; O_NONBLOCK on the open keeps this from blocking.
        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
    }

    SECTION("Load policies - directory rejection")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testDir);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
    }

    SECTION("Load policies - oversized file rejection")
    {
        TestPolicyPersistence fixture;

        fixture.CreateValidYamlFile();
        // 10 MB + 1 byte, matching MAX_CONFIG_FILE_SIZE in DcgmPolicyPersistent.cpp; sparse so it is fast.
        REQUIRE(truncate(fixture.m_testFile.c_str(), 10 * 1024 * 1024 + 1) == 0);

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Load policies - oversized trailing content after first document is rejected")
    {
        TestPolicyPersistence fixture;

        // A small valid document followed by a document separator and >10 MiB of trailing bytes. YAML::Load
        // only consumes the first document, so the size limit must be enforced on the whole file.
        fixture.CreateValidYamlFile();
        {
            std::ofstream file(fixture.m_testFile, std::ios::app);
            file << "\n---\n";
        }
        REQUIRE(truncate(fixture.m_testFile.c_str(), 10 * 1024 * 1024 + 1) == 0);

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Save policies - directory creation and atomic write")
    {
        TestPolicyPersistence fixture;

        std::filesystem::path newFile = fixture.m_testDir / "nested/deep/policies.yaml";
        DcgmPolicyPersistence persistence(fixture.m_registry, newFile);

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "Test",
                                                        0.0,
                                                        static_cast<double>(85.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);
        REQUIRE(std::filesystem::exists(newFile));
        REQUIRE_FALSE(std::filesystem::exists(std::filesystem::path(newFile) += ".tmp"));
    }

    SECTION("Save policies - symlink attack prevention")
    {
        TestPolicyPersistence fixture;

        std::filesystem::path target = "/tmp/malicious_target.yaml";
        std::ofstream(target).close();
        std::filesystem::create_symlink(target, fixture.m_testFile);

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "Test",
                                                        0.0,
                                                        static_cast<double>(85.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_FILE_IO_ERROR);

        std::filesystem::remove(fixture.m_testFile);
        std::filesystem::remove(target);
    }

    SECTION("Save policies - temp symlink precreation is rejected")
    {
        TestPolicyPersistence fixture;

        std::filesystem::path target = "/tmp/malicious_temp_target.yaml";
        std::filesystem::remove(target);
        std::ofstream(target) << "original";

        std::filesystem::path tempPath = fixture.m_testFile;
        tempPath += ".tmp";
        std::filesystem::create_symlink(target, tempPath);

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "Test",
                                                        0.0,
                                                        static_cast<double>(85.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_FILE_IO_ERROR);

        std::ifstream targetFile(target);
        std::string targetContent;
        targetFile >> targetContent;
        REQUIRE(targetContent == "original");

        std::filesystem::remove(tempPath);
        std::filesystem::remove(target);
    }

    SECTION("Save policies - stale regular temp file is replaced")
    {
        TestPolicyPersistence fixture;

        std::filesystem::path tempPath = fixture.m_testFile;
        tempPath += ".tmp";
        std::ofstream(tempPath) << "stale";

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "Test",
                                                        0.0,
                                                        static_cast<double>(85.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);
        REQUIRE(std::filesystem::exists(fixture.m_testFile));
        REQUIRE_FALSE(std::filesystem::exists(tempPath));
    }

    SECTION("Config file presence reflected by LoadPolicies result")
    {
        TestPolicyPersistence fixture;

        fixture.CreateValidYamlFile();
        DcgmPolicyPersistence persistence1(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence1.LoadPolicies() == DCGM_ST_OK);

        DcgmPolicyPersistence persistence2(fixture.m_registry, fixture.m_testDir / "nonexistent.yaml");
        REQUIRE(persistence2.LoadPolicies() == DCGM_ST_FILE_IO_ERROR);
    }

    SECTION("Invalid operator causes policy to be skipped")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "INVALID_OPERATOR"
    threshold: 85.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // All entries invalid — should fail rather than silently wipe the registry
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Negative rate limit causes policy to be skipped")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: -1
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Missing rate limit defaults to 60 seconds")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        auto const policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        REQUIRE(policies[0].GetRateLimit() == std::chrono::seconds { 60 });
    }

    SECTION("CHANGED operator accepts a missing threshold")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Changed Test"
    operator: "CHANGED"
    channels: ["CONSOLE"]
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        auto const policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        CHECK(policies[0].GetPolicyOperator() == DCGM_POLICY_OP_CHANGED);
        CHECK(policies[0].GetThreshold() == 0.0);
    }

    SECTION("Comparison operator rejects a missing threshold")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Comparison Test"
    operator: "GREATER_THAN"
    channels: ["CONSOLE"]
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        CHECK(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        CHECK(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Missing status defaults to enabled")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    channels: ["CONSOLE"]
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        auto const policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        REQUIRE(policies[0].IsEnabled());
    }

    SECTION("Malformed status rejects the file instead of defaulting to enabled")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    channels: ["CONSOLE"]
    status: { value: "ENABLED" }
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Invalid channel causes policy to be skipped")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: ["INVALID_CHANNEL"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // All entries invalid — should fail rather than silently wipe the registry
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Empty channels causes policy to be skipped")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: []
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("Mixed valid and invalid entries rejects file")
    {
        TestPolicyPersistence fixture;

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(999,
                                                        "Existing Policy",
                                                        0.0,
                                                        1.0,
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version: 2
policies:
  - fieldId: 150
    name: "Valid Policy"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
  - fieldId: 155
    name: "Invalid Policy"
    operator: "INVALID_OPERATOR"
    threshold: 90.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        DcgmPolicyParseStats parseStats;
        REQUIRE(persistence.LoadPolicies(false, &parseStats) == DCGM_ST_BADPARAM);
        REQUIRE(fixture.m_registry.HasPolicy(999));
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).size() == 1);
        REQUIRE(parseStats.parsedCount == 1);
        REQUIRE(parseStats.skippedCount == 1);
    }

    SECTION("Load policies rejects missing policies key")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version: 2
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Load policies rejects non-sequence policies key")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version: 2
policies: {}
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Load policies accepts empty policies sequence")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version: 2
policies: []
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        DcgmPolicyParseStats parseStats;
        REQUIRE(persistence.LoadPolicies(false, &parseStats) == DCGM_ST_OK);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
        REQUIRE(parseStats.parsedCount == 0);
        REQUIRE(parseStats.skippedCount == 0);
    }

    SECTION("Load policies rejects empty policies sequence for import validation")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version: 2
policies: []
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(persistence.LoadPolicies(true) == DCGM_ST_BADPARAM);
    }

    SECTION("Empty policies save round-trips empty sequence")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);
        REQUIRE(std::filesystem::exists(fixture.m_testFile));
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).empty());
    }

    SECTION("All policy operators supported")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        std::vector<dcgmPolicyOperator_t> operators
            = { DCGM_POLICY_OP_EQ, DCGM_POLICY_OP_NE, DCGM_POLICY_OP_GT,     DCGM_POLICY_OP_LT,
                DCGM_POLICY_OP_GE, DCGM_POLICY_OP_LE, DCGM_POLICY_OP_CHANGED };

        int fieldId = 150;
        for (auto op : operators)
        {
            REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(static_cast<unsigned short>(fieldId++),
                                                            "Op Test",
                                                            0.0,
                                                            85.0,
                                                            op,
                                                            std::vector<DcgmPolicyEntity> {},
                                                            DCGM_POLICY_CHANNEL_CONSOLE,
                                                            DCGM_POLICY_STATE_ENABLED,
                                                            60))
                    == DCGM_ST_OK);
        }

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);

        // Clear and reload — RemovePolicy now requires (fieldId, policyId). For a bulk wipe
        // we don't care about individual ids, so call RemoveAllPolicies.
        REQUIRE(fixture.m_registry.RemoveAllPolicies() == DCGM_ST_OK);

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).size() == operators.size());
    }

    SECTION("All notification channels supported")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(fixture.m_registry.AddPolicy(
                    DcgmPolicy(200,
                               "All Channels",
                               0.0,
                               85.0,
                               DCGM_POLICY_OP_GT,
                               std::vector<DcgmPolicyEntity> {},
                               DCGM_POLICY_CHANNEL_CONSOLE | DCGM_POLICY_CHANNEL_FILE | DCGM_POLICY_CHANNEL_CALLBACK,
                               DCGM_POLICY_STATE_ENABLED,
                               60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);

        REQUIRE(fixture.m_registry.RemoveAllPolicies() == DCGM_ST_OK);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto loaded = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE((loaded[0].GetChannelMask()
                 & (DCGM_POLICY_CHANNEL_CONSOLE | DCGM_POLICY_CHANNEL_FILE | DCGM_POLICY_CHANNEL_CALLBACK))
                == (DCGM_POLICY_CHANNEL_CONSOLE | DCGM_POLICY_CHANNEL_FILE | DCGM_POLICY_CHANNEL_CALLBACK));
    }

    SECTION("Save and hot reload - file is created and registry is replaced")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // Add runtime policies to registry
        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(100,
                                                        "Runtime Policy 1",
                                                        0.0,
                                                        static_cast<double>(50.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        30))
                == DCGM_ST_OK);

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(200,
                                                        "Runtime Policy 2",
                                                        0.0,
                                                        static_cast<double>(75.0),
                                                        DCGM_POLICY_OP_LT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_FILE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        45))
                == DCGM_ST_OK);

        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).size() == 2);

        // Save runtime policies to disk, then reload from a different YAML file
        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);
        REQUIRE(std::filesystem::exists(fixture.m_testFile));

        fixture.CreateValidYamlFile(); // Overwrites with policies fieldId 150 and 155
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        // Verify: Runtime policies (100, 200) are GONE, replaced by YAML policies (150, 155)
        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 2);
        REQUIRE(policies[0].GetFieldId() == 150);
        REQUIRE(policies[1].GetFieldId() == 155);

        // Verify old policies are not present
        REQUIRE(!fixture.m_registry.HasPolicy(100));
        REQUIRE(!fixture.m_registry.HasPolicy(200));
    }

    SECTION("Schema version - saved in YAML output")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // Add policy and save
        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "Test",
                                                        0.0,
                                                        static_cast<double>(85.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);

        // Read file and verify schema_version is present
        std::ifstream file(fixture.m_testFile);
        std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

        auto const root = YAML::Load(content);
        REQUIRE(root["schema_version"]["major"].as<unsigned int>() == 2);
        REQUIRE(root["schema_version"]["minor"].as<unsigned int>() == 0);
        REQUIRE(content.find("GPU:") != std::string::npos);
        REQUIRE(content.find("all: true") != std::string::npos);
    }

    SECTION("Schema version - component UUIDs are persisted and loaded without a resolver")
    {
        TestPolicyPersistence fixture;
        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);
        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "UUID Policy",
                                                        0.0,
                                                        85.0,
                                                        DCGM_POLICY_OP_GT,
                                                        { { DCGM_FE_GPU, DCGM_ENTITY_ID_BAD, "GPU-persisted-uuid" } },
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);

        std::ifstream file(fixture.m_testFile);
        std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        REQUIRE(content.find("componentUuids: [GPU-persisted-uuid]") != std::string::npos);
        REQUIRE(content.find("entityId") == std::string::npos);

        REQUIRE(fixture.m_registry.RemoveAllPolicies() == DCGM_ST_OK);
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        REQUIRE(policies[0].GetEntities().size() == 1);
        REQUIRE(policies[0].GetEntities()[0].entityGroupId == DCGM_FE_GPU);
        REQUIRE(policies[0].GetEntities()[0].entityId == DCGM_ENTITY_ID_BAD);
        REQUIRE(policies[0].GetEntities()[0].componentUuid.data() == std::string_view("GPU-persisted-uuid"));
    }

    SECTION("Schema version - loads files without version as version 2.0")
    {
        TestPolicyPersistence fixture;

        // Create YAML file without schema_version
        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "No Version Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities:
      - { entityGroupId: 1, componentUuid: "GPU-legacy-uuid" }
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 1);
        REQUIRE(policies[0].GetEntities().size() == 1);
        REQUIRE(policies[0].GetEntities()[0].componentUuid.data() == std::string_view("GPU-legacy-uuid"));
    }

    SECTION("Schema version - rejects future major versions")
    {
        TestPolicyPersistence fixture;

        // Create YAML file with future schema version
        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version:
  major: 999
  minor: 0
policies:
  - fieldId: 150
    name: "Future Version Test"
    operator: "GREATER_THAN"
    threshold: 85.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
    rateLimitSeconds: 60
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // Should reject future schema version
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Schema version - rejects future minor versions")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version:
  major: 2
  minor: 1
policies: []
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("Schema version - rejects versions without both components")
    {
        TestPolicyPersistence fixture;

        std::ofstream file(fixture.m_testFile);
        file << R"(schema_version:
  major: 2
policies: []
)";
        file.close();

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    }

    SECTION("File permissions - saved with 0600 permissions")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // Add policy and save
        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(150,
                                                        "Test",
                                                        0.0,
                                                        static_cast<double>(85.0),
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        REQUIRE(persistence.SavePolicies() == DCGM_ST_OK);

        // Verify file permissions are 0600 (owner read/write only)
        struct stat fileStat;
        REQUIRE(stat(fixture.m_testFile.c_str(), &fileStat) == 0); // NOLINT: stat needs c_str()

        // Check permissions bits (mask out file type bits)
        mode_t permissions = fileStat.st_mode & 0777;
        REQUIRE(permissions == 0600);
    }

    SECTION("LoadPolicies atomically replaces existing registry contents")
    {
        TestPolicyPersistence fixture;

        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        // Pre-populate registry with policies not in the YAML file
        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(999,
                                                        "Old Policy",
                                                        0.0,
                                                        1.0,
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).size() == 1);

        // Load YAML — should replace registry entirely
        fixture.CreateValidYamlFile(); // fieldId 150 and 155
        REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);

        auto policies = GetAllPoliciesOrFail(fixture.m_registry);
        REQUIRE(policies.size() == 2);

        // Old policy must be gone
        REQUIRE(!fixture.m_registry.HasPolicy(999));
        // New policies must be present
        REQUIRE(fixture.m_registry.HasPolicy(150));
        REQUIRE(fixture.m_registry.HasPolicy(155));
    }

    SECTION("LoadPolicies preserves existing registry when replacement is invalid")
    {
        TestPolicyPersistence fixture;
        DcgmPolicyPersistence persistence(fixture.m_registry, fixture.m_testFile);

        REQUIRE(fixture.m_registry.AddPolicy(DcgmPolicy(999,
                                                        "Existing Policy",
                                                        0.0,
                                                        1.0,
                                                        DCGM_POLICY_OP_GT,
                                                        std::vector<DcgmPolicyEntity> {},
                                                        DCGM_POLICY_CHANNEL_CONSOLE,
                                                        DCGM_POLICY_STATE_ENABLED,
                                                        60))
                == DCGM_ST_OK);

        std::ofstream file(fixture.m_testFile);
        file << R"(policies:
  - fieldId: 150
    name: "First"
    operator: "GREATER_THAN"
    threshold: 70.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
  - fieldId: 150
    name: "Duplicate"
    operator: "GREATER_THAN"
    threshold: 80.0
    entities: []
    channels: ["CONSOLE"]
    status: "ENABLED"
)";
        file.close();

        REQUIRE(persistence.LoadPolicies() == DCGM_ST_DUPLICATE_KEY);
        REQUIRE(fixture.m_registry.HasPolicy(999));
        REQUIRE(GetAllPoliciesOrFail(fixture.m_registry).size() == 1);
    }
}

SCENARIO_METHOD(DcgmPolicyPersistenceTestFixture, "DcgmPolicyPersistence: loads explicit disabled status")
{
    std::string yaml { VALID_POLICIES_YAML };
    constexpr std::string_view enabledStatus = "status: \"ENABLED\"";
    auto const statusPosition                = yaml.find(enabledStatus);
    REQUIRE(statusPosition != std::string::npos);
    yaml.replace(statusPosition, enabledStatus.size(), "status: \"DISABLED\"");
    std::ofstream(m_testFile) << yaml;

    DcgmPolicyPersistence persistence(m_registry, m_testFile);
    REQUIRE(persistence.LoadPolicies() == DCGM_ST_OK);
    auto const policies = GetAllPoliciesOrFail(m_registry);
    REQUIRE(policies.size() == 2);
    CHECK(policies[0].GetState() == DCGM_POLICY_STATE_DISABLED);
    CHECK(policies[1].GetState() == DCGM_POLICY_STATE_ENABLED);
}

SCENARIO_METHOD(DcgmPolicyPersistenceTestFixture,
                "DcgmPolicyPersistence: invalid status preserves enabled policies and saved configuration")
{
    CreateValidYamlFile();
    DcgmPolicyPersistence activePersistence(m_registry, m_testFile);
    REQUIRE(activePersistence.LoadPolicies() == DCGM_ST_OK);
    REQUIRE(activePersistence.SavePolicies() == DCGM_ST_OK);

    std::ifstream savedFile(m_testFile);
    REQUIRE(savedFile.good());
    std::string const savedContents { std::istreambuf_iterator<char>(savedFile), std::istreambuf_iterator<char>() };
    savedFile.close();

    std::string invalidYaml { VALID_POLICIES_YAML };
    constexpr std::string_view enabledStatus = "status: \"ENABLED\"";
    auto const statusPosition                = invalidYaml.find(enabledStatus);
    REQUIRE(statusPosition != std::string::npos);
    invalidYaml.replace(statusPosition, enabledStatus.size(), "status: \"INVALID_STATUS\"");
    auto const invalidFile = m_testDir / "invalid_status.yaml";
    std::ofstream(invalidFile) << invalidYaml;

    DcgmPolicyPersistence importPersistence(m_registry, invalidFile);
    CHECK(importPersistence.LoadPolicies() == DCGM_ST_BADPARAM);

    auto const policies = GetAllPoliciesOrFail(m_registry);
    REQUIRE(policies.size() == 2);
    CHECK(policies[0].GetFieldId() == 150);
    CHECK(policies[0].GetState() == DCGM_POLICY_STATE_ENABLED);
    CHECK(policies[1].GetFieldId() == 155);
    CHECK(policies[1].GetState() == DCGM_POLICY_STATE_ENABLED);

    std::ifstream unchangedFile(m_testFile);
    REQUIRE(unchangedFile.good());
    std::string const unchangedContents { std::istreambuf_iterator<char>(unchangedFile),
                                          std::istreambuf_iterator<char>() };
    CHECK(unchangedContents == savedContents);
}

SCENARIO_METHOD(DcgmPolicyPersistenceTestFixture, "DcgmPolicyPersistence: rejects near-miss status spellings")
{
    auto const status = GENERATE(as<std::string> {}, "enabled", "Disabled", "ON", "");
    CAPTURE(status);

    std::string yaml { VALID_POLICIES_YAML };
    constexpr std::string_view enabledStatus = "status: \"ENABLED\"";
    auto const statusPosition                = yaml.find(enabledStatus);
    REQUIRE(statusPosition != std::string::npos);
    yaml.replace(statusPosition, enabledStatus.size(), "status: \"" + status + "\"");
    std::ofstream(m_testFile) << yaml;

    DcgmPolicyPersistence persistence(m_registry, m_testFile);
    CHECK(persistence.LoadPolicies() == DCGM_ST_BADPARAM);
    CHECK(GetAllPoliciesOrFail(m_registry).empty());
}

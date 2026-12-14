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
#include <catch2/catch_all.hpp>

#include "MockFileSystemOperator.h"
#include <CpuHelpers.h>
#include <FileSystemOperator.h>

#include <cassert>
#include <cstdint>
#include <fmt/core.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class MockLsHw : public LsHw
{
public:
    std::optional<std::vector<std::string>> GetCpuSerials() const override
    {
        return m_mockedCpuSerials;
    }

    void MockCpuSerials(std::optional<std::vector<std::string>> cpuSerials)
    {
        m_mockedCpuSerials = cpuSerials;
    }

private:
    std::optional<std::vector<std::string>> m_mockedCpuSerials;
};

namespace
{

constexpr std::uint8_t c_smbiosBiosType              = 0;
constexpr std::uint8_t c_smbiosProcessorType         = 4;
constexpr std::uint8_t c_smbiosEndOfTableType        = 127;
constexpr std::uint8_t c_smbiosHeaderLength          = 4;
constexpr std::uint8_t c_smbiosProcessorRecordLength = 0x30;
constexpr std::size_t c_smbiosManufacturerOffset     = 0x07;
constexpr std::size_t c_smbiosVersionOffset          = 0x10;

/**
 * Build one SMBIOS record of the given type: formatted area of `length` bytes, then the string-set.
 */
std::string MakeSmbiosRecord(std::uint8_t type,
                             std::uint8_t length,
                             std::vector<std::pair<std::size_t, std::uint8_t>> const &stringIndexes,
                             std::vector<std::string> const &strings)
{
    std::string record(length, '\0');
    record[0] = static_cast<char>(type);
    record[1] = static_cast<char>(length);
    for (auto const &[offset, index] : stringIndexes)
    {
        record[offset] = static_cast<char>(index);
    }
    for (auto const &str : strings)
    {
        record += str + '\0';
    }
    record += strings.empty() ? std::string(2, '\0') : std::string(1, '\0');
    return record;
}

std::string MakeProcessorRecord(std::string const &manufacturer, std::string const &version)
{
    return MakeSmbiosRecord(c_smbiosProcessorType,
                            c_smbiosProcessorRecordLength,
                            { { c_smbiosManufacturerOffset, 1 }, { c_smbiosVersionOffset, 2 } },
                            { manufacturer, version });
}

/**
 * Wrap records in a table that starts with a BIOS (type 0) record and ends with an end-of-table (type 127) record.
 */
std::string MakeSmbiosTableFromRecords(std::vector<std::string> const &records)
{
    std::string table = MakeSmbiosRecord(c_smbiosBiosType, c_smbiosHeaderLength, {}, {});
    for (auto const &record : records)
    {
        table += record;
    }
    return table + MakeSmbiosRecord(c_smbiosEndOfTableType, c_smbiosHeaderLength, {}, {});
}

std::string MakeSmbiosTable(std::string const &manufacturer, std::string const &version)
{
    return MakeSmbiosTableFromRecords({ MakeProcessorRecord(manufacturer, version) });
}

} // namespace

TEST_CASE("CPU Vendor & Model")
{
    SECTION("Nvidia Grace CPU")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() == cpuHelpers.GetGraceModelName());
    }

    SECTION("Nvidia Vera CPU")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0410\n");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() == cpuHelpers.GetVeraModelName());
    }

    SECTION("Unrecognized Nvidia chip ID")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:9999\n");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() != cpuHelpers.GetGraceModelName());
        REQUIRE(cpuHelpers.GetModel() != cpuHelpers.GetVeraModelName());
    }

    SECTION("Non Nvidia Grace CPU")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:046b:0211\n");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() != cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() != cpuHelpers.GetGraceModelName());
    }

    SECTION("Strange file content")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "capoo");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() != cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() != cpuHelpers.GetGraceModelName());
    }

    SECTION("Not enough tokens")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "5566:5566");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() != cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() != cpuHelpers.GetGraceModelName());
    }

    SECTION("Fail to read file")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() != cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() != cpuHelpers.GetGraceModelName());
    }

    SECTION("Multiple Mixed SoC Entries in SysFS")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id", "/sys/devices/soc1/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "36\n");
        mockFileOp->MockFileContent("/sys/devices/soc1/soc_id", "jep106:036b:0241\n");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
        REQUIRE(cpuHelpers.GetModel() == cpuHelpers.GetGraceModelName());
    }

    SECTION("soc_id is missing, SMBIOS fallback")
    {
        constexpr char const *c_nvidia = "NVIDIA";
        constexpr char const *c_grace  = "Grace A02P";
        constexpr char const *c_vera   = "Vera A1Y";

        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        SECTION("Nvidia Grace CPU")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable(c_nvidia, c_grace));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == cpuHelpers.GetGraceModelName());
        }

        SECTION("Nvidia Vera CPU")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable(c_nvidia, c_vera));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == cpuHelpers.GetVeraModelName());
        }

        SECTION("Glob matches no soc_id files")
        {
            mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, {});
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable(c_nvidia, c_grace));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == cpuHelpers.GetGraceModelName());
        }

        SECTION("Unrecognized Nvidia processor version")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable(c_nvidia, "Capoo A01"));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("Non Nvidia processor manufacturer")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable("Ampere(R)", "Ampere(R) Altra(R)"));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == "Unknown");
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("Truncated SMBIOS table")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable(c_nvidia, c_grace).substr(0, 20));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == "Unknown");
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("Nvidia processor record after a non-Nvidia one")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH,
                                        MakeSmbiosTableFromRecords({ MakeProcessorRecord("Ampere(R)", "Altra"),
                                                                     MakeProcessorRecord(c_nvidia, c_grace) }));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == cpuHelpers.GetGraceModelName());
        }

        SECTION("No processor record in the table")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTableFromRecords({}));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == "Unknown");
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("Manufacturer field is unset")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH,
                                        MakeSmbiosTableFromRecords({ MakeSmbiosRecord(c_smbiosProcessorType,
                                                                                      c_smbiosProcessorRecordLength,
                                                                                      { { c_smbiosVersionOffset, 1 } },
                                                                                      { c_grace }) }));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == "Unknown");
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("Version string index is past the string-set")
        {
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH,
                                        MakeSmbiosTableFromRecords({ MakeSmbiosRecord(
                                            c_smbiosProcessorType,
                                            c_smbiosProcessorRecordLength,
                                            { { c_smbiosManufacturerOffset, 1 }, { c_smbiosVersionOffset, 2 } },
                                            { c_nvidia }) }));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("Processor record too short to hold the version field")
        {
            constexpr std::uint8_t c_shortLength = c_smbiosVersionOffset;

            mockFileOp->MockFileContent(
                CPU_SMBIOS_TABLE_PATH,
                MakeSmbiosTableFromRecords({ MakeSmbiosRecord(
                    c_smbiosProcessorType, c_shortLength, { { c_smbiosManufacturerOffset, 1 } }, { c_nvidia }) }));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == "Unknown");
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("String-set is not terminated")
        {
            std::string const record = MakeProcessorRecord(c_nvidia, c_grace);

            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH,
                                        MakeSmbiosRecord(c_smbiosBiosType, c_smbiosHeaderLength, {}, {})
                                            + record.substr(0, record.size() - 1));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == "Unknown");
            CHECK(cpuHelpers.GetModel() == "Unknown");
        }

        SECTION("soc_id takes precedence over SMBIOS")
        {
            mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
            mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
            mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable(c_nvidia, c_vera));

            CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

            CHECK(cpuHelpers.GetVendor() == cpuHelpers.GetNvidiaVendorName());
            CHECK(cpuHelpers.GetModel() == cpuHelpers.GetGraceModelName());
        }
    }
}

TEST_CASE("CPU IDs")
{
    SECTION("Two Grace CPUs identified through SMBIOS")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockFileContent(CPU_SMBIOS_TABLE_PATH, MakeSmbiosTable("NVIDIA", "Grace A02P"));
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0-1");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        CHECK(cpuHelpers.GetCpuIds() == std::vector<dcgm_field_eid_t> { 0, 1 });
    }

    SECTION("One Grace CPU")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().size() == 1);
        REQUIRE(cpuHelpers.GetCpuIds()[0] == 0);
    }

    SECTION("Two Grace CPUs")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0-1");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().size() == 2);
        for (unsigned i = 0; i < 2; ++i)
        {
            REQUIRE(cpuHelpers.GetCpuIds()[i] == i);
        }
    }

    SECTION("Non Nvidia CPUs")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "capoo");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().empty());
    }

    SECTION("Fail to read file")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().empty());
    }

    SECTION("Not Expected Range Format")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "capoo-dogdog");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().empty());
    }

    SECTION("Not Expected Single Node Format")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "capoo");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().empty());
    }

    SECTION("Multiple Mixed SoC Entries in SysFS")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();

        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id", "/sys/devices/soc1/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "36\n");
        mockFileOp->MockFileContent("/sys/devices/soc1/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0");

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::make_unique<LsHw>());

        REQUIRE(cpuHelpers.GetCpuIds().size() == 1);
        REQUIRE(cpuHelpers.GetCpuIds()[0] == 0);
    }
}

TEST_CASE("CpuHelpers::GetCpuSerials")
{
    SECTION("One Grace CPU")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();
        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0");
        auto mockLsHw = std::make_unique<MockLsHw>();
        std::vector<std::string> serials { "capoo" };
        mockLsHw->MockCpuSerials(serials);

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::move(mockLsHw));
        auto retrievedCpuSerials = cpuHelpers.GetCpuSerials();
        REQUIRE(retrievedCpuSerials.has_value());
        REQUIRE(retrievedCpuSerials->size() == 1);
        REQUIRE(retrievedCpuSerials.value()[0] == "capoo");
    }

    SECTION("Two Grace CPU")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();
        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0-1");
        auto mockLsHw = std::make_unique<MockLsHw>();
        std::vector<std::string> serials { "capoo", "dogdog" };
        mockLsHw->MockCpuSerials(serials);

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::move(mockLsHw));
        auto retrievedCpuSerials = cpuHelpers.GetCpuSerials();
        REQUIRE(retrievedCpuSerials.has_value());
        REQUIRE(retrievedCpuSerials->size() == 2);
        REQUIRE(retrievedCpuSerials.value()[0] == "capoo");
        REQUIRE(retrievedCpuSerials.value()[1] == "dogdog");
    }

    SECTION("Failed on LsHw")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();
        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0");
        auto mockLsHw = std::make_unique<MockLsHw>();
        mockLsHw->MockCpuSerials(std::nullopt);

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::move(mockLsHw));
        auto retrievedCpuSerials = cpuHelpers.GetCpuSerials();
        REQUIRE(!retrievedCpuSerials.has_value());
    }

    SECTION("Mismatch: Number of Serials vs. Number of CPUs")
    {
        auto mockFileOp = std::make_unique<MockFileSystemOperator>();
        mockFileOp->MockGlob(CPU_VENDOR_MODEL_GLOB_PATH, { "/sys/devices/soc0/soc_id" });
        mockFileOp->MockFileContent("/sys/devices/soc0/soc_id", "jep106:036b:0241\n");
        mockFileOp->MockFileContent(CPU_NODE_RANGE_PATH, "0-1");
        auto mockLsHw = std::make_unique<MockLsHw>();
        std::vector<std::string> serials { "capoo" };
        mockLsHw->MockCpuSerials(serials);

        CpuHelpers cpuHelpers(std::move(mockFileOp), std::move(mockLsHw));
        auto retrievedCpuSerials = cpuHelpers.GetCpuSerials();
        REQUIRE(!retrievedCpuSerials.has_value());
    }
}

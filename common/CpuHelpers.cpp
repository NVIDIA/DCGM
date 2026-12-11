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

#include "CpuHelpers.h"
#include "DcgmLogging.h"
#include "DcgmStringHelpers.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <regex>
#include <unordered_set>

namespace
{

struct SmbiosProcessorInfo
{
    std::optional<std::string> manufacturer; //!< Processor Manufacturer string; std::nullopt when the record has none.
    std::optional<std::string> version;      //!< Processor Version string; std::nullopt when the record has none.
};

/**
 * Return the string at a 1-based SMBIOS string index.
 *
 * @param[in] strings  One record's strings, each ending in NUL, e.g. "NVIDIA\0Grace A02P\0". The second NUL
 *                     that closes the string-set is not included.
 * @param[in] index    1-based string index read from the record's formatted area; 0 means the field is unset.
 * @return The string, or std::nullopt when the index is 0, out of range, or the set is malformed.
 */
[[nodiscard]] std::optional<std::string> GetSmbiosString(std::string_view strings, std::size_t index)
{
    if (index == 0)
    {
        log_debug("SMBIOS string index is 0, field is not populated.");
        return std::nullopt;
    }

    std::size_t start = 0;
    for (std::size_t current = 1; start < strings.size(); ++current)
    {
        auto const end = strings.find('\0', start);
        if (end == std::string_view::npos)
        {
            log_error("SMBIOS string {} is not NUL-terminated while looking up string index {}.", current, index);
            return std::nullopt;
        }
        if (current == index)
        {
            return std::string(strings.substr(start, end - start));
        }
        start = end + 1;
    }
    log_debug("SMBIOS string index {} is beyond the {} bytes of the string-set.", index, strings.size());
    return std::nullopt;
}

/**
 * Collect the Manufacturer and Version strings of every SMBIOS Processor Information (type 4) record.
 *
 * The table is a sequence of records laid out back to back. Each record is:
 *
 *   +------+--------+--------+------------------------+--------------------------+
 *   | type | length | handle | rest of formatted area | string-set               |
 *   | 1 B  | 1 B    | 2 B    | (length - 4) bytes     | "str1\0str2\0...\0\0"    |
 *   +------+--------+--------+------------------------+--------------------------+
 *   |<--- `length` bytes: header + formatted area --->|<--- ends with "\0\0" --->|
 *
 * - `length` covers the header and the formatted area only, never the string-set.
 * - Text fields in the formatted area are one-byte, 1-based indexes into the record's string-set; 0 means unset.
 * - In a type 4 record, the Processor Manufacturer index is at offset 0x07 and the Processor Version index is
 *   at offset 0x10, both relative to the start of the record.
 * - A record with no strings still ends with two NUL bytes.
 * - A type 127 record marks the end of the table.
 *
 * @param[in] table  Raw contents of /sys/firmware/dmi/tables/DMI.
 * @return The processor records found, in table order. Parsing stops at the first malformed record.
 */
[[nodiscard]] std::vector<SmbiosProcessorInfo> ParseSmbiosProcessors(std::string_view table)
{
    constexpr std::size_t headerLength       = 4;
    constexpr std::size_t typeOffset         = 0x00;
    constexpr std::size_t lengthOffset       = 0x01;
    constexpr std::size_t manufacturerOffset = 0x07;
    constexpr std::size_t versionOffset      = 0x10;
    constexpr std::uint8_t processorType     = 4;
    constexpr std::uint8_t endOfTableType    = 127;
    constexpr std::string_view stringSetTerminator { "\0\0", 2 };

    std::vector<SmbiosProcessorInfo> processors;
    std::size_t recordStart = 0;
    while (recordStart + headerLength <= table.size())
    {
        auto const type            = static_cast<std::uint8_t>(table[recordStart + typeOffset]);
        auto const formattedLength = static_cast<std::uint8_t>(table[recordStart + lengthOffset]);
        if (formattedLength < headerLength || recordStart + formattedLength > table.size())
        {
            log_error("Malformed SMBIOS structure at offset {}: type {}, length {}, table size {}.",
                      recordStart,
                      type,
                      formattedLength,
                      table.size());
            break;
        }

        auto const stringSetStart = recordStart + formattedLength;
        auto const terminatorPos  = table.find(stringSetTerminator, stringSetStart);
        if (terminatorPos == std::string_view::npos)
        {
            log_error("Unterminated SMBIOS string-set at offset {}: type {}, length {}, table size {}.",
                      recordStart,
                      type,
                      formattedLength,
                      table.size());
            break;
        }

        if (type == processorType)
        {
            if (formattedLength > versionOffset)
            {
                /* Keep the NUL that ends the last string so every string in the view is NUL-terminated. */
                auto const strings = table.substr(stringSetStart, terminatorPos + 1 - stringSetStart);
                SmbiosProcessorInfo processor {
                    .manufacturer
                    = GetSmbiosString(strings, static_cast<std::uint8_t>(table[recordStart + manufacturerOffset])),
                    .version = GetSmbiosString(strings, static_cast<std::uint8_t>(table[recordStart + versionOffset])),
                };
                log_debug("SMBIOS processor record at offset {}: manufacturer '{}', version '{}'.",
                          recordStart,
                          processor.manufacturer.value_or("<none>"),
                          processor.version.value_or("<none>"));
                processors.push_back(std::move(processor));
            }
            else
            {
                log_debug("Skipping SMBIOS processor record at offset {} with short length {}.",
                          recordStart,
                          formattedLength);
            }
        }
        else if (type == endOfTableType)
        {
            break;
        }
        recordStart = terminatorPos + stringSetTerminator.size();
    }
    log_debug("Found {} SMBIOS processor record(s) in {} bytes.", processors.size(), table.size());
    return processors;
}

} // namespace

CpuHelpers::CpuHelpers()
    : CpuHelpers(std::make_unique<FileSystemOperator>(), std::make_unique<LsHw>())
{}

CpuHelpers::CpuHelpers(std::unique_ptr<FileSystemOperator> fileSystemOp, std::unique_ptr<LsHw> lshw)
{
    m_fileSystemOp = std::move(fileSystemOp);
    m_lshw         = std::move(lshw);
    Init();
}

std::string_view CpuHelpers::GetNvidiaVendorName()
{
    return "Nvidia";
}

std::string_view CpuHelpers::GetGraceModelName()
{
    return "Grace";
}

std::string_view CpuHelpers::GetVeraModelName()
{
    return "Vera";
}

bool CpuHelpers::SupportNonNvidiaCpu()
{
    EnvConfig envConfig;
    return envConfig.SupportNonNvidiaCpu();
}

void CpuHelpers::FillVendorAndModelIfNvidiaCpuPresent()
{
    auto pathsOpt = m_fileSystemOp->Glob(CPU_VENDOR_MODEL_GLOB_PATH);
    if (!pathsOpt.has_value() || pathsOpt->empty())
    {
        log_debug("failed to glob on pattern [{}], falling back to SMBIOS.", CPU_VENDOR_MODEL_GLOB_PATH);
        FillVendorAndModelFromSmbios();
        return;
    }

    for (auto const &path : *pathsOpt)
    {
        /* We expect to see "jep106:036b:0241" in the file:
         * jep106 specifies the standard
         * 036b is the manufacturer's identification code for Nvidia
         * 0241 signifies the chip that has Grace CPUs on it.
         * 0410 signifies the chip that has Vera CPUs on it.
         */
        static std::string_view const sGraceChipId           = "0241";
        static std::string_view const sVeraChipId            = "0410";
        static std::string_view const sNvidiaManufacturersId = "036b";

        m_cpuVendor = "Unknown";
        m_cpuModel  = "Unknown";

        auto contents = m_fileSystemOp->Read(path);
        if (!contents.has_value())
        {
            log_debug("fail to read file content of path: {}", path);
            continue;
        }

        auto tokens = DcgmNs::Split(*contents, ':');
        if (tokens.size() == 3)
        {
            if (tokens[1] == sNvidiaManufacturersId)
            {
                m_cpuVendor       = GetNvidiaVendorName();
                auto const chipId = DcgmNs::Trim(std::string(tokens[2]));
                if (chipId == sGraceChipId)
                {
                    m_cpuModel = GetGraceModelName();
                }
                else if (chipId == sVeraChipId)
                {
                    m_cpuModel = GetVeraModelName();
                }
                else
                {
                    log_debug("Unrecognized Nvidia chip ID '{}' found", tokens[2]);
                }
                break;
            }
            else
            {
                log_debug("Non-Nvidia manufacturer '{}' found", tokens[1]);
                continue;
            }
        }

        log_debug("Couldn't parse soc_id '{}'", *contents);
        continue;
    }
}

void CpuHelpers::FillVendorAndModelFromSmbios()
{
    static std::string_view const sNvidiaManufacturer = "NVIDIA";

    auto table = m_fileSystemOp->Read(CPU_SMBIOS_TABLE_PATH);
    if (!table.has_value())
    {
        log_debug("fail to read SMBIOS table: {}", CPU_SMBIOS_TABLE_PATH);
        return;
    }

    for (auto const &processor : ParseSmbiosProcessors(*table))
    {
        if (!processor.manufacturer.has_value() || DcgmNs::Trim(*processor.manufacturer) != sNvidiaManufacturer)
        {
            log_debug("Non-Nvidia SMBIOS processor manufacturer '{}' found", processor.manufacturer.value_or("<none>"));
            continue;
        }

        m_cpuVendor        = GetNvidiaVendorName();
        auto const version = DcgmNs::Trim(processor.version.value_or(""));
        if (version.starts_with(GetGraceModelName()))
        {
            m_cpuModel = GetGraceModelName();
        }
        else if (version.starts_with(GetVeraModelName()))
        {
            m_cpuModel = GetVeraModelName();
        }
        else
        {
            log_debug("Unrecognized Nvidia SMBIOS processor version '{}' found", processor.version.value_or("<none>"));
            m_cpuModel = "Unknown";
        }
        log_debug("CPU identified from SMBIOS: vendor [{}], model [{}].", m_cpuVendor, m_cpuModel);
        return;
    }
    log_debug("No Nvidia processor record found in SMBIOS table: {}", CPU_SMBIOS_TABLE_PATH);
}

std::optional<std::tuple<unsigned int, unsigned int>> CpuHelpers::GetFirstLastSystemNodes() const
{
    auto contentOpt = m_fileSystemOp->Read(CPU_NODE_RANGE_PATH);
    if (!contentOpt)
    {
        log_error("failed to read on path [{}].", CPU_NODE_RANGE_PATH);
        return std::nullopt;
    }
    auto firstLastNode = DcgmNs::Split(*contentOpt, '-');

    if (firstLastNode.size() == 2)
    {
        try
        {
            unsigned int firstNode = std::stoul(std::string(firstLastNode[0]));
            unsigned int lastNode  = std::stoul(std::string(firstLastNode[1]));
            return std::make_tuple(firstNode, lastNode);
        }
        catch (std::exception &e)
        {
            log_error("Could not enumerate NODEs, node range: {}, with error: {}", *contentOpt, e.what());
            return std::nullopt;
        }
    }
    else if (firstLastNode.size() == 1)
    {
        try
        {
            unsigned int node = std::stoul(std::string(*contentOpt));
            return std::make_tuple(node, node);
        }
        catch (std::exception &e)
        {
            log_error("Could not enumerate NODEs, node range: {}, with error: {}", *contentOpt, e.what());
            return std::nullopt;
        }
    }
    else
    {
        log_error("Could not enumerate NODEs, node range: {}", *contentOpt);
        return std::nullopt;
    }
}

void CpuHelpers::ReadPhysicalCpuIds()
{
    auto nodesRangeOpt = GetFirstLastSystemNodes();
    if (!nodesRangeOpt)
    {
        log_error("failed to get nodes range.");
        return;
    }
    auto [firstNode, lastNode] = *nodesRangeOpt;
    m_cpuIds.reserve(lastNode - firstNode + 1);
    for (unsigned int i = firstNode; i <= lastNode; ++i)
    {
        m_cpuIds.push_back(i);
    }
}

void CpuHelpers::Init()
{
    FillVendorAndModelIfNvidiaCpuPresent();
    if (GetVendor() == GetNvidiaVendorName() || SupportNonNvidiaCpu())
    {
        ReadPhysicalCpuIds();
    }
}

std::vector<dcgm_field_eid_t> const &CpuHelpers::GetCpuIds() const
{
    return m_cpuIds;
}

std::string const &CpuHelpers::GetVendor() const
{
    return m_cpuVendor;
}

std::string const &CpuHelpers::GetModel() const
{
    return m_cpuModel;
}

std::optional<std::vector<std::string>> CpuHelpers::GetCpuSerials() const
{
    auto const cpuSerials = m_lshw->GetCpuSerials();
    if (!cpuSerials)
    {
        log_debug("failed to get serials from lshw.");
        return std::nullopt;
    }
    if (cpuSerials->size() != m_cpuIds.size())
    {
        log_debug(
            "Number of serials [{}] does not align with number of cpu ids [{}].", cpuSerials->size(), m_cpuIds.size());
        return std::nullopt;
    }
    return cpuSerials;
}

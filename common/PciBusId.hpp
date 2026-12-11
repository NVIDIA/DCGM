// Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <fmt/core.h>
#include <fmt/format.h>

#include <charconv>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace DcgmNs
{
/**
 * Value type for a PCI bus, device, and function identifier.
 *
 * The parser accepts the full `domain:bus:device.function` form and the
 * reduced `bus:device.function` form used by PCI tooling. Reduced values use
 * domain zero so identifiers from both forms compare consistently.
 */
struct PciBusId
{
    std::uint16_t domain;
    std::uint8_t bus;
    std::uint8_t device;
    std::uint8_t function;

    /**
     * Parse a PCI BDF string.
     *
     * @param[in] value Full or reduced PCI BDF string.
     *
     * @return Parsed PCI BDF value.
     *
     * @throws std::runtime_error when @p value is not a complete PCI BDF or contains an out-of-range component.
     */
    static PciBusId Parse(std::string_view value)
    {
        auto const parseComponent
            = [value](std::string_view component, std::string_view componentName, std::uint32_t maximum) {
                  std::uint32_t parsed = 0;
                  auto const [end, error]
                      = std::from_chars(component.data(), component.data() + component.size(), parsed, 16);
                  if (component.empty() || error != std::errc {} || end != component.data() + component.size()
                      || parsed > maximum)
                  {
                      throw std::runtime_error(
                          fmt::format("Failed to parse PCI bus ID component [{}] in [{}].", componentName, value));
                  }
                  return parsed;
              };

        auto const dot = value.find('.');
        if (dot == std::string_view::npos || value.find('.', dot + 1) != std::string_view::npos)
        {
            throw std::runtime_error(fmt::format("Failed to parse PCI bus ID component [PCI BDF] in [{}].", value));
        }

        auto const address    = value.substr(0, dot);
        auto const firstColon = address.find(':');
        if (firstColon == std::string_view::npos)
        {
            throw std::runtime_error(fmt::format("Failed to parse PCI bus ID component [PCI BDF] in [{}].", value));
        }

        auto const secondColon = address.find(':', firstColon + 1);
        if (secondColon != std::string_view::npos && address.find(':', secondColon + 1) != std::string_view::npos)
        {
            throw std::runtime_error(fmt::format("Failed to parse PCI bus ID component [PCI BDF] in [{}].", value));
        }

        std::uint32_t domain = 0;
        std::string_view busText;
        std::string_view deviceText;
        if (secondColon == std::string_view::npos)
        {
            busText    = address.substr(0, firstColon);
            deviceText = address.substr(firstColon + 1);
        }
        else
        {
            domain     = parseComponent(address.substr(0, firstColon), "domain", 0xffff);
            busText    = address.substr(firstColon + 1, secondColon - firstColon - 1);
            deviceText = address.substr(secondColon + 1);
        }

        auto const bus      = parseComponent(busText, "bus", 0xff);
        auto const device   = parseComponent(deviceText, "device", 0x1f);
        auto const function = parseComponent(value.substr(dot + 1), "function", 0x7);
        PciBusId result {};
        result.domain   = static_cast<std::uint16_t>(domain);
        result.bus      = static_cast<std::uint8_t>(bus);
        result.device   = static_cast<std::uint8_t>(device);
        result.function = static_cast<std::uint8_t>(function);

        return result;
    }

    /**
     * Compare normalized PCI BDF identity.
     *
     * @param[in] other  PCI BDF to compare.
     *
     * @return true when both values identify the same PCI BDF.
     */
    bool operator==(PciBusId const &other) const
    {
        return domain == other.domain && bus == other.bus && device == other.device && function == other.function;
    }
};
} // namespace DcgmNs

template <>
struct fmt::formatter<DcgmNs::PciBusId>
{
    constexpr auto parse(format_parse_context &ctx)
    {
        auto it  = ctx.begin();
        auto end = ctx.end();
        if (it != end && *it == 'L')
        {
            formatType = FormatType::Long;
            ++it;
        }
        else if (it != end && *it == 'S')
        {
            formatType = FormatType::Short;
            ++it;
        }

        if (it != end && *it != '}')
        {
            throw format_error("invalid format");
        }

        return it;
    }

    auto format(DcgmNs::PciBusId const &id, format_context &ctx) const -> decltype(ctx.out())
    {
        switch (formatType)
        {
            case FormatType::Normal:
                return fmt::format_to(
                    ctx.out(), "{:04x}:{:02x}:{:02x}.{:01x}", id.domain, id.bus, id.device, id.function);
            case FormatType::Short:
                return fmt::format_to(ctx.out(), "{:x}:{:x}:{:x}.{:x}", id.domain, id.bus, id.device, id.function);
            case FormatType::Long:
                return fmt::format_to(
                    ctx.out(), "{:08x}:{:02x}:{:02x}.{:01x}", id.domain, id.bus, id.device, id.function);
        }
        return ctx.out();
    }

private:
    enum class FormatType
    {
        Normal,
        Short,
        Long,
    } formatType = FormatType::Normal;
};

template <>
struct std::hash<DcgmNs::PciBusId>
{
    std::size_t operator()(DcgmNs::PciBusId const &id) const noexcept
    {
        auto const value = (static_cast<std::uint32_t>(id.domain) << 16) | (static_cast<std::uint32_t>(id.bus) << 8)
                           | (static_cast<std::uint32_t>(id.device) << 3) | static_cast<std::uint32_t>(id.function);
        return std::hash<std::uint32_t> {}(value);
    }
};

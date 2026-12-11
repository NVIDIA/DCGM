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
#include "DcgmStringHelpers.h"
#include "DcgmUtilities.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <ranges>
#include <set>
#include <string>
#include <string_view>

/*****************************************************************************/
void dcgmTokenizeString(const std::string &src, const std::string &delimiter, std::vector<std::string> &tokens)
{
    size_t pos      = 0;
    size_t prev_pos = 0;

    if (src.size() > 0)
    {
        while (pos != std::string::npos)
        {
            std::string token;
            pos = src.find(delimiter, prev_pos);

            if (pos == std::string::npos)
            {
                token = src.substr(prev_pos);
            }
            else
            {
                token    = src.substr(prev_pos, pos - prev_pos);
                prev_pos = pos + delimiter.size();
            }

            tokens.push_back(std::move(token));
        }
    }
}

/*****************************************************************************/
std::vector<std::string> dcgmTokenizeString(const std::string &src, const std::string &delimiter)
{
    std::vector<std::string> tokens;

    dcgmTokenizeString(src, delimiter, tokens);

    return tokens;
}


std::string dcgmStrToLower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

bool DcgmNs::EqualsAsciiCaseInsensitive(std::string_view lhs, std::string_view rhs)
{
    return lhs.size() == rhs.size() && std::ranges::equal(lhs, rhs, [](char left, char right) {
               return std::tolower(static_cast<unsigned char>(left)) == std::tolower(static_cast<unsigned char>(right));
           });
}

namespace DcgmNs
{
bool IsValidDiagFilename(std::string_view filename)
{
    if (filename.empty() || filename.size() >= DCGM_PATH_LEN || filename.front() == '.' || filename.front() == '-'
        || filename.find("..") != std::string_view::npos)
    {
        return false;
    }

    for (char const ch : filename)
    {
        if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-' || ch == '.')
        {
            continue;
        }
        return false;
    }
    return true;
}

std::vector<std::string_view> Split(std::string_view value, char const separator)
{
    std::vector<std::string_view> result;
    std::string_view::size_type prevPos = 0;
    std::string_view::size_type curPos  = 0;
    while (std::string_view::npos != (curPos = value.find(separator, prevPos)))
    {
        result.push_back(value.substr(prevPos, curPos - prevPos));
        prevPos = curPos + 1;
    }

    result.push_back(value.substr(prevPos));

    return result;
}

/*****************************************************************************/
namespace
{
    [[nodiscard]] bool ParseUint32Token(std::string_view token, unsigned int &out)
    {
        if (token.empty())
        {
            return false;
        }

        std::uint64_t value  = 0;
        auto const *begin    = token.data();
        auto const *end      = token.data() + token.size();
        auto const [ptr, ec] = std::from_chars(begin, end, value);
        if (ec != std::errc {} || ptr != end || value > std::numeric_limits<unsigned int>::max())
        {
            return false;
        }

        out = static_cast<unsigned int>(value);
        return true;
    }

    [[nodiscard]] bool WouldExceedMaxCount(std::size_t currentSize, std::uint64_t addCount, std::size_t maxCount)
    {
        return static_cast<std::uint64_t>(currentSize) + addCount > static_cast<std::uint64_t>(maxCount);
    }
} // namespace

/*****************************************************************************/
dcgmReturn_t ParseRangeString(std::string const &rangeStr, std::vector<unsigned int> &indices, std::size_t maxCount)
{
    if (rangeStr.empty())
    {
        return DCGM_ST_BADPARAM;
    }

    auto cpuRanges = Split(rangeStr, ',');

    for (auto range : cpuRanges)
    {
        auto rangeTokens = DcgmNs::Split(range, '-');

        if (rangeTokens.size() == 2)
        {
            unsigned int start = 0;
            unsigned int end   = 0;
            if (!ParseUint32Token(rangeTokens[0], start) || !ParseUint32Token(rangeTokens[1], end))
            {
                return DCGM_ST_BADPARAM;
            }

            if (start > end)
            {
                return DCGM_ST_BADPARAM;
            }

            std::uint64_t const count = static_cast<std::uint64_t>(end) - static_cast<std::uint64_t>(start) + 1ULL;
            if (WouldExceedMaxCount(indices.size(), count, maxCount))
            {
                return DCGM_ST_MAX_LIMIT;
            }

            indices.reserve(indices.size() + static_cast<std::size_t>(count));
            for (std::uint64_t value = start; value <= end; ++value)
            {
                indices.push_back(static_cast<unsigned int>(value));
            }
        }
        else if (rangeTokens.size() == 1)
        {
            unsigned int value = 0;
            if (!ParseUint32Token(rangeTokens[0], value))
            {
                return DCGM_ST_BADPARAM;
            }

            if (WouldExceedMaxCount(indices.size(), 1ULL, maxCount))
            {
                return DCGM_ST_MAX_LIMIT;
            }

            indices.push_back(value);
        }
        else
        {
            return DCGM_ST_BADPARAM;
        }
    }

    return DCGM_ST_OK;
}

/*****************************************************************************/
std::vector<std::string> TokenizeStringQuoted(std::string_view str, char delimiter, std::string_view quotes)
{
    std::vector<std::string> tokens;

    std::set<char> quote { quotes.begin(), quotes.end() };

    bool in = false;
    std::string_view::const_iterator s;
    for (auto it = str.begin(); it < str.end(); ++it)
    {
        if (in)
        {
            // unquoted
            if (quote.find(*s) == quote.end())
            {
                if (*it == delimiter)
                {
                    tokens.emplace_back(s, it);
                    in = false;
                }
            }
            // quoted
            else
            {
                if (*it == *s)
                {
                    ++s;
                    tokens.emplace_back(s, it);
                    in = false;
                }
            }
        }
        else
        {
            if (*it != delimiter)
            {
                s  = it;
                in = true;
            }
        }
    }

    // remaining entry
    if (in)
    {
        tokens.emplace_back(s, str.end());
    }

    return tokens;
}

/*****************************************************************************/
/**
 * @brief Strictly converts a string to an integer
 *
 * Unlike std::stoi, this requires the entire string to represent a valid integer,
 * with no extraneous characters.
 *
 * @param str The string to convert
 * @return The converted integer
 * @throws std::invalid_argument if the string isn't a valid integer
 * @throws std::out_of_range if the number is out of range for int
 */
int strictStrToInt(std::string const &str)
{
    size_t pos;
    int result = std::stoi(str, &pos);
    if (pos != str.length())
    {
        throw std::invalid_argument("extra characters after number");
    }
    return result;
}

std::string Trim(std::string_view str)
{
    if (str.empty())
    {
        return {};
    }
    auto first = std::ranges::find_if_not(str, [](char c) { return std::isspace(static_cast<unsigned char>(c)); });
    if (first == str.end())
    {
        return {};
    }
    auto last = std::ranges::find_if_not(str | std::views::reverse, [](char c) {
                    return std::isspace(static_cast<unsigned char>(c));
                }).base();
    return std::string(first, last);
}

DcgmResult<std::uint32_t> StrToUint32(std::string_view str)
{
    std::uint32_t value = 0;
    auto [_, ec]        = std::from_chars(str.data(), str.data() + str.size(), value);
    if (ec != std::errc())
    {
        log_error("Failed to parse string {} to uint32_t.", str);
        return std::unexpected(DCGM_ST_GENERIC_ERROR);
    }
    return value;
}

/*****************************************************************************/
std::string_view DcgmEntityStatusToString(DcgmEntityStatus_t status) noexcept
{
    switch (status)
    {
        case DcgmEntityStatusUnknown:
            return "UNKNOWN";
        case DcgmEntityStatusOk:
            return "OK";
        case DcgmEntityStatusUnsupported:
            return "UNSUPPORTED";
        case DcgmEntityStatusInaccessible:
            return "INACCESSIBLE";
        case DcgmEntityStatusLost:
            return "LOST";
        case DcgmEntityStatusFake:
            return "FAKE";
        case DcgmEntityStatusDisabled:
            return "DISABLED";
        case DcgmEntityStatusDetached:
            return "DETACHED";
        default:
            return "UNKNOWN";
    }
}

} // namespace DcgmNs

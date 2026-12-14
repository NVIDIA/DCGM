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
#pragma once

#include <concepts>
#include <cstddef>
#include <dcgm_structs.h>
#include <dcgm_structs_internal.h>
#include <fmt/format.h>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "DcgmUtilities.h"


/*****************************************************************************/
/*
 * Split a string using a specified delimiter, returning an array of strings in tokens[]
 *
 * Note that the src string is left unmodified, and the returned array does not contain the delimiter
 *
 * Returns: Nothing
 */
void dcgmTokenizeString(const std::string &src, const std::string &delimiter, std::vector<std::string> &tokens);


/*****************************************************************************/
/*
 * Split a string using a specified delimiter, returning an array of strings.
 *
 * Note that the src string is left unmodified, and the returned array does not contain the delimiter
 *
 * Returns: Vector of strings
 */
std::vector<std::string> dcgmTokenizeString(const std::string &src, const std::string &delimiter);

/*****************************************************************************/
/*
 * Template to null-terminate a string buffer
 */
template <typename T, size_t N>
constexpr void dcgmTerminateCharBuffer(T (&arr)[N])
{
    arr[N - 1] = '\0';
}

template <std::size_t N, std::size_t Z>
void SafeCopyTo(char (&dst)[N], char const (&src)[Z])
{
    auto result = fmt::format_to_n(dst, std::min(N, Z) - 1, "{}", src);
    *result.out = '\0';
}

template <std::size_t N, class T>
void SafeCopyTo(char (&dst)[N], T src)
    requires std::convertible_to<T, char const *>
{
    auto result = fmt::format_to_n(dst, N - 1, "{}", src);
    *result.out = '\0';
}

std::string dcgmStrToLower(std::string s);

namespace DcgmNs
{
/**
 * Checks a diagnostic output basename for safe characters and length.
 *
 * @param[in] filename Nonempty basename shorter than DCGM_PATH_LEN, containing alphanumerics, underscores,
 * hyphens or periods, without a leading period or hyphen or consecutive periods.
 * @return Whether filename satisfies these restrictions.
 */
bool IsValidDiagFilename(std::string_view filename);

/**
 * Compare two strings case-insensitively using ASCII case folding.
 *
 * @param[in] lhs First string to compare.
 * @param[in] rhs Second string to compare.
 * @return True if the strings have equal length and equal ASCII case-insensitive contents.
 */
bool EqualsAsciiCaseInsensitive(std::string_view lhs, std::string_view rhs);

/*****************************************************************************/
/**
 * Splits a string view into substrings using the specified delimiter.
 * @param[in] value         original string to split
 * @param[in] delimiter     delimiting char
 * @return vector of string views.
 * @note The returned vector does not own its items. The original memory that the value points to must outlive the
 *       returned vector. It's read-after-free error otherwise.
 */
std::vector<std::string_view> Split(std::string_view value, char delimiter);

/*****************************************************************************/
/**
 * Takes a range string \d[,\d[-\d]]... and populates a vector with the indices.
 *
 * Expansion is rejected before materialization when the inclusive cardinality of
 * a segment would make indices.size() exceed maxCount (including values already
 * present in indices and prior comma-separated segments).
 *
 * @param[in] rangeStr the string representing the range we're adding
 * @param[out] indices the vector we are populating with the numbers in the range
 * @param[in] maxCount maximum allowed size of indices after expansion
 *
 * @return DCGM_ST_OK on success
 * @return DCGM_ST_BADPARAM on a malformed range or an endpoint outside unsigned int
 * @return DCGM_ST_MAX_LIMIT when expansion would exceed maxCount
 */
dcgmReturn_t ParseRangeString(std::string const &rangeStr,
                              std::vector<unsigned int> &indices,
                              std::size_t maxCount = DCGM_GROUP_MAX_ENTITIES_V2);

template <typename TIterator>
std::string Join(TIterator start, TIterator end, std::string_view separator = "")
{
    std::string result;
    auto it = start;
    if (it != end)
    {
        result.reserve(1024);
        result.append(*it);
        ++it;

        for (; it != end; ++it)
        {
            result.append(separator);
            result.append(*it);
        }
    }

    return result;
}

template <typename TValue>
std::string Join(std::vector<TValue> const &values, std::string_view separator = "")
{
    return Join(begin(values), end(values), separator);
}

std::vector<std::string> TokenizeStringQuoted(std::string_view str, char delimiter, std::string_view quotes = {});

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
int strictStrToInt(std::string const &str);

/**
 * @brief Returns a string with leading and trailing whitespace (checked by std::isspace) removed.
 * @param str The string to trim
 * @return The trimmed string
 */
std::string Trim(std::string_view str);

/**
 * @brief Converts a string to a uint32_t
 * @param str The string to convert
 * @return The converted uint32_t on success
 * @return DCGM_ST_GENERIC_ERROR on failure
 */
DcgmResult<std::uint32_t> StrToUint32(std::string_view str);

/**
 * Convert DcgmEntityStatus_t enum to human-readable string representation
 *
 * @param[in] status Entity status enum value
 * @return String view representation of the status
 */
std::string_view DcgmEntityStatusToString(DcgmEntityStatus_t status) noexcept;

} // namespace DcgmNs

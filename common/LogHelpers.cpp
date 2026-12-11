/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <LogHelpers.h>

#include <fmt/format.h>

namespace DcgmNs::Logging
{

std::string QuoteAndEscapeLogString(std::string_view value)
{
    std::string escaped;
    escaped.reserve(value.size());
    for (auto const ch : value)
    {
        auto const c = static_cast<unsigned char>(ch);
        switch (c)
        {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            case '\b':
                escaped += "\\b";
                break;
            case '\f':
                escaped += "\\f";
                break;
            default:
                if (c < 0x20)
                {
                    escaped += fmt::format("\\x{:02X}", c);
                }
                else
                {
                    escaped.push_back(ch);
                }
                break;
        }
    }
    return fmt::format("\"{}\"", escaped);
}

} // namespace DcgmNs::Logging

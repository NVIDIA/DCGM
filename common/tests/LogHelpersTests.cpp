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
#include <catch2/catch_test_macros.hpp>

#include <LogHelpers.h>

SCENARIO("LogHelpers: quote and escape log strings")
{
    CHECK(DcgmNs::Logging::QuoteAndEscapeLogString("") == "\"\"");
    CHECK(DcgmNs::Logging::QuoteAndEscapeLogString("backslash=\\") == "\"backslash=\\\\\"");
    CHECK(DcgmNs::Logging::QuoteAndEscapeLogString("quote=\" newline=\n") == "\"quote=\\\" newline=\\n\"");
    CHECK(DcgmNs::Logging::QuoteAndEscapeLogString("\r\t\b\f\x01") == "\"\\r\\t\\b\\f\\x01\"");
}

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

#include "DcgmErrorThresholds.hpp"
#include "DcgmErrorThresholds.inl"

#include <dlfcn.h>
#include <filesystem>

template class DcgmNs::ErrorThresholds::detail::Loader<DcgmNs::ErrorThresholds::detail::LoaderDeps>;

namespace DcgmNs::ErrorThresholds::detail
{

std::filesystem::path LoaderDeps::GetCurrentModuleDirectory()
{
    Dl_info info {};
    if (dladdr(reinterpret_cast<void const *>(&LoaderDeps::GetCurrentModuleDirectory), &info) == 0
        || info.dli_fname == nullptr)
    {
        log_error("Failed to determine the current module location via dladdr.");
        return {};
    }

    std::error_code ec;
    auto const modulePath = std::filesystem::weakly_canonical(info.dli_fname, ec);
    if (ec)
    {
        log_error("Failed to canonicalize the current module path '{}': {}", info.dli_fname, ec.message());
        return {};
    }

    return modulePath.parent_path();
}

std::filesystem::path LoaderDeps::GetDefaultThresholdsDirectory()
{
    return std::filesystem::path { c_defaultPackageRoot } / c_relativeDirectory;
}

std::filesystem::path LoaderDeps::GetOverrideThresholdsDirectory()
{
    return std::filesystem::path { c_overrideDirectory };
}

} // namespace DcgmNs::ErrorThresholds::detail

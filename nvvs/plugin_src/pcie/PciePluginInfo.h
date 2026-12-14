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
#pragma once

#include <cstddef>

extern "C" {

/**
 * Returns the field IDs the PCIe plugin asks the diagnostic to watch.
 *
 * @param[out] fieldCount Number of IDs in the returned array.
 * @return Pointer to the plugin's static field-ID table. The pointer remains valid
 *         for the lifetime of the plugin.
 */
unsigned int const *GetFieldIds(size_t &fieldCount);
}

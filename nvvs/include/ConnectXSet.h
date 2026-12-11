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

#include "EntitySet.h"

#include <dcgm_structs.h>

#include <memory>
#include <vector>

/**
 * Entity set for `DCGM_FE_CONNECTX` (NVIDIA ConnectX network adapters).
 *
 * Created by `MakeConnectXSet` for a requested ConnectX test whenever no entity
 * selection (`-i` or `-g`) is provided on the diag command line, so that tests whose
 * `targetEntityGroup == DCGM_FE_CONNECTX` (such as `nic_eud`) can be dispatched
 * against a plugin that discovers its own devices. The set is intentionally
 * empty: the nic_eud plugin enumerates ConnectX entities at runtime via
 * `dcgmGetEntityGroupEntities(DCGM_FE_CONNECTX)` rather than honoring a
 * user-supplied list.
 */
class ConnectXSet final : public EntitySet
{
public:
    ConnectXSet();
};

/**
 * Build a `ConnectXSet` for the diag when no entity selection is active.
 *
 * @param[in] entityGroups Vector of entity group pairs from the diag command line.
 *                         Empty when no entity selection (`-i`/`-g`) was provided.
 *
 * @return Unique pointer to an empty `ConnectXSet` when `entityGroups` is empty
 *         (the diag runs across all entities; nic_eud is eligible), otherwise
 *         returns `nullptr` (the user narrowed scope via `-i`/`-g`; nic_eud is
 *         silently excluded from any battery that would otherwise include it).
 */
std::unique_ptr<EntitySet> MakeConnectXSet(std::vector<dcgmGroupEntityPair_t> const &entityGroups);

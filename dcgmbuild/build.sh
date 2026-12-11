#!/usr/bin/env bash

# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

set -o errexit -o pipefail -o nounset

# Override this as desired, but if you want to be able to reuse caches from the
# CI jobs, we need to match the CI value
export JOBS="${JOBS:-16}" # The CI fallback is 8, try that if you get cache misses

if [[ ${DEBUG_BUILD_SCRIPT:-} -eq 1 ]]; then
    PS4='$LINENO: ' # to see line numbers
    set -x          # to enable debugging
    set -v          # to see actual lines and not just side effects
fi

usage()
{
    echo "Usage: $0 [STAGE] [--arch ARCHITECTURE]..." >&2
}

# Check CLI
STAGE='dcgmbuild'
STAGE_SPECIFIED='false'
ARCH_FLAGS=()
while [[ $# -gt 0 ]]
do
    case $1 in
        --arch)
            if [[ $# -lt 2 || $2 == -* ]]
            then
                echo "$0: --arch requires an architecture" >&2
                usage
                exit 2
            fi
            ARCH_FLAGS+=("$2")
            shift 2
            ;;
        --*)
            echo "$0: unknown argument: $1" >&2
            usage
            exit 2
            ;;
        *)
            if [[ $STAGE_SPECIFIED == 'true' ]]
            then
                echo "$0: multiple stages specified: $STAGE and $1" >&2
                usage
                exit 2
            fi
            STAGE=$1
            STAGE_SPECIFIED='true'
            shift
            ;;
    esac
done

if [[ ${#ARCH_FLAGS[@]} -eq 0 ]]
then
    ARCH_FLAGS=(x86_64 aarch64)
fi
export ARCHITECTURES="$(IFS=,; echo "${ARCH_FLAGS[*]}")"


BAKE_ARGS=()

# Add dependency download argument flags
while IFS= read -r FLAG
do
    BAKE_ARGS+=("$FLAG")
done < <(./dependency_flags.sh bake)

GIT_COMMIT=$(git rev-parse HEAD 2>/dev/null)

if [[ $? -eq 0 ]]
then
    if ! git diff-index --exit-code --quiet HEAD
    then
        GIT_COMMIT+='-dirty'
    fi

    export GIT_COMMIT
    export GIT_REFERENCE="$(git rev-parse --abbrev-ref HEAD)"
fi


docker buildx bake "${BAKE_ARGS[@]}" "$STAGE"

#!/usr/bin/env bash

# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

set -o errexit -o pipefail -o noclobber -o nounset

if [[ ${DEBUG_BUILD_SCRIPT:-0} -eq 1 ]]; then
    PS4='$LINENO: ' # to see line numbers
    set -x          # to enable debugging
    set -v          # to see actual lines and not just side effects
fi

SCRIPTPATH="$(realpath "${BASH_SOURCE[0]}")"
DIR="$(dirname "$SCRIPTPATH")"
PROJECT="$(basename "$DIR")"

DCGM_SKIP_LFS_INSTALL=${DCGM_SKIP_LFS_INSTALL:-0}
DCGM_SKIP_PYTHON_LINTING=${DCGM_SKIP_PYTHON_LINTING:-0}
PRINT_UNCOMMITED_CHANGES=${PRINT_UNCOMMITED_CHANGES:-0}

function die() {
    echo "$@" >&2
    exit 1
}

function usage() {
    echo "Buildscript for the DCGM project
Usage: ${0} [options] [-- [any additional cmake arguments]]
    Where options are:
        -d --debug                                         : Make debug build of the DCGM (CMAKE_BUILD_TYPE=Debug)
        -r --release                                       : Make release build of the DCGM (CMAKE_BUILD_TYPE=RelWithDebInfo)
           --coverage                                      : Generated build dumps coverage information
        -p --packages                                      : Generate tar.gz packages once the build is done
           --deb                                           : Generate *.deb packages once the build is done
           --rpm                                           : Generate *.rpm packages once the build is done
        -c --clean                                         : Make clean rebuild
        -a --arch <arch>                                   : Make build for specified architecture. Supported are: amd64, aarch64
        -n --no-tests                                      : Do not run build-time tests
           --no-install                                    : Do not perform local installation to the _out directory
           --no-ccache                                     : Do not use ccache and sccache (for Rust) during the build
           --address-san                                   : Turn on AddressSanitizer
           --thread-san                                    : Turn on ThreadSanitizer
           --ub-san                                        : Turn on UndefinedSanitizer
           --leak-san                                      : Turn on LeakSanitizer
           --gcc-analyzer                                  : Turn on GCC static analysis
           --vmware                                        : Make vmware build of the DCGM
           --debug-find                                    : Print debug logging while performing system introspection
           --debug-find-pkg <name>[,<additional names>...] : As --debug-find, but for a specificied subset of packages
        -h --help            : This information

    Default options are: --release --arch amd64

    Example: ${0} --release --debug --arch amd64 --arch arm64 --clean --packages
        That will build both debug and release binaries for amd64 and arm64 architectures
        and make .tar.gz packages. Output directories will be deleted before builds.
    Example: ${0} --debug -- -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON

    The following ENV VARIABLES may be defined:
    DCGM_DOCKER_IMAGE   : Overrides docker image that will be used for build
    NPROC               : Specifies number of parallel builds allowed. Equals to -jNPROC
    DCGM_SKIP_LFS_INSTALL    : Set to 1 if you want to skip git-lfs verification and installation
    DCGM_SKIP_PYTHON_LINTING : Set to 1 if you do not want running pylint after each build
    PRINT_UNCOMMITED_CHANGES : Set to 1 if you want to print current uncommitted git changes

    Note: Sanitizers (--*-san) will turn off static linking with libstdc++ and non-test packages
          will be disabled as well. Testing packages will contain shared libstdc++ and corresponding
          sanitizer libraries next to the DCGM executables in /usr/share/dcgm_tests/apps/amd64.
          Please also reference https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html for
          sanitizers compatibility."
}

LONGOPTS=address-san,arch:,clean,coverage,deb,debug,debug-find,debug-find-pkg:,gcc-analyzer,help,leak-san,no-ccache,no-install,no-tests,packages,release,rpm,thread-san,ub-san,vmware
SHORTOPTS=drsa:pchn

! PARSED=$(getopt --options=${SHORTOPTS} --longoptions=${LONGOPTS} --name "${0}" -- "$@")
test ${PIPESTATUS[0]} -eq 0 || die "Failed to parse arguments"

eval set -- "${PARSED}"

declare -a architectures
declare -a build_arguments
declare -a cmake_arguments
declare -a cmake_build_types
declare -a intodocker_arguments

intodocker_arguments=(
    --env DCGM_SKIP_PYTHON_LINTING=$DCGM_SKIP_PYTHON_LINTING
    --env PRINT_UNCOMMITED_CHANGES=$PRINT_UNCOMMITED_CHANGES)

for VARIABLE in BUILD_NUMBER DEBUG_BUILD_SCRIPT NPROC
do
    if [[ -n "${!VARIABLE:-}" ]]; then
       intodocker_arguments+=(--env "$VARIABLE=${!VARIABLE}")
    fi
done

CCACHE=1
CLEAN=0
COVERAGE=0
DEB=0
INSTALL=1
OS=Linux
RPM=0
TESTS=1
TGZ=0
VMWARE=0

while [[ $# -ne 0 ]]; do
    case "$1" in
        --address-san)
            cmake_arguments+=(-D ADDRESS_SANITIZER=ON)
            ;;
        --arch|-a)
            architectures+=($2)
            shift 2
            continue
            ;;
        --clean|-c)
            CLEAN=1
            ;;
        --coverage)
            COVERAGE=1
            cmake_arguments+=(-D DCGM_BUILD_COVERAGE=ON)
            ;;
        --deb)
            DEB=1
            ;;
        --debug|-d)
            cmake_build_types+=(Debug)
            ;;
        --debug-find)
            cmake_arguments+=(--debug-find)
            ;;
        --debug-find-pkg)
            cmake_arguments+=(--debug-find-pkg=$2)
            build_arguments+=($1 $2)
            shift 2
            continue
            ;;
        --gcc-analyzer)
            cmake_arguments+=(-D GCC_ANALYZER=ON)
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        --leak-san)
            cmake_arguments+=(-D LEAK_SANITIZER=ON)
            ;;
        --no-ccache)
            CCACHE=0
            ;;
        --no-install)
            INSTALL=0
            ;;
        --no-tests|-n)
            TESTS=0
            ;;
        --packages|-p)
            TGZ=1
            ;;
        --release|-r)
            cmake_build_types+=(RelWithDebInfo)
            ;;
        --rpm)
            RPM=1
            ;;
        --thread-san)
            cmake_arguments+=(-D THREAD_SANITIZER=ON)
            ;;
        --ub-san)
            cmake_arguments+=(-D UB_SANITIZER=ON)
            ;;
        --vmware)
            cmake_arguments+=(-D VMWARE=ON)
            VMWARE=1
            OS=VMware
            ;;
        --)
            shift
            break
            ;;
        *)
            die "Unrecognized argument: $1"
            ;;
    esac

    build_arguments+=($1)
    shift
done

# Handle ccache
if [[ $CCACHE -eq 1 ]]; then
    intodocker_arguments+=(--ccache)
fi

cmake_arguments+=(-D BUILD_TESTING=$TESTS)

# Set by the host side of this script when it re-enters through the container,
# so their presence marks that nested call: whoever ran first already asked git.
if [[ -z "${GIT_COMMIT_SHA:-}" ]] && git rev-parse --git-dir >/dev/null 2>&1; then
    # diff-index compares cached stat data, not file contents, and never
    # refreshes it. Under rootless Docker a host-shared worktree mismatches on
    # ownership alone, which would mark every tracked file modified.
    git update-index --refresh >/dev/null || true

    GIT_COMMIT_SHA=$(git rev-parse HEAD)
    git diff-index --quiet HEAD -- || GIT_COMMIT_SHA+="(dirty)"

    GIT_COMMIT_REF=$(git for-each-ref --count=1 --format='%(refname:short)' --points-at HEAD)

    if [[ "${PRINT_UNCOMMITED_CHANGES}" == "1" ]]; then
        git diff-index --patch HEAD --
    fi
fi

if [[ ${DCGM_BUILD_INSIDE_DOCKER:-0} -eq 0 ]]; then
    if [[ $DCGM_SKIP_LFS_INSTALL -eq 0 ]]; then
        if ! git config --local --get filter.lfs.smudge > /dev/null; then
            echo 'Installing git-lfs locally'
            git-lfs install --local
        fi
        git lfs pull
    fi

    intodocker_arguments+=(
        --env "GIT_COMMIT_SHA=${GIT_COMMIT_SHA:-unknown}"
        --env "GIT_COMMIT_REF=${GIT_COMMIT_REF:-unknown}")

    for architecture in "${architectures[@]:-amd64}"; do
        "$DIR/intodocker.sh" "${intodocker_arguments[@]}" \
                             --arch $architecture \
                             -- ./build.sh "${build_arguments[@]}" -- "$@"
    done

    exit
fi

test -v ARCHITECTURE || die "
Required ARCHITECTURE environment variable is not defined in the build
environment. Please check if you are using the proper DCGM build container."

cmake_arguments+=(
    -D GIT_COMMIT_SHA="${GIT_COMMIT_SHA:-unknown}"
    -D GIT_COMMIT_REF="${GIT_COMMIT_REF:-unknown}")

# Docker can run this script as a numeric UID without a writable HOME. In that
# case Cargo falls back to /.cargo and fails while updating the registry cache.
export CARGO_HOME="${CARGO_HOME:-$DIR/_out/cargo-home}"
mkdir --parents "$CARGO_HOME"

if [[ "${RUSTC_WRAPPER:-}" == *sccache* ]] && command -v sccache > /dev/null; then
    # Start the daemon before Ninja launches Cargo custom commands. If sccache
    # daemonizes from inside a Ninja rule, it can keep that rule's output pipe
    # open after Cargo exits and make Ninja appear hung on a defunct shell.
    # Serialize daemon startup across builds sharing the container.
    flock -n "${SCCACHE_START_SERVER_LOCK:-/tmp/sccache-start-server.lock}" "${RUSTC_WRAPPER}" --start-server || true
fi
export CMAKE_BUILD_PARALLEL_LEVEL=${NPROC:-$(nproc)}

CMAKE_SOURCE_DIR="$DIR"

declare -A CMAKE_INSTALL_LIBDIR
CMAKE_INSTALL_LIBDIR[DEB]=lib/$TARGET
CMAKE_INSTALL_LIBDIR[RPM]=lib64
CMAKE_INSTALL_LIBDIR[TGZ]=lib/$TARGET

declare -A CMAKE_INSTALL_SO_NO_EXE
CMAKE_INSTALL_SO_NO_EXE[DEB]=TRUE
CMAKE_INSTALL_SO_NO_EXE[RPM]=FALSE
CMAKE_INSTALL_SO_NO_EXE[TGZ]=FALSE

aarch64=aarch64
x86_64=amd64

Cuda_LIBRARY_CACHE_DIR="$PWD/_out/build/cuda-library-cache"
mkdir -p "$Cuda_LIBRARY_CACHE_DIR"
cmake_arguments+=(-D Cuda_LIBRARY_CACHE_DIR="$Cuda_LIBRARY_CACHE_DIR")

if command -v ninja > /dev/null; then
    cmake_arguments+=(-G Ninja)
fi

for CMAKE_BUILD_TYPE in "${cmake_build_types[@]:-RelWithDebInfo}"; do
    SUFFIX=$OS-${!ARCHITECTURE}-${CMAKE_BUILD_TYPE,,}
    CMAKE_BINARY_DIR="$DIR/_out/build/$SUFFIX"
    CMAKE_INSTALL_PREFIX="$DIR/_out/$SUFFIX"

    [[ $CLEAN -eq 0 ]] || rm -rf "$CMAKE_BINARY_DIR" "$CMAKE_INSTALL_PREFIX"
    mkdir --parents "$CMAKE_INSTALL_PREFIX"

    (set -x;
     cmake -S "$CMAKE_SOURCE_DIR" \
           -B "$CMAKE_BINARY_DIR" \
           -U CMAKE_INSTALL_LIBDIR \
           -D CMAKE_BUILD_TYPE=$CMAKE_BUILD_TYPE \
           -D CMAKE_INSTALL_PREFIX=$CMAKE_INSTALL_PREFIX \
           -D CMAKE_INSTALL_SO_NO_EXE=FALSE \
           "${cmake_arguments[@]}" \
           "$@")

    cp --force "$CMAKE_BINARY_DIR/compile_commands.json" "$CMAKE_SOURCE_DIR/"

    (set -x; cmake --build "$CMAKE_BINARY_DIR" --target cuda-library-cache)
    (set -x; cmake --build "$CMAKE_BINARY_DIR")

    if [[ $TESTS -eq 1 ]]; then
        if [[ $DCGM_SKIP_PYTHON_LINTING -eq 0 ]]; then
            >&2 echo "Linting Python code"
            pushd "${DIR}/testing/python3"
            export PYLINTHOME="$CMAKE_BINARY_DIR/pylint_out"
            mkdir --parents "$PYLINTHOME"
            find . -type f -name '*.py' | xargs pylint --rcfile pylintrc
            popd
        fi

        (set -x; ctest --output-on-failure --parallel "${NPROC:-$(nproc)}" --test-dir "$CMAKE_BINARY_DIR")

        # Keep `cargo test --workspace` on the same triple as Corrosion.
        case "${ARCHITECTURE}" in
            x86_64)
                DCGM_RUST_CARGO_TARGET=x86_64-unknown-linux-gnu
                ;;
            aarch64)
                DCGM_RUST_CARGO_TARGET=aarch64-unknown-linux-gnu
                ;;
            *)
                die "Unsupported ARCHITECTURE=${ARCHITECTURE} for Rust workspace tests"
                ;;
        esac

        command -v cargo > /dev/null ||
            die "cargo is required to run Rust workspace tests when build-time testing is enabled (BUILD_TESTING=ON), but it was not found in PATH"

        cargo_profile_args=()
        if [[ "${CMAKE_BUILD_TYPE,,}" != "debug" ]]; then
            cargo_profile_args+=(--release)
        fi

        if [[ $COVERAGE -eq 1 ]]; then
            (set -x;
             cmake --build "$CMAKE_BINARY_DIR" --target coverage-html coverage-cobertura)
        else
            (set -x;
             cargo test \
                 --manifest-path "$CMAKE_SOURCE_DIR/Cargo.toml" \
                 --workspace \
                 --locked \
                 --no-fail-fast \
                 --target "${DCGM_RUST_CARGO_TARGET}" \
                 "${cargo_profile_args[@]}")
        fi
    fi

    test $INSTALL -eq 0 || (set -x; cmake --install "$CMAKE_BINARY_DIR")

    pushd "$CMAKE_BINARY_DIR"

    for GENERATOR in ${!CMAKE_INSTALL_LIBDIR[@]}; do
        if [[ ${!GENERATOR} -eq 1 ]]; then
            (set -x;
             cmake -S "$CMAKE_SOURCE_DIR" \
                   -B "$CMAKE_BINARY_DIR" \
                   -D CMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR[$GENERATOR]} \
                   -D CMAKE_INSTALL_SO_NO_EXE=${CMAKE_INSTALL_SO_NO_EXE[$GENERATOR]};
             cmake --build "$CMAKE_BINARY_DIR";
             cpack -G $GENERATOR --verbose)
        fi
    done

    if [[ $VMWARE -eq 0 ]]; then
        pushd dcgm_config

        (set -x;
         cmake -S "$CMAKE_BINARY_DIR/dcgm_config" -B "$CMAKE_BINARY_DIR/dcgm_config";
         cmake --build "$CMAKE_BINARY_DIR/dcgm_config")

        for GENERATOR in RPM DEB; do
            test ${!GENERATOR} -eq 0 || (set -x; cpack -G $GENERATOR)
        done

        popd
    fi

    find . -regex '.*_CPack_Packages.*' -prune \
           -o \( -name '*.tar.gz' -o -name '*.deb' -o -name '*.ddeb' -o -name '*.rpm' \) \
           -exec mv --verbose \
                    --target-directory "$CMAKE_INSTALL_PREFIX" {} +

    find . -name '*rt.props' \
           -exec cp --force \
                    --verbose \
                    --target-directory "$CMAKE_INSTALL_PREFIX" {} +

    popd
done

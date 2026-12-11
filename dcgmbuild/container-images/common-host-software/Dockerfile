# syntax=docker/dockerfile:1.6

# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

FROM base_image AS common-host-software-base

ENV DEBIAN_FRONTEND=noninteractive

RUN set -eux; \
    apt update; \
    apt full-upgrade --quiet --assume-yes; \
    apt install --quiet --assume-yes --no-install-recommends \
        bzip2 \
        build-essential \
        cmake-format \
        cpio \
        curl \
        dwz \
        elfutils \
        file \
        gettext \
        graphviz \
        libcapture-tiny-perl \
        libcurl4-openssl-dev \
        libdatetime-perl \
        libedit-dev \
        libssl-dev \
        make \
        ninja-build \
        parallel \
        patch \
        pkg-config \
        pylint \
        python3 \
        python3-pip \
        python3-venv \
        qemu-system-arm \
        qemu-user \
        rpm \
        rsync \
        software-properties-common \
        unzip \
        vim \
        wget \
        xz-utils \
        yq; \
    apt clean --quiet --assume-yes; \
    rm -rf /var/lib/apt/lists/*

# Ideally we'd install all python packages through apt. However, for some tools
# we use features introduced in a newer major version than is packaged.
# Therefore, we choose to install all python packages into a virtual environment
RUN --mount=type=bind,source=requirements.txt,target=/tmp/requirements.txt \
    set -eux; \
    python3 -m venv /opt/python-venv; \
    /opt/python-venv/bin/pip install \
        --no-cache-dir \
        --quiet \
        --requirement /tmp/requirements.txt; \
    # Downstream images install additional packages
    chmod -R o+w /opt/python-venv
ENV PATH="/opt/python-venv/bin${PATH:+:$PATH}"

FROM common-host-software-base AS builder

ARG JOBS
ENV MAKEFLAGS="--jobs=${JOBS}"
ENV CMAKE_BUILD_PARALLEL_LEVEL="${JOBS}"

FROM builder AS builder-ccache
ARG CCACHE_URL
ARG CCACHE_SHA256SUM
ADD --link --checksum=${CCACHE_SHA256SUM} ${CCACHE_URL} /downloads/ccache.tar.xz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir ccache
tar xf /downloads/ccache.tar.xz --strip-components=1 -C ccache
make -C ccache prefix=/opt/install install

rm -rf ccache
EOF

FROM builder AS builder-cmake
ARG CMAKE_URL
ARG CMAKE_SHA256SUM
ADD --link --checksum=${CMAKE_SHA256SUM} ${CMAKE_URL} /downloads/cmake.sh
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir -p /opt/install
bash /downloads/cmake.sh --prefix=/opt/install --skip-license
mv /opt/install/man /opt/install/share
EOF

FROM builder AS builder-git
ARG GIT_URL
ARG GIT_SHA256SUM
ADD --link --checksum=${GIT_SHA256SUM} ${GIT_URL} /downloads/git.tar.xz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir git
tar xf /downloads/git.tar.xz -C git --strip-components=1

# Git bakes its prefix into the binary (e.g. the exec-path used to find
# helpers such as git-remote-https), so configure for the final location and
# stage the install via DESTDIR before relocating it to /opt/install
(cd git; ./configure --prefix=/usr/local)
make -C git DESTDIR=/opt/staging install
mv /opt/staging/usr/local /opt/install

rm -rf git /opt/staging
EOF

FROM builder-git AS builder-git-lfs
ARG GIT_LFS_URL
ARG GIT_LFS_SHA256SUM
ADD --link --checksum=${GIT_LFS_SHA256SUM} ${GIT_LFS_URL} /downloads/git-lfs.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

# For git
export PATH="/opt/install/bin${PATH:+:$PATH}"

mkdir git-lfs
tar xf /downloads/git-lfs.tar.gz -C git-lfs --strip-components=1
PREFIX=/opt/install git-lfs/install.sh

rm -rf git-lfs
EOF

FROM builder AS builder-lcov
ARG LCOV_URL
ARG LCOV_SHA256SUM
ADD --link --checksum=${LCOV_SHA256SUM} ${LCOV_URL} /downloads/lcov.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir lcov
tar xf /downloads/lcov.tar.gz -C lcov --strip-components=1

# lcov rewrites its scripts with the install prefix, so install for the final
# location via DESTDIR and relocate to /opt/install
make -C lcov PREFIX=/usr/local DESTDIR=/opt/staging install
mv /opt/staging/usr/local /opt/install
rm -rf lcov /opt/staging
EOF

FROM builder AS builder-ripgrep
ARG RIPGREP_URL
ARG RIPGREP_SHA256SUM
ADD --link --checksum=${RIPGREP_SHA256SUM} ${RIPGREP_URL} /downloads/ripgrep.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir ripgrep
tar xzf /downloads/ripgrep.tar.gz -C ripgrep --strip-components=1

mkdir -p /opt/install/bin/
cp -a ripgrep/rg /opt/install/bin/
rm -rf ripgrep
EOF

FROM builder AS builder-sccache
ARG SCCACHE_URL
ARG SCCACHE_SHA256SUM
ADD --link --checksum=${SCCACHE_SHA256SUM} ${SCCACHE_URL} /downloads/sccache.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir sccache
tar xzf /downloads/sccache.tar.gz -C sccache --strip-components=1

mkdir -p /opt/install/bin/
cp -a sccache/sccache /opt/install/bin/
rm -rf sccache
EOF

FROM common-host-software-base

# Clang does not get built, instead we install its packages. As a result, we
# cannot simply copy over new files since internal apt lists get updated
ARG CLANG_URL
ARG CLANG_SHA256SUM
ADD --link --checksum=${CLANG_SHA256SUM} ${CLANG_URL} /downloads/llvm.sh
RUN --mount=type=bind,source=scripts/clang.sh,target=/tmp/scripts/clang.sh \
    /tmp/scripts/clang.sh

RUN --mount=type=bind,from=builder-ccache,source=/,target=/tmp/stages/ccache \
    --mount=type=bind,from=builder-cmake,source=/,target=/tmp/stages/cmake \
    --mount=type=bind,from=builder-git,source=/,target=/tmp/stages/git \
    --mount=type=bind,from=builder-git-lfs,source=/,target=/tmp/stages/git-lfs \
    --mount=type=bind,from=builder-lcov,source=/,target=/tmp/stages/lcov \
    --mount=type=bind,from=builder-ripgrep,source=/,target=/tmp/stages/ripgrep \
    --mount=type=bind,from=builder-sccache,source=/,target=/tmp/stages/sccache \
    set -eux; \
    for STAGE_ROOT in /tmp/stages/*; do \
        cp -a ${STAGE_ROOT}/opt/install/* /usr/local/; \
    done

# Install LFS hooks for all users
RUN git lfs install --system

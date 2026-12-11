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

FROM toolchain AS builder

ENV CC=/opt/cross/bin/$TARGET-gcc
ENV CPP=/opt/cross/bin/$TARGET-cpp
ENV CXX=/opt/cross/bin/$TARGET-g++
ENV AS=/opt/cross/bin/$TARGET-as
ENV LD=/opt/cross/$TARGET/bin/mold

ENV CMAKE_STAGING_PREFIX=/tmp/$TARGET/usr/local
ENV CMAKE_INSTALL_PREFIX=/usr/local
ENV CMAKE_BUILD_TYPE=RelWithDebInfo

ARG JOBS
ENV MAKEFLAGS="--jobs=${JOBS}"
ENV CMAKE_BUILD_PARALLEL_LEVEL="${JOBS}"

RUN set -eux; \
    apt update; \
    apt install --quiet --assume-yes \
        autoconf \
        automake \
        libtool; \
    apt autoremove --purge --quiet --assume-yes; \
    apt clean --quiet --assume-yes; \
    rm -rf /var/lib/apt/lists/*

FROM builder AS builder-boost
ARG BOOST_URL
ARG BOOST_SHA256SUM
ADD --link --checksum=${BOOST_SHA256SUM} ${BOOST_URL} /boost.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents boost/src
tar xf /boost.tar.gz -C boost/src --strip-components=1

cat <<EOF2 > boost/src/user-config.jam
using gcc : $ARCHITECTURE : $CC ;
EOF2

pushd boost/src
./bootstrap.sh --prefix=$CMAKE_STAGING_PREFIX \
               --without-libraries=regex,mpi,graph,graph_parallel,python,contract

CFLAGS="${CFLAGS:+$CFLAGS }-fPIC"
CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-fPIC"

#statx is only available since glibc 2.28 and we are using 2.27
./b2 --user-config=./user-config.jam \
     --prefix=$CMAKE_STAGING_PREFIX \
     --layout=system \
     --without-python \
     cflags=$CFLAGS \
     cxxflags=$CXXFLAGS \
     define=BOOST_FILESYSTEM_DISABLE_STATX \
     link=static \
     toolset=gcc-$ARCHITECTURE \
     variant=release \
     install
popd

rm -rf boost
EOF

FROM builder AS builder-catch2
ARG CATCH2_URL
ARG CATCH2_SHA256SUM
ADD --link --checksum=${CATCH2_SHA256SUM} ${CATCH2_URL} /catch2.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents catch2/src
tar xf /catch2.tar.gz -C catch2/src --strip-components=1

# Unit tests are not installed for client consumption. As such, it unnecessary
# to build it as a static library or with position independent code
cmake \
    -S catch2/src \
    -B catch2/build \
    -D BUILD_TESTING=OFF \
    -D CATCH_INSTALL_DOCS=OFF \
    -D CMAKE_POSITION_INDEPENDENT_CODE=ON \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX

cmake --build catch2/build
cmake --install catch2/build

rm -rf catch2
EOF

FROM builder AS builder-fmt
ARG FMT_URL
ARG FMT_SHA256SUM
ADD --link --checksum=${FMT_SHA256SUM} ${FMT_URL} /fmt.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents fmt/src
tar xf /fmt.tar.gz -C fmt/src --strip-components=1

cmake \
    -S fmt/src \
    -B fmt/build \
    -D BUILD_SHARED_LIBS=OFF \
    -D CMAKE_POSITION_INDEPENDENT_CODE=ON \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX \
    -D FMT_DOC=OFF \
    -D FMT_TEST=OFF

cmake --build fmt/build
cmake --install fmt/build

rm -rf fmt
EOF

FROM builder AS builder-jsoncpp
ARG JSONCPP_URL
ARG JSONCPP_SHA256SUM
ADD --link --checksum=${JSONCPP_SHA256SUM} ${JSONCPP_URL} /jsoncpp.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents jsoncpp/src
tar xf /jsoncpp.tar.gz -C jsoncpp/src --strip-components=1

cmake \
    -B jsoncpp/build \
    -S jsoncpp/src \
    -D BUILD_SHARED_LIBS=OFF \
    -D CMAKE_POSITION_INDEPENDENT_CODE=ON \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX \
    -D BUILD_OBJECT_LIBS=OFF \
    -D BUILD_STATIC_LIBS=ON \
    -D JSONCPP_WITH_CMAKE_PACKAGE=ON \
    -D JSONCPP_WITH_EXAMPLE=OFF \
    -D JSONCPP_WITH_POST_BUILD_UNITTEST=OFF \
    -D JSONCPP_WITH_STRICT_ISO=OFF \
    -D JSONCPP_WITH_TESTS=OFF

cmake --build jsoncpp/build
cmake --install jsoncpp/build

rm -rf jsoncpp
EOF

FROM builder AS builder-libevent
ARG LIBEVENT_URL
ARG LIBEVENT_SHA256SUM
ADD --link --checksum=${LIBEVENT_SHA256SUM} ${LIBEVENT_URL} /libevent.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents libevent
tar xf /libevent.tar.gz -C libevent --strip-components=1

# Libevent's CMake doesn't obey conventions, patch it
pushd libevent
cat <<EOF2 | patch CMakeLists.txt
diff --git a/CMakeLists.txt b/CMakeLists.txt
index 142d913..85fdba9 100644
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -19,7 +19,7 @@
 #       start libevent.sln
 #

-cmake_minimum_required(VERSION 3.1 FATAL_ERROR)
+cmake_minimum_required(VERSION 4.0 FATAL_ERROR)

 if (POLICY CMP0054)
     cmake_policy(SET CMP0054 NEW)
@@ -1453,7 +1453,7 @@ endif()
 #

 set(EVENT_INSTALL_CMAKE_DIR
-    "\${CMAKE_INSTALL_PREFIX}/lib/cmake/libevent")
+    "lib/cmake/libevent")

 export(PACKAGE libevent)


EOF2
popd

cmake \
    -S libevent \
    -B build \
    -D CMAKE_POSITION_INDEPENDENT_CODE=ON \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX \
    -D EVENT__LIBRARY_TYPE=STATIC \
    -D EVENT__DISABLE_OPENSSL=ON
cmake --build build --target install

rm -rf libevent
EOF

FROM builder AS builder-libnuma
ARG LIBNUMA_URL
ARG LIBNUMA_SHA256SUM
ADD --link --checksum=${LIBNUMA_SHA256SUM} ${LIBNUMA_URL} /libnuma.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents libnuma/src
tar xf /libnuma.tar.gz -C libnuma/src --strip-components=1

mkdir --parents $CMAKE_STAGING_PREFIX/include
install --mode 644 libnuma/src/numa.h $CMAKE_STAGING_PREFIX/include/

mkdir --parents $CMAKE_STAGING_PREFIX/share/licenses/libnuma
install --mode 644 libnuma/src/LICENSE.LGPL2.1 $CMAKE_STAGING_PREFIX/share/licenses/libnuma/

rm -rf libnuma
EOF

FROM builder AS builder-plog
ARG PLOG_URL
ARG PLOG_SHA256SUM
ADD --link --checksum=${PLOG_SHA256SUM} ${PLOG_URL} /plog.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents plog/src
tar xf /plog.tar.gz -C plog/src --strip-components=1

cmake -S plog/src -B plog/build \
    -D PLOG_BUILD_SAMPLES=OFF \
    -D CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX

cmake --install plog/build

rm -rf plog
EOF

FROM builder AS builder-tclap
ARG TCLAP_URL
ARG TCLAP_TAG
ADD --link ${TCLAP_URL}#${TCLAP_TAG} /tclap
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

cmake \
    -S /tclap \
    -B tclap/build \
    -D BUILD_EXAMPLES=OFF \
    -D BUILD_UNITTESTS=OFF \
    -D BUILD_DOC=OFF \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX

cmake --install tclap/build --component lib

rm -rf tclap
EOF

FROM builder AS builder-yaml
ARG YAML_CPP_URL
ARG YAML_CPP_SHA256SUM
ADD --link --checksum=${YAML_CPP_SHA256SUM} ${YAML_CPP_URL} /yaml-cpp.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents yaml-cpp/src
tar xf /yaml-cpp.tar.gz -C yaml-cpp/src --strip-components=1

cmake \
    -S yaml-cpp/src \
    -B yaml-cpp/build \
    -D BUILD_SHARED_LIBS=OFF \
    -D BUILD_TESTING=OFF \
    -D CMAKE_CXX_FLAGS='-Wno-unused-variable' \
    -D CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -D CMAKE_POSITION_INDEPENDENT_CODE=ON  \
    -D CMAKE_STAGING_PREFIX=$CMAKE_STAGING_PREFIX \
    -D YAML_CPP_FORMAT_SOURCE=OFF

cmake --build yaml-cpp/build
cmake --install yaml-cpp/build

rm -rf yaml-cpp
EOF

FROM builder AS builder-zlib
ARG ZLIB_URL
ARG ZLIB_SHA256SUM
ADD --link --checksum=${ZLIB_SHA256SUM} ${ZLIB_URL} /zlib.tar.gz
RUN <<'EOF'
#!/usr/bin/env bash
set -eux

mkdir --parents zlib/{src,build}
tar xf /zlib.tar.gz -C zlib/src --strip-components=1

pushd zlib/build

export CFLAGS="${CFLAGS:+$CFLAGS }-fPIC -Wno-error"
../src/configure --prefix=$CMAKE_STAGING_PREFIX

make
make install
popd

rm -rf zlib
EOF

FROM toolchain

RUN --mount=type=bind,from=builder-boost,source=/,target=/tmp/stages/boost \
    --mount=type=bind,from=builder-catch2,source=/,target=/tmp/stages/catch2 \
    --mount=type=bind,from=builder-fmt,source=/,target=/tmp/stages/fmt \
    --mount=type=bind,from=builder-jsoncpp,source=/,target=/tmp/stages/jsoncpp \
    --mount=type=bind,from=builder-libevent,source=/,target=/tmp/stages/libevent \
    --mount=type=bind,from=builder-libnuma,source=/,target=/tmp/stages/libnuma \
    --mount=type=bind,from=builder-plog,source=/,target=/tmp/stages/plog \
    --mount=type=bind,from=builder-tclap,source=/,target=/tmp/stages/tclap \
    --mount=type=bind,from=builder-yaml,source=/,target=/tmp/stages/yaml \
    --mount=type=bind,from=builder-zlib,source=/,target=/tmp/stages/zlib \
    set -eux; \
    for STAGE_ROOT in /tmp/stages/*; do \
        cp -a ${STAGE_ROOT}/tmp/$TARGET/usr/local/* "/opt/cross/$TARGET/sysroot/usr/local/"; \
    done

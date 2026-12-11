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
#include <BwCheckerMain.h>
#include <CudaOpsAnyRef.hpp>
#include <MockCudaOps.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <sstream>
#include <string>
#include <vector>

using namespace Catch::Matchers;

namespace
{
struct BwCheckerMainTestFixture : MockCudaOps
{
    std::vector<std::string> args { "BwChecker_12",    "--gpuIds", "4,7", "--pciBusIds", "0000:04:00.0,0000:07:00.0",
                                    "--ints-per-copy", "8" };
    std::ostringstream out, err;
    std::array<std::string, 2> selectedBusIds {};
    std::array<size_t, 2> allocationSizes {};
    unsigned int selections = 0, allocations = 0, pinnedAllocations = 0, freedDevices = 0, freedHosts = 0;
    unsigned int hostToDeviceCopies = 0, deviceToHostCopies = 0;
    unsigned int createdStreams = 0, destroyedStreams = 0, destroyedEvents = 0, streamedCopies = 0;
    size_t copiedBytes = 0;
    int currentDevice  = 0;
    std::array<int, 4> streamTokens {};
    std::array<int, 4> streamDevices {};
    std::array<std::array<cudaStream_t, 2>, 2> bidirectionalStreams {};
    cudaError_t synchronizeResult = cudaSuccess, freeResult = cudaSuccess;
    cudaError_t eventDestroyResult = cudaSuccess, streamDestroyResult = cudaSuccess;

    BwCheckerMainTestFixture()
    {
        cudaEventElapsedTimeValue = 1.0F;
    }

    // Supply the output and error text omitted by MockCudaOps, and record the selected devices.
    cudaError_t cudaDeviceGetByPCIBusId(int *device, char const *busId)
    {
        selectedBusIds.at(selections) = busId;
        *device                       = selections++;
        return cudaDeviceGetByPCIBusIdResult;
    }

    char const *cudaGetErrorString(cudaError_t)
    {
        return "mock CUDA error";
    }

    cudaError_t cudaMalloc(void **buffer, size_t size)
    {
        allocationSizes.at(allocations++) = size;
        return MockCudaOps::cudaMalloc(buffer, size);
    }

    cudaError_t cudaMallocHost(void **buffer, size_t size)
    {
        ++pinnedAllocations;
        return MockCudaOps::cudaMallocHost(buffer, size);
    }

    cudaError_t cudaFree(void *buffer)
    {
        ++freedDevices;
        return freeResult == cudaSuccess ? MockCudaOps::cudaFree(buffer) : freeResult;
    }

    cudaError_t cudaDeviceSynchronize()
    {
        return synchronizeResult;
    }

    cudaError_t cudaSetDevice(int device)
    {
        currentDevice = device;
        return MockCudaOps::cudaSetDevice(device);
    }

    cudaError_t cudaStreamCreate(cudaStream_t *stream)
    {
        streamDevices.at(createdStreams) = currentDevice;
        *stream                          = reinterpret_cast<cudaStream_t>(&streamTokens.at(createdStreams++));
        return cudaStreamCreateResult;
    }

    cudaError_t cudaStreamDestroy(cudaStream_t stream)
    {
        auto const token = std::ranges::find(
            streamTokens, stream, [](int &value) { return reinterpret_cast<cudaStream_t>(&value); });
        REQUIRE(token != streamTokens.end());
        CHECK(*token == 0);
        *token = 1;
        ++destroyedStreams;
        return streamDestroyResult;
    }

    cudaError_t cudaEventDestroy(cudaEvent_t)
    {
        ++destroyedEvents;
        return eventDestroyResult;
    }

    cudaError_t cudaFreeHost(void *buffer)
    {
        ++freedHosts;
        return MockCudaOps::cudaFreeHost(buffer);
    }

    cudaError_t cudaMemcpyAsync(void *dst, void const *src, size_t size, cudaMemcpyKind kind, cudaStream_t stream)
    {
        hostToDeviceCopies += kind == cudaMemcpyHostToDevice;
        deviceToHostCopies += kind == cudaMemcpyDeviceToHost;
        copiedBytes += size;
        if (stream != nullptr)
        {
            auto const token = std::ranges::find(
                streamTokens, stream, [](int &value) { return reinterpret_cast<cudaStream_t>(&value); });
            REQUIRE(token != streamTokens.end());
            CHECK(streamDevices.at(token - streamTokens.begin()) == currentDevice);
            bidirectionalStreams.at(currentDevice).at(kind == cudaMemcpyDeviceToHost ? 1 : 0) = stream;
            ++streamedCopies;
        }
        return MockCudaOps::cudaMemcpyAsync(dst, src, size, kind, stream);
    }

    int Run()
    {
        // Program name, five option/value pairs, and the null terminator.
        constexpr size_t TEST_ARGV_CAPACITY = 12;
        std::array<char *, TEST_ARGV_CAPACITY> argv {};
        REQUIRE(args.size() < argv.size());
        std::ranges::transform(args, argv.begin(), [](std::string &arg) { return arg.data(); });
        return BwCheckerMain(static_cast<int>(args.size()), argv.data(), out, err, *this);
    }

    Json::Value Output()
    {
        std::string const output = out.str();
        std::string const start  = std::string(BWC_JSON_OUTPUT_START) + "\n";
        std::string const end    = std::string(BWC_JSON_OUTPUT_END) + "\n";
        REQUIRE(output.starts_with(start));
        REQUIRE(output.ends_with(end));
        std::istringstream payload(output.substr(start.size(), output.size() - start.size() - end.size()));
        Json::CharReaderBuilder builder;
        Json::Value root;
        std::string errors;
        REQUIRE(Json::parseFromStream(builder, payload, &root, &errors));
        return root;
    }
};
} // namespace

TEST_CASE("BwChecker: AppendResultsToJson")
{
    std::string error1("Really bad error Scoob");
    std::string error2("Just kind of bad but still an error Scoob");

    const unsigned int TEST_GPU_COUNT = 4;

    double maxRxBw[TEST_GPU_COUNT];
    double maxTxBw[TEST_GPU_COUNT];
    double maxBidirBw[TEST_GPU_COUNT];
    std::vector<bwTestResult_t> results(TEST_GPU_COUNT);

    for (unsigned int gpuId = 0; gpuId < TEST_GPU_COUNT; gpuId++)
    {
        maxRxBw[gpuId]    = 400 + gpuId;
        maxTxBw[gpuId]    = 300 + gpuId;
        maxBidirBw[gpuId] = 150 + gpuId;

        results[gpuId].dcgmGpuId         = gpuId;
        results[gpuId].bandwidths[H2D]   = maxRxBw[gpuId];
        results[gpuId].bandwidths[D2H]   = maxTxBw[gpuId];
        results[gpuId].bandwidths[BIDIR] = maxBidirBw[gpuId];
    }

    Json::Value root0;
    AppendResultsToJson(results, root0);
    REQUIRE(root0[BWC_JSON_GPUS].isArray());
    for (unsigned int gpuId = 0; gpuId < TEST_GPU_COUNT; gpuId++)
    {
        CHECK(root0[BWC_JSON_GPUS][gpuId][BWC_JSON_GPU_ID].asUInt() == gpuId);
        CHECK(root0[BWC_JSON_GPUS][gpuId][BWC_JSON_MAX_RX_BW].asDouble() == maxRxBw[gpuId]);
        CHECK(root0[BWC_JSON_GPUS][gpuId][BWC_JSON_MAX_TX_BW].asDouble() == maxTxBw[gpuId]);
        CHECK(root0[BWC_JSON_GPUS][gpuId][BWC_JSON_MAX_BIDIR_BW].asDouble() == maxBidirBw[gpuId]);
        CHECK(root0[BWC_JSON_GPUS][gpuId][BWC_JSON_ERROR].asString() == "");
    }

    results[0].error = error1;
    results[3].error = error2;
    Json::Value root1;
    AppendResultsToJson(results, root1);
    REQUIRE(root1[BWC_JSON_GPUS].isArray());
    for (unsigned int gpuId = 0; gpuId < TEST_GPU_COUNT; gpuId++)
    {
        CHECK(root1[BWC_JSON_GPUS][gpuId][BWC_JSON_GPU_ID].asUInt() == gpuId);
        CHECK(root1[BWC_JSON_GPUS][gpuId][BWC_JSON_MAX_TX_BW].asDouble() == maxTxBw[gpuId]);
        CHECK(root1[BWC_JSON_GPUS][gpuId][BWC_JSON_MAX_RX_BW].asDouble() == maxRxBw[gpuId]);
        CHECK(root1[BWC_JSON_GPUS][gpuId][BWC_JSON_MAX_BIDIR_BW].asDouble() == maxBidirBw[gpuId]);
    }

    CHECK(root1[BWC_JSON_GPUS][0][BWC_JSON_ERROR].asString() == error1);
    CHECK(root1[BWC_JSON_GPUS][1][BWC_JSON_ERROR].asString().empty());
    CHECK(root1[BWC_JSON_GPUS][2][BWC_JSON_ERROR].asString().empty());
    CHECK(root1[BWC_JSON_GPUS][3][BWC_JSON_ERROR].asString() == error2);
}

SCENARIO("BwChecker: appending preserves existing errors for empty and singleton results")
{
    auto const count = GENERATE(0U, 1U);
    CAPTURE(count);
    Json::Value root;
    root[BWC_JSON_ERRORS][0] = "existing error";
    std::vector<bwTestResult_t> results(count);
    if (count == 1)
    {
        results[0] = { .dcgmGpuId = 17, .pciBusId = "", .bandwidths = { 12.5, 21.5, 33.0 }, .error = "GPU error" };
    }

    AppendResultsToJson(results, root);

    CHECK(root[BWC_JSON_ERRORS].size() == 1);
    CHECK(root[BWC_JSON_ERRORS][0].asString() == "existing error");
    CHECK(root.isMember(BWC_JSON_GPUS) == (count == 1));
    CHECK(root[BWC_JSON_GPUS].size() == count);
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: runs selected GPUs with default iteration and pinned options")
{
    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(selections == 2);
    CHECK(selectedBusIds == std::array<std::string, 2> { "0000:04:00.0", "0000:07:00.0" });
    CHECK(allocations == 2);
    CHECK(allocationSizes == std::array<size_t, 2> { 8 * sizeof(int), 8 * sizeof(int) });
    CHECK(pinnedAllocations == 0);
    CHECK(hostToDeviceCopies == 4);
    CHECK(deviceToHostCopies == 4);
    CHECK(freedDevices == 2);
    CHECK(freedHosts == 0);
    auto const root = Output();
    CHECK_FALSE(root.isMember(BWC_JSON_ERRORS));
    REQUIRE(root[BWC_JSON_GPUS].size() == 2);
    CHECK(root[BWC_JSON_GPUS][0][BWC_JSON_GPU_ID].asUInt() == 4);
    CHECK(root[BWC_JSON_GPUS][1][BWC_JSON_GPU_ID].asUInt() == 7);
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: uses the default copy size with mocked pinned memory")
{
    args.resize(5);
    args.insert(args.end(), { "-p", "1" });

    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(allocations == 2);
    CHECK(allocationSizes == std::array<size_t, 2> { 10000000 * sizeof(int), 10000000 * sizeof(int) });
    CHECK(pinnedAllocations == 1);
    CHECK(freedHosts == 1);
    CHECK(freedDevices == 2);
    auto const root = Output();
    CHECK_FALSE(root.isMember(BWC_JSON_ERRORS));
    REQUIRE(root[BWC_JSON_GPUS].size() == 2);
    CHECK_THAT(root[BWC_JSON_GPUS][0][BWC_JSON_MAX_RX_BW].asDouble(), WithinRel(40.0, 1e-12));
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: preserves GPU IDs within the existing parser domain")
{
    auto const gpuId = GENERATE(0, 1, 17, 2147483646, 2147483647);
    CAPTURE(gpuId);
    args[2] = std::to_string(gpuId);
    args[4] = "0000:04:00.0";

    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(selections == 1);
    CHECK(selectedBusIds[0] == args[4]);
    auto const root = Output();
    REQUIRE(root[BWC_JSON_GPUS].size() == 1);
    CHECK(root[BWC_JSON_GPUS][0][BWC_JSON_GPU_ID].asInt() == gpuId);
    CHECK_FALSE(root.isMember(BWC_JSON_ERRORS));
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: calculates bandwidth for small workloads and pinned aliases")
{
    auto const [copySize, count]
        = GENERATE(table<unsigned int, unsigned int>({ { 0, 1 }, { 1, 1 }, { 8, 0 }, { 8, 2 }, { 16, 3 } }));
    auto const [option, value] = GENERATE(
        table<std::string, std::string>({ { "-p", "0" }, { "-p", "1" }, { "--pinned", "0" }, { "--pinned", "1" } }));
    CAPTURE(copySize, count, option, value);
    args[6] = std::to_string(copySize);
    args.insert(args.end(), { "--iterations", std::to_string(count), option, value });

    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(allocationSizes == std::array<size_t, 2> { copySize * sizeof(int), copySize * sizeof(int) });
    CHECK(pinnedAllocations == (value == "1" ? 1 : 0));
    CHECK(freedHosts == pinnedAllocations);
    CHECK(freedDevices == 2);
    CHECK(hostToDeviceCopies == 4 * count);
    CHECK(deviceToHostCopies == 4 * count);
    CHECK(copiedBytes == 8 * count * copySize * sizeof(int));
    CHECK(streamedCopies == 4 * count);
    CHECK(createdStreams == 4);
    CHECK(destroyedStreams == 4);
    CHECK(destroyedEvents == 4);
    if (count > 0)
    {
        for (auto const &streams : bidirectionalStreams)
        {
            CHECK(streams[0] != nullptr);
            CHECK(streams[1] != nullptr);
            CHECK(streams[0] != streams[1]);
        }
    }
    auto const root = Output();
    CHECK_FALSE(root.isMember(BWC_JSON_ERRORS));
    REQUIRE(root[BWC_JSON_GPUS].size() == 2);
    double const expectedBandwidth = copySize * sizeof(int) * count / 1e6;
    for (auto const &gpu : root[BWC_JSON_GPUS])
    {
        CHECK_THAT(gpu[BWC_JSON_MAX_RX_BW].asDouble(), WithinRel(expectedBandwidth, 1e-12));
        CHECK_THAT(gpu[BWC_JSON_MAX_TX_BW].asDouble(), WithinRel(expectedBandwidth, 1e-12));
        CHECK_THAT(gpu[BWC_JSON_MAX_BIDIR_BW].asDouble(), WithinRel(2 * expectedBandwidth, 1e-12));
        CHECK_FALSE(gpu.isMember(BWC_JSON_ERROR));
    }
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: reports mismatched GPU and PCI lists without CUDA work")
{
    auto const [gpuIds, pciIds] = GENERATE(
        table<std::string, std::string>({ { "4,7", "0000:04:00.0" }, { "4", "0000:04:00.0,0000:07:00.0" } }));
    CAPTURE(gpuIds, pciIds);
    args[2] = gpuIds;
    args[4] = pciIds;

    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(selections == 0);
    CHECK(allocations == 0);
    CHECK(cudaSetDeviceCallCount == 0);
    auto const root = Output();
    REQUIRE(root[BWC_JSON_ERRORS].size() == 1);
    CHECK_THAT(root[BWC_JSON_ERRORS][0].asString(), ContainsSubstring("same number of GPU ids"));
    CHECK_FALSE(root.isMember(BWC_JSON_GPUS));
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: reports synchronization and cleanup failures")
{
    auto const [failure, message, hasResults]
        = GENERATE(table<cudaError_t BwCheckerMainTestFixture::*, std::string, bool>({
            { &BwCheckerMainTestFixture::synchronizeResult, "cudaDeviceSynchronize", false },
            { &BwCheckerMainTestFixture::freeResult, "cudaFree", true },
            { &BwCheckerMainTestFixture::eventDestroyResult, "cudaEventDestroy", true },
            { &BwCheckerMainTestFixture::streamDestroyResult, "cudaStreamDestroy", true },
        }));
    CAPTURE(message);
    this->*failure = cudaErrorInvalidValue;
    args.insert(args.end(), { "-p", "1" });

    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(freedHosts == 1);
    if (!hasResults)
    {
        CHECK(freedDevices == 2);
        CHECK(destroyedEvents == 4);
        CHECK(destroyedStreams == 4);
    }
    CHECK(hostToDeviceCopies == (hasResults ? 4 : 0));
    CHECK(deviceToHostCopies == (hasResults ? 4 : 0));
    auto const root = Output();
    REQUIRE(root[BWC_JSON_ERRORS].size() == 1);
    CHECK_THAT(root[BWC_JSON_ERRORS][0].asString(), ContainsSubstring(message + " for GPU "));
    CHECK_THAT(root[BWC_JSON_ERRORS][0].asString(), ContainsSubstring("mock CUDA error"));
    CHECK(root.isMember(BWC_JSON_GPUS) == hasResults);
}

SCENARIO_METHOD(BwCheckerMainTestFixture, "BwCheckerMain: reports CUDA setup errors in JSON")
{
    auto const [failure, message] = GENERATE(table<cudaError_t MockCudaOps::*, std::string>({
        { &MockCudaOps::cudaDeviceGetByPCIBusIdResult, "PCI bus id 0000:04:00.0 for GPU 4" },
        { &MockCudaOps::cudaMallocResult, "cudaMalloc for GPU 4" },
        { &MockCudaOps::cudaEventCreateResult, "cudaEventCreate for GPU 4" },
        { &MockCudaOps::cudaStreamCreateResult, "cudaStreamCreate for GPU 4" },
        { &MockCudaOps::cudaHostAllocResult, "cudaMallocHost failed" },
    }));
    CAPTURE(message);
    this->*failure = cudaErrorInvalidValue;
    args.insert(args.end(), { "-p", "1" });

    CHECK(Run() == 0);

    CHECK(err.str().empty());
    CHECK(hostToDeviceCopies == 0);
    CHECK(deviceToHostCopies == 0);
    auto const root = Output();
    REQUIRE(root[BWC_JSON_ERRORS].size() == 1);
    CHECK_THAT(root[BWC_JSON_ERRORS][0].asString(), ContainsSubstring(message));
    CHECK_THAT(root[BWC_JSON_ERRORS][0].asString(), ContainsSubstring("mock CUDA error"));
    CHECK_FALSE(root.isMember(BWC_JSON_GPUS));
}

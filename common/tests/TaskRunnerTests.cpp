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
#include <catch2/catch_all.hpp>

#include <Task.hpp>
#include <TaskRunner.hpp>
#include <ThreadPool.hpp>

#include <ScopedEnvVars.hpp>

#include <array>
#include <unordered_set>


using namespace DcgmNs;

class TestTaskRunner : public TaskRunner
{
public:
    TestTaskRunner()
        : TaskRunner()
    {
        SetRunInterval(std::chrono::milliseconds(10));
    }
};

TEST_CASE("ThreadPool names its worker before executing tasks")
{
    ThreadPool pool(1);
    auto const future = pool.Enqueue([] {
        std::array<char, 16> name {};
        auto const status = pthread_getname_np(pthread_self(), name.data(), name.size());
        return std::pair { status, std::string(name.data()) };
    });

    REQUIRE(future.has_value());
    REQUIRE(future->wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    auto const &[status, name] = future->get();
    CHECK(status == 0);
    CHECK(name == "dcgm-tp-0");
}

TEST_CASE("TaskRunner: Single Thread")
{
    TestTaskRunner tr;

    auto fut    = tr.Enqueue(make_task([] { return 10; }));
    auto result = tr.Run();
    REQUIRE(result == TaskRunner::RunResult::Ok);
    REQUIRE(fut.has_value());
    REQUIRE((*fut).get() == 10);
}

TEST_CASE("TaskRunner: Deferred")
{
    TestTaskRunner tr;
    bool firstRun = true;
    bool deferred = false;

    auto fut = tr.Enqueue(make_task([&firstRun, &deferred]() mutable -> std::optional<int> {
        if (firstRun)
        {
            firstRun = false;
            deferred = true;
            return std::nullopt;
        }

        return 10;
    }));

    auto result = tr.Run();
    REQUIRE(result == TaskRunner::RunResult::Ok);
    REQUIRE(deferred);

    result = tr.Run();
    REQUIRE(result == TaskRunner::RunResult::Ok);
    REQUIRE(fut.has_value());
    REQUIRE((*fut).get() == 10);
}

TEST_CASE("TaskRunner: Simple")
{
    TaskRunner tr;
    std::atomic_bool stop { false };
    std::thread runner([&tr, &stop] {
        while (!stop.load(std::memory_order_relaxed))
        {
            if (tr.Run() != TaskRunner::RunResult::Ok)
            {
                break;
            }
        }
    });
    auto fut = tr.Enqueue(make_task([] { return 10; }));

    REQUIRE(fut.has_value());
    REQUIRE((*fut).get() == 10);
    tr.Stop();
    stop.store(true, std::memory_order_relaxed);
    runner.join();
}

auto HelperTestFunction(TaskRunner &tr)
{
    using namespace std::literals::chrono_literals;
    return tr.Enqueue(make_task([] {
        std::this_thread::sleep_for(100ms);
        return 10;
    }));
}

TEST_CASE("TaskRunner: Complex")
{
    TaskRunner tr;
    std::atomic_bool stop { false };
    std::thread runner([&tr, &stop] {
        while (!stop.load(std::memory_order_relaxed))
        {
            if (tr.Run() != TaskRunner::RunResult::Ok)
            {
                break;
            }
        }
    });
    auto fut = tr.Enqueue(make_task([&tr]() mutable {
        auto intFut1     = HelperTestFunction(tr);
        auto intFut2     = HelperTestFunction(tr);
        auto complexFunc = [f1 = std::move(intFut1), f2 = std::move(intFut2)] {
            if (!f1.has_value())
            {
                return -1;
            }
            if (!f2.has_value())
            {
                return -2;
            }
            return (*f1).get() + (*f2).get();
        };
        return tr.Enqueue(make_task(std::move(complexFunc)));
    }));
    REQUIRE(fut.has_value());
    REQUIRE((*fut).get() == 20);
    tr.Stop();
    stop.store(true, std::memory_order_relaxed);
    runner.join();
}

TEST_CASE("TaskRunner: Complex with multiple runners")
{
    TaskRunner tr;
    std::atomic_bool stop { false };
    std::thread runner1([&tr, &stop] {
        while (!stop.load(std::memory_order_relaxed))
        {
            if (tr.Run() != TaskRunner::RunResult::Ok)
            {
                break;
            }
        }
    });
    std::thread runner2([&tr, &stop] {
        while (!stop.load(std::memory_order_relaxed))
        {
            if (tr.Run() != TaskRunner::RunResult::Ok)
            {
                break;
            }
        }
    });
    auto fut = tr.Enqueue(make_task([&tr]() mutable {
        auto intFut1 = HelperTestFunction(tr);
        if (!intFut1.has_value())
        {
            return -1;
        }
        auto intFut2 = HelperTestFunction(tr);
        if (!intFut2.has_value())
        {
            return -2;
        }

        // This code would deadlock if there is only one runner thread as future.get() would block the only
        // thread that executes the tasks. See "TaskRunner: Complex" test for an example how this can be solved if there
        // is only one runner thread.
        return (*intFut1).get() + (*intFut2).get();
    }));
    REQUIRE(fut.has_value());
    REQUIRE((*fut).get() == 20);
    tr.Stop();
    stop.store(true, std::memory_order_relaxed);
    runner1.join();
    runner2.join();
}

TEST_CASE("TaskRunner: Multiple runners", "[!mayfail]")
{
    /**
     * This test runs multiple threads is parallel, so the result may be unstable.
     * This test may fail CHECK(seenIds.size() == 10) assertion
     */
    TaskRunner tr;
    tr.SetQueueCapacity(10000);
    std::vector<std::thread> runners;
    std::atomic_bool stop { false };
    runners.reserve(10);
    for (int i = 0; i < 10; ++i)
    {
        runners.emplace_back([&tr, &stop] {
            while (!stop.load(std::memory_order_acquire))
            {
                if (tr.Run() != TaskRunner::RunResult::Ok)
                {
                    break;
                }
            }
        });
    }
    std::atomic_int testedValue { 0 };
    std::unordered_set<std::thread::id> seenIds;
    seenIds.reserve(10000);
    std::mutex seenIdsGuard;
    const int expectedNum = 10000;
    for (int i = 0; i < expectedNum; ++i)
    {
        [[maybe_unused]] auto discard = tr.Enqueue(make_task([&testedValue, &seenIdsGuard, &seenIds] {
            {
                std::lock_guard<std::mutex> lck(seenIdsGuard);
                seenIds.insert(std::this_thread::get_id());
            }
            testedValue.fetch_add(1, std::memory_order_relaxed);
        }));
    }
    using namespace std::literals::chrono_literals;
    for (unsigned int i = 0; i < 20; ++i)
    {
        std::this_thread::sleep_for(100ms);
        if (testedValue.load(std::memory_order_seq_cst) == expectedNum)
        {
            break;
        }
    }
    REQUIRE(testedValue.load(std::memory_order_seq_cst) == expectedNum);
    tr.Stop();
    stop.store(true, std::memory_order_relaxed);
    for (auto &&t : runners)
    {
        t.join();
    }
    REQUIRE(seenIds.size() > 1);
    CHECK(seenIds.size() == 10);
}

TEST_CASE("TaskRunner: Queue capacity rejects tasks at the configured limit")
{
    TestTaskRunner tr;

    SECTION("Zero capacity rejects simple tasks")
    {
        tr.SetQueueCapacity(0);

        auto fut = tr.Enqueue(make_task([] { return 10; }));

        CHECK_FALSE(fut.has_value());
    }

    SECTION("Simple tasks reject when the queue size equals capacity")
    {
        tr.SetQueueCapacity(1);

        auto first = tr.Enqueue(make_task([] { return 10; }));
        REQUIRE(first.has_value());

        auto second = tr.Enqueue(make_task([] { return 20; }));

        CHECK_FALSE(second.has_value());
    }

    SECTION("Deferred tasks reject when the queue size equals capacity")
    {
        tr.SetQueueCapacity(1);

        auto makeDeferredTask = [](int value) {
            return make_task([value] {
                std::promise<int> promise;
                promise.set_value(value);
                return promise.get_future().share();
            });
        };

        auto first = tr.Enqueue(makeDeferredTask(10));
        REQUIRE(first.has_value());

        auto second = tr.Enqueue(makeDeferredTask(20));

        CHECK_FALSE(second.has_value());
    }
}

TEST_CASE("TaskRunner: Limited Queue")
{
    const size_t cTaskRunnerCapacity = 10;
    TaskRunner tr;
    tr.SetQueueCapacity(cTaskRunnerCapacity);

    std::jthread runner([&tr](std::stop_token const &stop_token) {
        while (!stop_token.stop_requested())
        {
            if (tr.Run() != TaskRunner::RunResult::Ok)
            {
                break;
            }
        }
    });

    const size_t cNumOffenders      = 50;
    const size_t cEventsPerOffender = 1000;
    std::atomic_size_t executed     = 0;
    std::vector<std::jthread> offenders {};
    std::atomic_size_t iterations  = 0;
    std::atomic_size_t failedToAdd = 0;
    offenders.reserve(cNumOffenders);
    for (size_t i = 0; i < cNumOffenders; ++i)
    {
        offenders.emplace_back([&tr, &executed, &iterations, &failedToAdd]() {
            for (size_t j = 0; j < cEventsPerOffender; ++j)
            {
                iterations.fetch_add(1, std::memory_order_relaxed);
                auto fut = tr.Enqueue(make_task([&executed]() { executed.fetch_add(1, std::memory_order_relaxed); }));
                if (!fut.has_value())
                {
                    failedToAdd.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto &o : offenders)
    {
        o.join();
    }
    int cWaitIterations = 5;
    int waitIterations  = cWaitIterations;
    while (waitIterations > 0 && (failedToAdd + executed) < iterations)
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        --waitIterations;
    }

    tr.Stop();
    fmt::print("Wait iterations elapsed: {}\n", cWaitIterations - waitIterations);
    fmt::print(
        "Iterations: {}\nExecutions: {}\nFailed to add: {}\n", iterations.load(), executed.load(), failedToAdd.load());
    REQUIRE(executed >= cTaskRunnerCapacity);
    REQUIRE((failedToAdd + executed) == iterations);
}

TEST_CASE("TaskRunner: Task with attempts")
{
    TaskRunner tr {};
    std::jthread runner([&tr](std::stop_token const &token) {
        while (!token.stop_requested())
        {
            if (tr.Run() == TaskRunner::RunResult::Ok)
            {
                break;
            }
        }
    });
    auto fut = tr.Enqueue(make_task_with_attempts(1, []() -> std::optional<int> { return std::nullopt; }));

    REQUIRE(fut.has_value());
    REQUIRE_THROWS_AS((*fut).get(), std::future_error);
    tr.Stop();
}

TEST_CASE("TaskRunner Periodic Tasks")
{
    TestTaskRunner runner;
    std::atomic<int> counter = 0;

    // Create and enqueue a task that increments the counter
    auto fut = runner.Enqueue(make_task([&counter]() { counter++; }));
    REQUIRE(fut.has_value());

    // Run for a short period
    for (int i = 0; i < 5; i++)
    {
        REQUIRE(runner.Run() == TaskRunner::RunResult::Ok);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Counter should have increased
    REQUIRE(counter > 0);
}


SCENARIO("TaskRunner constructor honors environment configuration")
{
    GIVEN("a configured queue capacity")
    {
        ScopedEnvVars envVars(
            { { "__DCGM_TASK_RUNNER_QUEUE_SIZE", "1" }, { "__DCGM_TASK_RUNNER_DEBUG", std::nullopt } });

        WHEN("tasks are enqueued without running the queue")
        {
            TaskRunner runner;
            auto first  = runner.Enqueue(make_task([] { return 1; }));
            auto second = runner.Enqueue(make_task([] { return 2; }));

            THEN("the queue capacity from the environment is enforced")
            {
                REQUIRE(first.has_value());
                CHECK_FALSE(second.has_value());
            }
        }
    }

    GIVEN("invalid environment values")
    {
        ScopedEnvVars envVars({ { "__DCGM_TASK_RUNNER_QUEUE_SIZE", "not-a-number" },
                                { "__DCGM_TASK_RUNNER_DEBUG", "also-not-a-number" } });

        WHEN("the runner is constructed and executes a task")
        {
            TestTaskRunner runner;
            auto future = runner.Enqueue(make_task([] { return 42; }));
            auto result = runner.Run(true);

            THEN("the invalid environment values are ignored")
            {
                REQUIRE(future.has_value());
                CHECK(result == TaskRunner::RunResult::Ok);
                CHECK(future->get() == 42);
            }
        }
    }
}

SCENARIO("TaskRunner stop and one-iteration behavior is observable")
{
    GIVEN("a stopped runner")
    {
        TaskRunner runner;
        runner.Stop();

        WHEN("Run is called after Stop")
        {
            auto result = runner.Run(true);

            THEN("the runner reports that it can no longer run")
            {
                CHECK(result == TaskRunner::RunResult::NoLongerValid);
            }
        }
    }

    GIVEN("a runner with no queued work")
    {
        TestTaskRunner runner;

        WHEN("one iteration is requested")
        {
            auto result = runner.Run(true);

            THEN("the empty iteration succeeds without changing validity")
            {
                CHECK(result == TaskRunner::RunResult::Ok);
            }
        }
    }

    GIVEN("a deferred task that is not ready")
    {
        TestTaskRunner runner;
        bool firstRun = true;
        auto future   = runner.Enqueue(make_task([&firstRun]() mutable -> std::optional<int> {
            if (firstRun)
            {
                firstRun = false;
                return std::nullopt;
            }

            return 7;
        }));

        WHEN("only one iteration is run")
        {
            auto firstResult = runner.Run(true);

            THEN("the task remains pending and is re-queued")
            {
                REQUIRE(future.has_value());
                CHECK(firstResult == TaskRunner::RunResult::Ok);
                CHECK(future->wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout);
            }
        }

        WHEN("a second iteration is run")
        {
            REQUIRE(runner.Run(true) == TaskRunner::RunResult::Ok);
            auto secondResult = runner.Run(true);

            THEN("the deferred task eventually completes")
            {
                REQUIRE(future.has_value());
                CHECK(secondResult == TaskRunner::RunResult::Ok);
                CHECK(future->get() == 7);
            }
        }
    }
}

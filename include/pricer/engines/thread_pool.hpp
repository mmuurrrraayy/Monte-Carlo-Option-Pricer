#ifndef PRICER_ENGINES_THREAD_POOL_HPP
#define PRICER_ENGINES_THREAD_POOL_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace pricer {

[[nodiscard]] std::size_t physical_core_count();

// Persistent pool owning (pool_size - 1) workers; the caller runs as worker 0
// with its original CPU affinity restored via RAII on return.
// Not thread-safe or reentrant: at most one parallel_for call may be active at a time.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads = physical_core_count(),
                        bool pin_to_physical_cores = true);

    ~ThreadPool() noexcept;

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return pool_size_; }
    [[nodiscard]] bool pin_to_physical_cores() const noexcept { return pin_to_physical_cores_; }

    // active_threads == 0 uses pool_size_. Single caller only; fn must not re-enter.
    template <typename Fn>
    void parallel_for(std::size_t num_chunks, std::size_t active_threads, Fn&& fn) noexcept {
        using FnType = std::remove_reference_t<Fn>;
        auto thunk = +[](void* ctx, std::size_t c) noexcept {
            (*static_cast<FnType*>(ctx))(c);
        };
        parallel_for_thunk(num_chunks, active_threads, thunk, static_cast<void*>(&fn));
    }

    void parallel_for_thunk(std::size_t num_chunks,
                            std::size_t active_threads,
                            void (*thunk)(void*, std::size_t) noexcept,
                            void* ctx) noexcept;

private:
    static constexpr int kSpinIters = 1000;

    using ThunkFn = void (*)(void*, std::size_t) noexcept;

    struct alignas(64) DispatchState {
        ThunkFn thunk = nullptr;
        void* ctx = nullptr;
        std::size_t num_chunks = 0;
        bool stop = false;
    };

    struct alignas(64) WorkCounter {
        std::atomic<std::size_t> next_chunk{0};
    };

    struct alignas(64) DoneCounter {
        std::atomic<std::uint32_t> remaining{0};
    };

    struct alignas(64) WorkerSlot {
        std::atomic<std::uint64_t> epoch{0};
    };

    void shutdown_workers() noexcept;
    void worker_loop(std::size_t slot_idx) noexcept;

    std::size_t pool_size_ = 1;
    bool pin_to_physical_cores_ = true;
    std::vector<std::uint64_t> core_ids_;

    DispatchState dispatch_{};
    WorkCounter work_{};
    DoneCounter done_{};
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::jthread> workers_; // declared last so workers join before teardown
};

} // namespace pricer

#endif // PRICER_ENGINES_THREAD_POOL_HPP

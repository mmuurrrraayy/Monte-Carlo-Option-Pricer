#include "pricer/engines/thread_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#endif

namespace pricer {

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// One pinning target per physical core (lowest logical CPU in each core/sibling group).
[[nodiscard]] std::vector<std::uint64_t> discover_physical_cores() {
    std::vector<std::uint64_t> cores;
#if defined(_WIN32)
    DWORD len = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        return cores;
    }
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()),
            &len)) {
        return cores;
    }
    DWORD off = 0;
    while (off < len) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buf.data() + off);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
            const DWORD_PTR mask = info->Processor.GroupMask[0].Mask;
            if (mask != 0) {
                // Lowest set bit without unsigned unary minus (MSVC C4146).
                const DWORD_PTR lowest_bit = mask & (~mask + DWORD_PTR{1});
                cores.push_back(static_cast<std::uint64_t>(lowest_bit));
            }
        }
        if (info->Size == 0) {
            break;
        }
        off += info->Size;
    }
#elif defined(__linux__)
    DIR* dir = ::opendir("/sys/devices/system/cpu");
    if (dir == nullptr) {
        return cores;
    }
    while (const struct dirent* ent = ::readdir(dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "cpu", 3) != 0 || name[3] == '\0') {
            continue;
        }
        bool digits_only = true;
        for (const char* p = name + 3; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                digits_only = false;
                break;
            }
        }
        if (!digits_only) {
            continue;
        }

        char path[256];
        const int written = std::snprintf(
            path, sizeof(path),
            "/sys/devices/system/cpu/%s/topology/thread_siblings_list", name);
        if (written <= 0 || static_cast<std::size_t>(written) >= sizeof(path)) {
            continue;
        }

        std::FILE* fp = std::fopen(path, "r");
        if (fp == nullptr) {
            continue;
        }
        char line[256];
        const bool ok = (std::fgets(line, sizeof(line), fp) != nullptr);
        std::fclose(fp);
        if (!ok) {
            continue;
        }

        bool found_any = false;
        std::uint64_t min_cpu = 0;
        const char* cur = line;
        while (*cur != '\0') {
            while (*cur != '\0' && (*cur < '0' || *cur > '9')) {
                ++cur;
            }
            if (*cur == '\0') {
                break;
            }
            char* end = nullptr;
            const unsigned long val = std::strtoul(cur, &end, 10);
            if (end == cur) {
                break;
            }
            const auto cpu_id = static_cast<std::uint64_t>(val);
            if (!found_any || cpu_id < min_cpu) {
                min_cpu = cpu_id;
                found_any = true;
            }
            cur = end;
        }
        if (found_any) {
            cores.push_back(min_cpu);
        }
    }
    ::closedir(dir);

    std::sort(cores.begin(), cores.end());
    cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
#endif
    return cores;
}

void pin_thread_to_target(std::uint64_t target) noexcept {
#if defined(_WIN32)
    if (target != 0) {
        (void)SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(target));
    }
#elif defined(__linux__)
    if (target < static_cast<std::uint64_t>(CPU_SETSIZE)) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(static_cast<int>(target), &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
    }
#else
    (void)target;
#endif
}

class CallerAffinityGuard {
public:
    CallerAffinityGuard(bool enabled, const std::vector<std::uint64_t>& core_ids) noexcept {
        if (!enabled || core_ids.empty()) {
            return;
        }
#if defined(_WIN32)
        const auto target = static_cast<DWORD_PTR>(core_ids[0]);
        if (target != 0) {
            prev_mask_ = SetThreadAffinityMask(GetCurrentThread(), target);
        }
#elif defined(__linux__)
        const std::uint64_t target_cpu = core_ids[0];
        if (target_cpu < static_cast<std::uint64_t>(CPU_SETSIZE) &&
            pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &prev_set_) == 0) {
            cpu_set_t target;
            CPU_ZERO(&target);
            CPU_SET(static_cast<int>(target_cpu), &target);
            if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &target) == 0) {
                has_prev_ = true;
            }
        }
#else
        (void)core_ids;
#endif
    }

    ~CallerAffinityGuard() noexcept {
#if defined(_WIN32)
        if (prev_mask_ != 0) {
            (void)SetThreadAffinityMask(GetCurrentThread(), prev_mask_);
        }
#elif defined(__linux__)
        if (has_prev_) {
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &prev_set_);
        }
#endif
    }

    CallerAffinityGuard(const CallerAffinityGuard&) = delete;
    CallerAffinityGuard& operator=(const CallerAffinityGuard&) = delete;

private:
#if defined(_WIN32)
    DWORD_PTR prev_mask_ = 0;
#elif defined(__linux__)
    cpu_set_t prev_set_{};
    bool has_prev_ = false;
#endif
};

} // namespace

std::size_t physical_core_count() {
    const std::size_t phys = discover_physical_cores().size();
    if (phys > 0) {
        return phys;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<std::size_t>(hw) : std::size_t{1};
}

ThreadPool::ThreadPool(std::size_t num_threads, bool pin_to_physical_cores)
    : pool_size_(num_threads > 0 ? num_threads : std::size_t{1}),
      pin_to_physical_cores_(pin_to_physical_cores),
      core_ids_(pin_to_physical_cores ? discover_physical_cores()
                                      : std::vector<std::uint64_t>{}) {
    const std::size_t num_workers = pool_size_ - 1;
    if (num_workers > 0) {
        slots_ = std::make_unique<WorkerSlot[]>(num_workers);
        workers_.reserve(num_workers);

        struct SpawnRollbackGuard {
            ThreadPool* self;
            ~SpawnRollbackGuard() noexcept {
                if (self != nullptr) {
                    self->shutdown_workers();
                }
            }
        } rollback{this};

        for (std::size_t i = 0; i < num_workers; ++i) {
            workers_.emplace_back([this, i]() noexcept { worker_loop(i); });
        }
        rollback.self = nullptr;
    }
}

ThreadPool::~ThreadPool() noexcept {
    shutdown_workers();
}

void ThreadPool::parallel_for_thunk(std::size_t num_chunks,
                                    std::size_t active_threads,
                                    ThunkFn thunk,
                                    void* ctx) noexcept {
    if (num_chunks == 0) {
        return;
    }
    const std::size_t requested = (active_threads == 0) ? pool_size_ : active_threads;
    const std::size_t active = (std::min)({requested, pool_size_, num_chunks});

    if (active <= 1) {
        for (std::size_t c = 0; c < num_chunks; ++c) {
            thunk(ctx, c);
        }
        return;
    }

    const CallerAffinityGuard affinity_guard(pin_to_physical_cores_, core_ids_);

    dispatch_.thunk = thunk;
    dispatch_.ctx = ctx;
    dispatch_.num_chunks = num_chunks;

    const std::size_t wake_count = active - 1;
    work_.next_chunk.store(0, std::memory_order_relaxed);
    done_.remaining.store(static_cast<std::uint32_t>(wake_count), std::memory_order_relaxed);

    for (std::size_t i = 0; i < wake_count; ++i) {
        slots_[i].epoch.fetch_add(1, std::memory_order_release);
        slots_[i].epoch.notify_one();
    }

    for (;;) {
        const std::size_t c = work_.next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (c >= num_chunks) {
            break;
        }
        thunk(ctx, c);
    }

    int spins = 0;
    for (;;) {
        const std::uint32_t rem = done_.remaining.load(std::memory_order_acquire);
        if (rem == 0) {
            break;
        }
        if (spins < kSpinIters) {
            cpu_relax();
            ++spins;
        } else {
            done_.remaining.wait(rem, std::memory_order_acquire);
        }
    }
}

void ThreadPool::shutdown_workers() noexcept {
    const std::size_t num_workers = workers_.size();
    if (num_workers > 0) {
        dispatch_.stop = true;
        for (std::size_t i = 0; i < num_workers; ++i) {
            slots_[i].epoch.fetch_add(1, std::memory_order_release);
            slots_[i].epoch.notify_one();
        }
        workers_.clear();
    }
}

void ThreadPool::worker_loop(std::size_t slot_idx) noexcept {
    if (pin_to_physical_cores_ && !core_ids_.empty()) {
        const std::uint64_t target = core_ids_[(slot_idx + 1) % core_ids_.size()];
        pin_thread_to_target(target);
    }

    std::uint64_t seen_epoch = 0;
    for (;;) {
        std::uint64_t cur = slots_[slot_idx].epoch.load(std::memory_order_acquire);
        if (cur == seen_epoch) {
            for (int spin = 0; spin < kSpinIters; ++spin) {
                cpu_relax();
                cur = slots_[slot_idx].epoch.load(std::memory_order_acquire);
                if (cur != seen_epoch) {
                    break;
                }
            }
            while (cur == seen_epoch) {
                slots_[slot_idx].epoch.wait(seen_epoch, std::memory_order_acquire);
                cur = slots_[slot_idx].epoch.load(std::memory_order_acquire);
            }
        }
        seen_epoch = cur;

        if (dispatch_.stop) {
            return;
        }

        const ThunkFn thunk = dispatch_.thunk;
        void* const ctx = dispatch_.ctx;
        const std::size_t n = dispatch_.num_chunks;

        for (;;) {
            const std::size_t c = work_.next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= n) {
                break;
            }
            thunk(ctx, c);
        }

        if (done_.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            done_.remaining.notify_one();
        }
    }
}

} // namespace pricer

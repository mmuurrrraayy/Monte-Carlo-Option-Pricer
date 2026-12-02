#ifndef PRICER_CORE_STATS_HPP
#define PRICER_CORE_STATS_HPP

#include "pricer/core/types.hpp"

#include <cstddef>
#include <span>

namespace pricer {

// m2 = sum_i (x_i - mean)^2; n counts paths (standard) or pairs (antithetic).
struct WorkerAccum {
    std::size_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;
};

// Shifts samples by a pilot mean to prevent cancellation in sum_d2 - sum_d^2 / n
// when mean^2 >> var. Uses 8 independent accumulation lanes so inner loops
// auto-vectorize cleanly without -ffast-math while preserving fixed 0..7 reduction.
class alignas(64) ChunkAccum {
public:
    static constexpr std::size_t kAccumLanes = 8;

    ChunkAccum() noexcept = default;

    void add_full_strip(const double* PRICER_RESTRICT x) noexcept;
    void add_partial(const double* PRICER_RESTRICT x, std::size_t count) noexcept;
    void add_scalar(double x) noexcept;

    [[nodiscard]] WorkerAccum finalize() const noexcept;

private:
    alignas(64) double sum_d_[kAccumLanes]{};
    alignas(64) double sum_d2_[kAccumLanes]{};
    double shift_ = 0.0;
    double tail_sum_d_ = 0.0;
    double tail_sum_d2_ = 0.0;
    std::size_t n_ = 0;
    bool has_shift_ = false;
};

// Chan (1979) parallel variance merge.
[[nodiscard]] WorkerAccum merge_chan(const WorkerAccum& a,
                                     const WorkerAccum& b) noexcept;

[[nodiscard]] WorkerAccum reduce_accum(std::span<const WorkerAccum> chunks) noexcept;

// reported_paths lets antithetic runs report 2 * pairs while SE uses n = pairs.
[[nodiscard]] PricingResult to_pricing_result(const WorkerAccum& acc,
                                              std::size_t reported_paths = 0) noexcept;

[[nodiscard]] PricingResult reduce_chunks(std::span<const WorkerAccum> chunks,
                                          std::size_t reported_paths = 0) noexcept;

[[nodiscard]] GreekEstimate to_greek_estimate(const WorkerAccum& acc) noexcept;

[[nodiscard]] GreekEstimate reduce_greek(std::span<const WorkerAccum> chunks) noexcept;

} // namespace pricer

#endif // PRICER_CORE_STATS_HPP

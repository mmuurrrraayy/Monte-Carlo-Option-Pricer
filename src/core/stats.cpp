#include "pricer/core/stats.hpp"

#include <cmath>
#include <cstddef>

namespace pricer {

void ChunkAccum::add_full_strip(const double* PRICER_RESTRICT x) noexcept {
    if (!has_shift_) [[unlikely]] {
        double s = 0.0;
        for (std::size_t k = 0; k < kAccumLanes; ++k) {
            s += x[k];
        }
        shift_ = s * (1.0 / static_cast<double>(kAccumLanes));
        has_shift_ = true;
    }

    const double shift = shift_;
    for (std::size_t blk = 0; blk < kStrip; blk += kAccumLanes) {
        for (std::size_t k = 0; k < kAccumLanes; ++k) {
            const double d = x[blk + k] - shift;
            sum_d_[k] += d;
            sum_d2_[k] = std::fma(d, d, sum_d2_[k]);
        }
    }
    n_ += kStrip;
}

void ChunkAccum::add_partial(const double* PRICER_RESTRICT x, std::size_t count) noexcept {
    if (count == 0) {
        return;
    }
    if (!has_shift_) {
        const std::size_t init_n = (count < kAccumLanes) ? count : kAccumLanes;
        double s = 0.0;
        for (std::size_t k = 0; k < init_n; ++k) {
            s += x[k];
        }
        shift_ = s / static_cast<double>(init_n);
        has_shift_ = true;
    }

    const double shift = shift_;
    std::size_t i = 0;
    for (; i + kAccumLanes <= count; i += kAccumLanes) {
        for (std::size_t k = 0; k < kAccumLanes; ++k) {
            const double d = x[i + k] - shift;
            sum_d_[k] += d;
            sum_d2_[k] = std::fma(d, d, sum_d2_[k]);
        }
    }
    for (; i < count; ++i) {
        const double d = x[i] - shift;
        tail_sum_d_ += d;
        tail_sum_d2_ = std::fma(d, d, tail_sum_d2_);
    }
    n_ += count;
}

void ChunkAccum::add_scalar(double x) noexcept {
    if (!has_shift_) {
        shift_ = x;
        has_shift_ = true;
    }
    const double d = x - shift_;
    tail_sum_d_ += d;
    tail_sum_d2_ = std::fma(d, d, tail_sum_d2_);
    ++n_;
}

WorkerAccum ChunkAccum::finalize() const noexcept {
    if (n_ == 0) {
        return WorkerAccum{};
    }
    double sd = 0.0;
    double sd2 = 0.0;
    for (std::size_t k = 0; k < kAccumLanes; ++k) {
        sd += sum_d_[k];
        sd2 += sum_d2_[k];
    }
    sd += tail_sum_d_;
    sd2 += tail_sum_d2_;

    const double dn = static_cast<double>(n_);
    const double mean = shift_ + sd / dn;
    const double raw_m2 = sd2 - (sd * sd) / dn;
    const double m2 = (raw_m2 < 0.0) ? 0.0 : raw_m2;
    return WorkerAccum{
        .n = n_,
        .mean = mean,
        .m2 = m2,
    };
}

WorkerAccum merge_chan(const WorkerAccum& a, const WorkerAccum& b) noexcept {
    if (a.n == 0) return b;
    if (b.n == 0) return a;
    const std::size_t n = a.n + b.n;
    const double delta = b.mean - a.mean;
    const double na = static_cast<double>(a.n);
    const double nb = static_cast<double>(b.n);
    const double dn = static_cast<double>(n);
    return WorkerAccum{
        .n = n,
        .mean = a.mean + delta * (nb / dn),
        .m2 = a.m2 + b.m2 + delta * delta * (na * nb / dn),
    };
}

WorkerAccum reduce_accum(std::span<const WorkerAccum> chunks) noexcept {
    WorkerAccum total{};
    for (const WorkerAccum& c : chunks) {
        total = merge_chan(total, c);
    }
    return total;
}

PricingResult to_pricing_result(const WorkerAccum& acc, std::size_t reported_paths) noexcept {
    constexpr double kZ95 = 1.959963984540054;
    const std::size_t paths = (reported_paths != 0) ? reported_paths : acc.n;
    if (acc.n == 0) {
        return PricingResult{};
    }
    const double var = (acc.n > 1)
        ? (acc.m2 / static_cast<double>(acc.n - 1))
        : 0.0;
    const double se = (acc.n > 1)
        ? std::sqrt(var / static_cast<double>(acc.n))
        : 0.0;
    return PricingResult{
        .price = acc.mean,
        .std_error = se,
        .ci_low = acc.mean - kZ95 * se,
        .ci_high = acc.mean + kZ95 * se,
        .variance = var,
        .paths = paths,
    };
}

PricingResult reduce_chunks(std::span<const WorkerAccum> chunks,
                            std::size_t reported_paths) noexcept {
    return to_pricing_result(reduce_accum(chunks), reported_paths);
}

GreekEstimate to_greek_estimate(const WorkerAccum& acc) noexcept {
    if (acc.n == 0) {
        return GreekEstimate{};
    }
    const double var = (acc.n > 1)
        ? (acc.m2 / static_cast<double>(acc.n - 1))
        : 0.0;
    const double se = (acc.n > 1)
        ? std::sqrt(var / static_cast<double>(acc.n))
        : 0.0;
    return GreekEstimate{
        .value = acc.mean,
        .std_error = se,
    };
}

GreekEstimate reduce_greek(std::span<const WorkerAccum> chunks) noexcept {
    return to_greek_estimate(reduce_accum(chunks));
}

} // namespace pricer

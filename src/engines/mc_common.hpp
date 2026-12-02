#ifndef PRICER_SRC_ENGINES_MC_COMMON_HPP
#define PRICER_SRC_ENGINES_MC_COMMON_HPP

#include "pricer/core/stats.hpp"
#include "pricer/core/types.hpp"
#include "pricer/engines/monte_carlo.hpp"
#include "pricer/engines/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pricer::mc {

inline constexpr std::size_t kChunkPaths = 4096; // 64 * 64
inline constexpr std::size_t kChunkPairs = 2048; // 32 * 64
inline constexpr std::size_t kStackChunkLimit = 256;

struct GbmCoeffs {
    MarketParams params{};
    std::size_t steps = 1;
    double log_s0 = 0.0;
    double inv_s0 = 0.0;
    double sqrt_T = 0.0;
    double drift_T = 0.0;
    double vol_sqrt_T = 0.0;
    double sigma_T = 0.0;
    double s0_exp_drift = 0.0;
    double disc = 1.0;
    double dt = 0.0;
    double sqrt_dt = 0.0;
    double drift_dt = 0.0;
    double vol_sqrt_dt = 0.0;
    double sigma_dt = 0.0;

    [[nodiscard]] static GbmCoeffs make(const MarketParams& p, std::size_t steps) noexcept {
        GbmCoeffs c{};
        c.params = p;
        c.steps = steps > 0 ? steps : 1;
        c.log_s0 = std::log(p.s0);
        c.inv_s0 = 1.0 / p.s0;
        c.sqrt_T = std::sqrt(p.T);
        const double drift_rate = p.r - p.q - 0.5 * p.sigma * p.sigma;
        c.drift_T = drift_rate * p.T;
        c.vol_sqrt_T = p.sigma * c.sqrt_T;
        c.sigma_T = p.sigma * p.T;
        c.s0_exp_drift = p.s0 * std::exp(c.drift_T);
        c.disc = std::exp(-p.r * p.T);

        c.dt = p.T / static_cast<double>(c.steps);
        c.sqrt_dt = std::sqrt(c.dt);
        c.drift_dt = drift_rate * c.dt;
        c.vol_sqrt_dt = p.sigma * c.sqrt_dt;
        c.sigma_dt = p.sigma * c.dt;
        return c;
    }
};

[[nodiscard]] inline std::size_t total_observations(std::size_t paths, SamplingMode mode) noexcept {
    return (mode == SamplingMode::Antithetic) ? (paths / 2) : paths;
}

[[nodiscard]] inline std::size_t chunk_observations(SamplingMode mode) noexcept {
    return (mode == SamplingMode::Antithetic) ? kChunkPairs : kChunkPaths;
}

[[nodiscard]] inline std::size_t chunk_obs_count(std::size_t chunk_id,
                                                 std::size_t total_obs,
                                                 std::size_t obs_per_chunk) noexcept {
    const std::size_t start = chunk_id * obs_per_chunk;
    return (std::min)(obs_per_chunk, total_obs - start);
}

template <typename Fn>
inline void dispatch_chunks(ThreadPool* pool,
                            std::size_t num_chunks,
                            std::size_t requested_threads,
                            Fn&& fn) noexcept {
    if (pool != nullptr && requested_threads != 1 && num_chunks > 1) {
        pool->parallel_for(num_chunks, requested_threads, std::forward<Fn>(fn));
    } else {
        for (std::size_t c = 0; c < num_chunks; ++c) {
            fn(c);
        }
    }
}

template <OptionType Type>
[[nodiscard]] inline double vanilla_payoff(double spot, double strike) noexcept {
    const double diff = (Type == OptionType::Call) ? (spot - strike) : (strike - spot);
    return (diff < 0.0) ? 0.0 : diff;
}

// Compiled chunk runners implemented in src/engines/mc_gbm.cpp.

[[nodiscard]] WorkerAccum
run_gbm_euro_1step_chunk(const GbmCoeffs& c,
                         const EuropeanSpec& spec,
                         SamplingMode mode,
                         std::uint64_t seed,
                         std::size_t chunk_id,
                         std::size_t chunk_obs) noexcept;

[[nodiscard]] WorkerAccum
run_gbm_euro_multistep_chunk(const GbmCoeffs& c,
                             const EuropeanSpec& spec,
                             SamplingMode mode,
                             std::uint64_t seed,
                             std::size_t chunk_id,
                             std::size_t chunk_obs) noexcept;

[[nodiscard]] std::array<WorkerAccum, 6>
run_gbm_euro_1step_greeks_chunk(const GbmCoeffs& c,
                                const GbmCoeffs& c_tm,
                                const GbmCoeffs& c_tp,
                                double h_theta,
                                const EuropeanSpec& spec,
                                SamplingMode mode,
                                std::uint64_t seed,
                                std::size_t chunk_id,
                                std::size_t chunk_obs) noexcept;

[[nodiscard]] std::array<WorkerAccum, 6>
run_gbm_euro_multistep_greeks_chunk(const GbmCoeffs& c,
                                    const GbmCoeffs& c_tm,
                                    const GbmCoeffs& c_tp,
                                    double h_theta,
                                    const EuropeanSpec& spec,
                                    SamplingMode mode,
                                    std::uint64_t seed,
                                    std::size_t chunk_id,
                                    std::size_t chunk_obs) noexcept;

} // namespace pricer::mc

#endif // PRICER_SRC_ENGINES_MC_COMMON_HPP

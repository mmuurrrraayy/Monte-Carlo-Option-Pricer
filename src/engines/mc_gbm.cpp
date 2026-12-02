#include "engines/mc_common.hpp"
#include "core/math_kernels.hpp"
#include "core/rng_kernels.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pricer::mc {

namespace {

using kernels::fast_exp_scaled_strip;
using kernels::fast_exp_strip;
using kernels::XoshiroStrip;

inline void fill_const(double* PRICER_RESTRICT dst, double v) noexcept {
    for (std::size_t i = 0; i < kStrip; ++i) {
        dst[i] = v;
    }
}

inline void fill_u64(std::uint64_t* PRICER_RESTRICT dst, std::uint64_t v) noexcept {
    for (std::size_t i = 0; i < kStrip; ++i) {
        dst[i] = v;
    }
}

inline void gbm_step_log_strip(double* PRICER_RESTRICT log_s,
                               const double* PRICER_RESTRICT z,
                               double drift_dt,
                               double vol_sqrt_dt) noexcept {
    for (std::size_t i = 0; i < kStrip; ++i) {
        log_s[i] = std::fma(vol_sqrt_dt, z[i], log_s[i] + drift_dt);
    }
}

inline void gbm_step_log_strip_neg(double* PRICER_RESTRICT log_s,
                                   const double* PRICER_RESTRICT z,
                                   double drift_dt,
                                   double vol_sqrt_dt) noexcept {
    for (std::size_t i = 0; i < kStrip; ++i) {
        log_s[i] = std::fma(-vol_sqrt_dt, z[i], log_s[i] + drift_dt);
    }
}

inline void gbm_step_log_ad_strip(double* PRICER_RESTRICT ls_val,
                                  double* PRICER_RESTRICT ls_d1,
                                  const double* PRICER_RESTRICT z,
                                  double drift_dt,
                                  double vol_sqrt_dt,
                                  double sigma_dt,
                                  double sqrt_dt) noexcept {
    for (std::size_t i = 0; i < kStrip; ++i) {
        const double zi = z[i];
        ls_val[i] = std::fma(vol_sqrt_dt, zi, ls_val[i] + drift_dt);
        ls_d1[i] = std::fma(sqrt_dt, zi, ls_d1[i] - sigma_dt);
    }
}

inline void gbm_step_log_ad_strip_neg(double* PRICER_RESTRICT ls_val,
                                      double* PRICER_RESTRICT ls_d1,
                                      const double* PRICER_RESTRICT z,
                                      double drift_dt,
                                      double vol_sqrt_dt,
                                      double sigma_dt,
                                      double sqrt_dt) noexcept {
    for (std::size_t i = 0; i < kStrip; ++i) {
        const double zi = -z[i];
        ls_val[i] = std::fma(vol_sqrt_dt, zi, ls_val[i] + drift_dt);
        ls_d1[i] = std::fma(sqrt_dt, zi, ls_d1[i] - sigma_dt);
    }
}

// ---------------------------------------------------------------------------
// 1. Exact 1-step European GBM Pricing
// ---------------------------------------------------------------------------

template <OptionType Type, bool Antithetic>
WorkerAccum gbm_euro_1step_impl(const GbmCoeffs& c,
                                double strike,
                                std::uint64_t seed,
                                std::size_t chunk_id,
                                std::size_t chunk_obs) noexcept {
    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const double base = c.s0_exp_drift;
    const double vol_sqrt_T = c.vol_sqrt_T;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    auto eval_strip = [&](const double* PRICER_RESTRICT z,
                          double* PRICER_RESTRICT out) noexcept {
        alignas(64) double fac[kStrip];
        fast_exp_scaled_strip<kStrip>(z, vol_sqrt_T, fac);
        if constexpr (Antithetic) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double sp = base * fac[i];
                const double sn = base / fac[i];
                out[i] = half_disc * (vanilla_payoff<Type>(sp, strike) +
                                      vanilla_payoff<Type>(sn, strike));
            }
        } else {
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double st = base * fac[i];
                out[i] = disc * vanilla_payoff<Type>(st, strike);
            }
        }
    };

    alignas(64) double z0[kStrip];
    alignas(64) double z1[kStrip];
    alignas(64) double out0[kStrip];
    alignas(64) double out1[kStrip];

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        rng.next_normals_pair(z0, z1);
        eval_strip(z0, out0);
        eval_strip(z1, out1);
        accum.add_full_strip(out0);
        accum.add_full_strip(out1);
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        rng.next_normals_pair(z0, z1);
        eval_strip(z0, out0);
        if (rem >= kStrip) {
            accum.add_full_strip(out0);
            rem -= kStrip;
            if (rem > 0) {
                eval_strip(z1, out1);
                accum.add_partial(out1, rem);
            }
        } else {
            accum.add_partial(out0, rem);
        }
    }
    return accum.finalize();
}

// ---------------------------------------------------------------------------
// 2. Multi-step GBM Pricing (European, GeomAsian, ArithAsian, Barrier, Lookback)
// ---------------------------------------------------------------------------

template <OptionType Type, bool Antithetic>
WorkerAccum gbm_multistep_euro_impl(const GbmCoeffs& c,
                                    double strike,
                                    std::uint64_t seed,
                                    std::size_t chunk_id,
                                    std::size_t chunk_obs) noexcept {
    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const std::size_t m = c.steps;
    const double log_s0 = c.log_s0;
    const double drift_dt = c.drift_dt;
    const double vol_sqrt_dt = c.vol_sqrt_dt;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    alignas(64) double z0[kStrip];
    alignas(64) double z1[kStrip];
    alignas(64) double ls0_p[kStrip];
    alignas(64) double ls1_p[kStrip];
    alignas(64) double ls0_n[kStrip];
    alignas(64) double ls1_n[kStrip];
    alignas(64) double out0[kStrip];
    alignas(64) double out1[kStrip];

    auto run_pair = [&]() noexcept {
        fill_const(ls0_p, log_s0);
        fill_const(ls1_p, log_s0);
        if constexpr (Antithetic) {
            fill_const(ls0_n, log_s0);
            fill_const(ls1_n, log_s0);
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                gbm_step_log_strip(ls0_p, z0, drift_dt, vol_sqrt_dt);
                gbm_step_log_strip(ls1_p, z1, drift_dt, vol_sqrt_dt);
                gbm_step_log_strip_neg(ls0_n, z0, drift_dt, vol_sqrt_dt);
                gbm_step_log_strip_neg(ls1_n, z1, drift_dt, vol_sqrt_dt);
            }
            alignas(64) double s0p[kStrip], s0n[kStrip], s1p[kStrip], s1n[kStrip];
            fast_exp_strip<kStrip>(ls0_p, s0p);
            fast_exp_strip<kStrip>(ls0_n, s0n);
            fast_exp_strip<kStrip>(ls1_p, s1p);
            fast_exp_strip<kStrip>(ls1_n, s1n);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = half_disc * (vanilla_payoff<Type>(s0p[i], strike) +
                                       vanilla_payoff<Type>(s0n[i], strike));
                out1[i] = half_disc * (vanilla_payoff<Type>(s1p[i], strike) +
                                       vanilla_payoff<Type>(s1n[i], strike));
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                gbm_step_log_strip(ls0_p, z0, drift_dt, vol_sqrt_dt);
                gbm_step_log_strip(ls1_p, z1, drift_dt, vol_sqrt_dt);
            }
            alignas(64) double s0p[kStrip], s1p[kStrip];
            fast_exp_strip<kStrip>(ls0_p, s0p);
            fast_exp_strip<kStrip>(ls1_p, s1p);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = disc * vanilla_payoff<Type>(s0p[i], strike);
                out1[i] = disc * vanilla_payoff<Type>(s1p[i], strike);
            }
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        accum.add_full_strip(out0);
        accum.add_full_strip(out1);
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            accum.add_full_strip(out0);
            rem -= kStrip;
            if (rem > 0) {
                accum.add_partial(out1, rem);
            }
        } else {
            accum.add_partial(out0, rem);
        }
    }
    return accum.finalize();
}

template <OptionType Type, bool Antithetic>
WorkerAccum gbm_multistep_geom_asian_impl(const GbmCoeffs& c,
                                          double strike,
                                          std::uint64_t seed,
                                          std::size_t chunk_id,
                                          std::size_t chunk_obs) noexcept {
    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const std::size_t m = c.steps;
    const double inv_steps = 1.0 / static_cast<double>(m);
    const double log_s0 = c.log_s0;
    const double drift_dt = c.drift_dt;
    const double vol_sqrt_dt = c.vol_sqrt_dt;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double ls0_p[kStrip], ls1_p[kStrip], sum0_p[kStrip], sum1_p[kStrip];
    alignas(64) double ls0_n[kStrip], ls1_n[kStrip], sum0_n[kStrip], sum1_n[kStrip];
    alignas(64) double out0[kStrip], out1[kStrip];

    auto run_pair = [&]() noexcept {
        fill_const(ls0_p, log_s0);
        fill_const(ls1_p, log_s0);
        fill_const(sum0_p, 0.0);
        fill_const(sum1_p, 0.0);
        if constexpr (Antithetic) {
            fill_const(ls0_n, log_s0);
            fill_const(ls1_n, log_s0);
            fill_const(sum0_n, 0.0);
            fill_const(sum1_n, 0.0);
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    const double l0p = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    const double l1p = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    const double l0n = std::fma(-vol_sqrt_dt, z0[i], ls0_n[i] + drift_dt);
                    const double l1n = std::fma(-vol_sqrt_dt, z1[i], ls1_n[i] + drift_dt);
                    ls0_p[i] = l0p;
                    ls1_p[i] = l1p;
                    ls0_n[i] = l0n;
                    ls1_n[i] = l1n;
                    sum0_p[i] += l0p;
                    sum1_p[i] += l1p;
                    sum0_n[i] += l0n;
                    sum1_n[i] += l1n;
                }
            }
            alignas(64) double g0p[kStrip], g0n[kStrip], g1p[kStrip], g1n[kStrip];
            fast_exp_scaled_strip<kStrip>(sum0_p, inv_steps, g0p);
            fast_exp_scaled_strip<kStrip>(sum0_n, inv_steps, g0n);
            fast_exp_scaled_strip<kStrip>(sum1_p, inv_steps, g1p);
            fast_exp_scaled_strip<kStrip>(sum1_n, inv_steps, g1n);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = half_disc * (vanilla_payoff<Type>(g0p[i], strike) +
                                       vanilla_payoff<Type>(g0n[i], strike));
                out1[i] = half_disc * (vanilla_payoff<Type>(g1p[i], strike) +
                                       vanilla_payoff<Type>(g1n[i], strike));
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    const double l0 = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    const double l1 = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    ls0_p[i] = l0;
                    ls1_p[i] = l1;
                    sum0_p[i] += l0;
                    sum1_p[i] += l1;
                }
            }
            alignas(64) double g0p[kStrip], g1p[kStrip];
            fast_exp_scaled_strip<kStrip>(sum0_p, inv_steps, g0p);
            fast_exp_scaled_strip<kStrip>(sum1_p, inv_steps, g1p);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = disc * vanilla_payoff<Type>(g0p[i], strike);
                out1[i] = disc * vanilla_payoff<Type>(g1p[i], strike);
            }
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        accum.add_full_strip(out0);
        accum.add_full_strip(out1);
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            accum.add_full_strip(out0);
            rem -= kStrip;
            if (rem > 0) {
                accum.add_partial(out1, rem);
            }
        } else {
            accum.add_partial(out0, rem);
        }
    }
    return accum.finalize();
}

template <OptionType Type, bool Antithetic>
WorkerAccum gbm_multistep_arith_asian_impl(const GbmCoeffs& c,
                                           double strike,
                                           std::uint64_t seed,
                                           std::size_t chunk_id,
                                           std::size_t chunk_obs) noexcept {
    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const std::size_t m = c.steps;
    const double inv_steps = 1.0 / static_cast<double>(m);
    const double log_s0 = c.log_s0;
    const double drift_dt = c.drift_dt;
    const double vol_sqrt_dt = c.vol_sqrt_dt;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double ls0_p[kStrip], ls1_p[kStrip], sum0_p[kStrip], sum1_p[kStrip];
    alignas(64) double ls0_n[kStrip], ls1_n[kStrip], sum0_n[kStrip], sum1_n[kStrip];
    alignas(64) double out0[kStrip], out1[kStrip];

    auto run_pair = [&]() noexcept {
        fill_const(ls0_p, log_s0);
        fill_const(ls1_p, log_s0);
        fill_const(sum0_p, 0.0);
        fill_const(sum1_p, 0.0);
        if constexpr (Antithetic) {
            fill_const(ls0_n, log_s0);
            fill_const(ls1_n, log_s0);
            fill_const(sum0_n, 0.0);
            fill_const(sum1_n, 0.0);
            alignas(64) double s0p[kStrip], s1p[kStrip], s0n[kStrip], s1n[kStrip];
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    ls0_p[i] = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    ls1_p[i] = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    ls0_n[i] = std::fma(-vol_sqrt_dt, z0[i], ls0_n[i] + drift_dt);
                    ls1_n[i] = std::fma(-vol_sqrt_dt, z1[i], ls1_n[i] + drift_dt);
                }
                fast_exp_strip<kStrip>(ls0_p, s0p);
                fast_exp_strip<kStrip>(ls1_p, s1p);
                fast_exp_strip<kStrip>(ls0_n, s0n);
                fast_exp_strip<kStrip>(ls1_n, s1n);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    sum0_p[i] += s0p[i];
                    sum1_p[i] += s1p[i];
                    sum0_n[i] += s0n[i];
                    sum1_n[i] += s1n[i];
                }
            }
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = half_disc * (vanilla_payoff<Type>(sum0_p[i] * inv_steps, strike) +
                                       vanilla_payoff<Type>(sum0_n[i] * inv_steps, strike));
                out1[i] = half_disc * (vanilla_payoff<Type>(sum1_p[i] * inv_steps, strike) +
                                       vanilla_payoff<Type>(sum1_n[i] * inv_steps, strike));
            }
        } else {
            alignas(64) double s0p[kStrip], s1p[kStrip];
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    ls0_p[i] = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    ls1_p[i] = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                }
                fast_exp_strip<kStrip>(ls0_p, s0p);
                fast_exp_strip<kStrip>(ls1_p, s1p);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    sum0_p[i] += s0p[i];
                    sum1_p[i] += s1p[i];
                }
            }
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = disc * vanilla_payoff<Type>(sum0_p[i] * inv_steps, strike);
                out1[i] = disc * vanilla_payoff<Type>(sum1_p[i] * inv_steps, strike);
            }
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        accum.add_full_strip(out0);
        accum.add_full_strip(out1);
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            accum.add_full_strip(out0);
            rem -= kStrip;
            if (rem > 0) {
                accum.add_partial(out1, rem);
            }
        } else {
            accum.add_partial(out0, rem);
        }
    }
    return accum.finalize();
}

template <OptionType Type, BarrierType BType, bool Antithetic>
WorkerAccum gbm_multistep_barrier_impl(const GbmCoeffs& c,
                                       double strike,
                                       double barrier,
                                       std::uint64_t seed,
                                       std::size_t chunk_id,
                                       std::size_t chunk_obs) noexcept {
    constexpr bool kIsUp = (BType == BarrierType::UpOut || BType == BarrierType::UpIn);
    constexpr bool kIsKnockOut = (BType == BarrierType::UpOut || BType == BarrierType::DownOut);

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const std::size_t m = c.steps;
    const double log_s0 = c.log_s0;
    const double log_b = std::log(barrier);
    const double drift_dt = c.drift_dt;
    const double vol_sqrt_dt = c.vol_sqrt_dt;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double ls0_p[kStrip], ls1_p[kStrip];
    alignas(64) double ls0_n[kStrip], ls1_n[kStrip];
    alignas(64) std::uint64_t k0_p[kStrip], k1_p[kStrip];
    alignas(64) std::uint64_t k0_n[kStrip], k1_n[kStrip];
    alignas(64) double out0[kStrip], out1[kStrip];

    auto eval_bar_spot = [&](double spot, std::uint64_t knocked) noexcept -> double {
        const double raw = vanilla_payoff<Type>(spot, strike);
        if constexpr (kIsKnockOut) {
            return (knocked != 0ULL) ? 0.0 : raw;
        } else {
            return (knocked != 0ULL) ? raw : 0.0;
        }
    };

    auto run_pair = [&]() noexcept {
        fill_const(ls0_p, log_s0);
        fill_const(ls1_p, log_s0);
        fill_u64(k0_p, 0ULL);
        fill_u64(k1_p, 0ULL);
        if constexpr (Antithetic) {
            fill_const(ls0_n, log_s0);
            fill_const(ls1_n, log_s0);
            fill_u64(k0_n, 0ULL);
            fill_u64(k1_n, 0ULL);
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    const double l0p = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    const double l1p = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    const double l0n = std::fma(-vol_sqrt_dt, z0[i], ls0_n[i] + drift_dt);
                    const double l1n = std::fma(-vol_sqrt_dt, z1[i], ls1_n[i] + drift_dt);
                    ls0_p[i] = l0p;
                    ls1_p[i] = l1p;
                    ls0_n[i] = l0n;
                    ls1_n[i] = l1n;
                    if constexpr (kIsUp) {
                        k0_p[i] |= (l0p >= log_b) ? 1ULL : 0ULL;
                        k1_p[i] |= (l1p >= log_b) ? 1ULL : 0ULL;
                        k0_n[i] |= (l0n >= log_b) ? 1ULL : 0ULL;
                        k1_n[i] |= (l1n >= log_b) ? 1ULL : 0ULL;
                    } else {
                        k0_p[i] |= (l0p <= log_b) ? 1ULL : 0ULL;
                        k1_p[i] |= (l1p <= log_b) ? 1ULL : 0ULL;
                        k0_n[i] |= (l0n <= log_b) ? 1ULL : 0ULL;
                        k1_n[i] |= (l1n <= log_b) ? 1ULL : 0ULL;
                    }
                }
            }
            alignas(64) double s0p[kStrip], s0n[kStrip], s1p[kStrip], s1n[kStrip];
            fast_exp_strip<kStrip>(ls0_p, s0p);
            fast_exp_strip<kStrip>(ls0_n, s0n);
            fast_exp_strip<kStrip>(ls1_p, s1p);
            fast_exp_strip<kStrip>(ls1_n, s1n);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = half_disc * (eval_bar_spot(s0p[i], k0_p[i]) + eval_bar_spot(s0n[i], k0_n[i]));
                out1[i] = half_disc * (eval_bar_spot(s1p[i], k1_p[i]) + eval_bar_spot(s1n[i], k1_n[i]));
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    const double l0 = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    const double l1 = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    ls0_p[i] = l0;
                    ls1_p[i] = l1;
                    if constexpr (kIsUp) {
                        k0_p[i] |= (l0 >= log_b) ? 1ULL : 0ULL;
                        k1_p[i] |= (l1 >= log_b) ? 1ULL : 0ULL;
                    } else {
                        k0_p[i] |= (l0 <= log_b) ? 1ULL : 0ULL;
                        k1_p[i] |= (l1 <= log_b) ? 1ULL : 0ULL;
                    }
                }
            }
            alignas(64) double s0p[kStrip], s1p[kStrip];
            fast_exp_strip<kStrip>(ls0_p, s0p);
            fast_exp_strip<kStrip>(ls1_p, s1p);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = disc * eval_bar_spot(s0p[i], k0_p[i]);
                out1[i] = disc * eval_bar_spot(s1p[i], k1_p[i]);
            }
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        accum.add_full_strip(out0);
        accum.add_full_strip(out1);
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            accum.add_full_strip(out0);
            rem -= kStrip;
            if (rem > 0) {
                accum.add_partial(out1, rem);
            }
        } else {
            accum.add_partial(out0, rem);
        }
    }
    return accum.finalize();
}

template <OptionType Type, LookbackStyle Style, bool Antithetic>
WorkerAccum gbm_multistep_lookback_impl(const GbmCoeffs& c,
                                        double strike,
                                        std::uint64_t seed,
                                        std::size_t chunk_id,
                                        std::size_t chunk_obs) noexcept {
    constexpr bool kTracksMax =
        (Style == LookbackStyle::FixedStrike && Type == OptionType::Call) ||
        (Style == LookbackStyle::FloatingStrike && Type == OptionType::Put);

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const std::size_t m = c.steps;
    const double log_s0 = c.log_s0;
    const double drift_dt = c.drift_dt;
    const double vol_sqrt_dt = c.vol_sqrt_dt;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double ls0_p[kStrip], ls1_p[kStrip], ext0_p[kStrip], ext1_p[kStrip];
    alignas(64) double ls0_n[kStrip], ls1_n[kStrip], ext0_n[kStrip], ext1_n[kStrip];
    alignas(64) double out0[kStrip], out1[kStrip];

    auto eval_lb_strip = [&](const double* PRICER_RESTRICT ext_ls,
                             const double* PRICER_RESTRICT final_ls,
                             double* PRICER_RESTRICT pay_out) noexcept {
        alignas(64) double ext_spot[kStrip];
        fast_exp_strip<kStrip>(ext_ls, ext_spot);
        if constexpr (Style == LookbackStyle::FixedStrike) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                pay_out[i] = vanilla_payoff<Type>(ext_spot[i], strike);
            }
        } else {
            alignas(64) double term_spot[kStrip];
            fast_exp_strip<kStrip>(final_ls, term_spot);
            for (std::size_t i = 0; i < kStrip; ++i) {
                if constexpr (Type == OptionType::Call) {
                    pay_out[i] = term_spot[i] - ext_spot[i];
                } else {
                    pay_out[i] = ext_spot[i] - term_spot[i];
                }
            }
        }
    };

    auto run_pair = [&]() noexcept {
        fill_const(ls0_p, log_s0);
        fill_const(ls1_p, log_s0);
        fill_const(ext0_p, log_s0);
        fill_const(ext1_p, log_s0);
        if constexpr (Antithetic) {
            fill_const(ls0_n, log_s0);
            fill_const(ls1_n, log_s0);
            fill_const(ext0_n, log_s0);
            fill_const(ext1_n, log_s0);
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    const double l0p = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    const double l1p = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    const double l0n = std::fma(-vol_sqrt_dt, z0[i], ls0_n[i] + drift_dt);
                    const double l1n = std::fma(-vol_sqrt_dt, z1[i], ls1_n[i] + drift_dt);
                    ls0_p[i] = l0p;
                    ls1_p[i] = l1p;
                    ls0_n[i] = l0n;
                    ls1_n[i] = l1n;
                    if constexpr (kTracksMax) {
                        ext0_p[i] = (l0p > ext0_p[i]) ? l0p : ext0_p[i];
                        ext1_p[i] = (l1p > ext1_p[i]) ? l1p : ext1_p[i];
                        ext0_n[i] = (l0n > ext0_n[i]) ? l0n : ext0_n[i];
                        ext1_n[i] = (l1n > ext1_n[i]) ? l1n : ext1_n[i];
                    } else {
                        ext0_p[i] = (l0p < ext0_p[i]) ? l0p : ext0_p[i];
                        ext1_p[i] = (l1p < ext1_p[i]) ? l1p : ext1_p[i];
                        ext0_n[i] = (l0n < ext0_n[i]) ? l0n : ext0_n[i];
                        ext1_n[i] = (l1n < ext1_n[i]) ? l1n : ext1_n[i];
                    }
                }
            }
            alignas(64) double p0p[kStrip], p0n[kStrip], p1p[kStrip], p1n[kStrip];
            eval_lb_strip(ext0_p, ls0_p, p0p);
            eval_lb_strip(ext0_n, ls0_n, p0n);
            eval_lb_strip(ext1_p, ls1_p, p1p);
            eval_lb_strip(ext1_n, ls1_n, p1n);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = half_disc * (p0p[i] + p0n[i]);
                out1[i] = half_disc * (p1p[i] + p1n[i]);
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                for (std::size_t i = 0; i < kStrip; ++i) {
                    const double l0 = std::fma(vol_sqrt_dt, z0[i], ls0_p[i] + drift_dt);
                    const double l1 = std::fma(vol_sqrt_dt, z1[i], ls1_p[i] + drift_dt);
                    ls0_p[i] = l0;
                    ls1_p[i] = l1;
                    if constexpr (kTracksMax) {
                        ext0_p[i] = (l0 > ext0_p[i]) ? l0 : ext0_p[i];
                        ext1_p[i] = (l1 > ext1_p[i]) ? l1 : ext1_p[i];
                    } else {
                        ext0_p[i] = (l0 < ext0_p[i]) ? l0 : ext0_p[i];
                        ext1_p[i] = (l1 < ext1_p[i]) ? l1 : ext1_p[i];
                    }
                }
            }
            alignas(64) double p0p[kStrip], p1p[kStrip];
            eval_lb_strip(ext0_p, ls0_p, p0p);
            eval_lb_strip(ext1_p, ls1_p, p1p);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out0[i] = disc * p0p[i];
                out1[i] = disc * p1p[i];
            }
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        accum.add_full_strip(out0);
        accum.add_full_strip(out1);
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            accum.add_full_strip(out0);
            rem -= kStrip;
            if (rem > 0) {
                accum.add_partial(out1, rem);
            }
        } else {
            accum.add_partial(out0, rem);
        }
    }
    return accum.finalize();
}

// ---------------------------------------------------------------------------
// 3. Exact 1-step European GBM 5-Greeks (Pathwise AD + Mixed PW-LR Gamma + CRN Theta)
// ---------------------------------------------------------------------------

template <OptionType Type, bool Antithetic>
std::array<WorkerAccum, 6>
gbm_euro_1step_greeks_impl(const GbmCoeffs& c,
                           const GbmCoeffs& c_tm,
                           const GbmCoeffs& c_tp,
                           double h_theta,
                           double strike,
                           std::uint64_t seed,
                           std::size_t chunk_id,
                           std::size_t chunk_obs) noexcept {
    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    std::array<ChunkAccum, 6> acc{};

    const double base = c.s0_exp_drift;
    const double vol_sqrt_T = c.vol_sqrt_T;
    const double sqrt_T = c.sqrt_T;
    const double sigma_T = c.sigma_T;
    const double T = c.params.T;
    const double inv_s0 = c.inv_s0;
    const double disc = c.disc;
    const double neg_T_disc = -T * disc;

    const double base_tm = c_tm.s0_exp_drift;
    const double vol_tm = c_tm.vol_sqrt_T;
    const double disc_tm = c_tm.disc;
    const double base_tp = c_tp.s0_exp_drift;
    const double vol_tp = c_tp.vol_sqrt_T;
    const double disc_tp = c_tp.disc;
    const double inv_2h = 0.5 / h_theta;

    const double inv_s0_vol_sqrt_t = (vol_sqrt_T > 0.0)
        ? (1.0 / (c.params.s0 * vol_sqrt_T))
        : 0.0;

    auto eval_strip = [&](const double* PRICER_RESTRICT z,
                          double (&o)[6][kStrip]) noexcept {
        alignas(64) double fac[kStrip];
        alignas(64) double fac_tm[kStrip];
        alignas(64) double fac_tp[kStrip];
        fast_exp_scaled_strip<kStrip>(z, vol_sqrt_T, fac);
        fast_exp_scaled_strip<kStrip>(z, vol_tm, fac_tm);
        fast_exp_scaled_strip<kStrip>(z, vol_tp, fac_tp);

        if constexpr (Antithetic) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double zi = z[i];
                const double factor = fac[i];
                const double sp = base * factor;
                const double sn = base / factor;

                const double d_log_dsig_p = std::fma(sqrt_T, zi, -sigma_T);
                const double d_log_dsig_n = std::fma(-sqrt_T, zi, -sigma_T);

                const bool itm_p = (Type == OptionType::Call) ? (sp > strike) : (strike > sp);
                const bool itm_n = (Type == OptionType::Call) ? (sn > strike) : (strike > sn);
                constexpr double kSign = (Type == OptionType::Call) ? 1.0 : -1.0;

                const double pay_p = itm_p ? (kSign * (sp - strike)) : 0.0;
                const double pay_n = itm_n ? (kSign * (sn - strike)) : 0.0;

                const double dp_dS0_p = itm_p ? (kSign * sp * inv_s0) : 0.0;
                const double dp_dS0_n = itm_n ? (kSign * sn * inv_s0) : 0.0;

                const double dp_dsig_p = itm_p ? (kSign * sp * d_log_dsig_p) : 0.0;
                const double dp_dsig_n = itm_n ? (kSign * sn * d_log_dsig_n) : 0.0;

                const double dp_dr_p = itm_p ? (kSign * sp * T) : 0.0;
                const double dp_dr_n = itm_n ? (kSign * sn * T) : 0.0;

                const double pv_p = disc * pay_p;
                const double pv_n = disc * pay_n;
                const double del_p = disc * dp_dS0_p;
                const double del_n = disc * dp_dS0_n;
                const double gam_p = del_p * (zi - vol_sqrt_T) * inv_s0_vol_sqrt_t;
                const double gam_n = del_n * ((-zi) - vol_sqrt_T) * inv_s0_vol_sqrt_t;
                const double veg_p = disc * dp_dsig_p;
                const double veg_n = disc * dp_dsig_n;
                const double rho_p = std::fma(neg_T_disc, pay_p, disc * dp_dr_p);
                const double rho_n = std::fma(neg_T_disc, pay_n, disc * dp_dr_n);

                const double f_tm = fac_tm[i];
                const double f_tp = fac_tp[i];
                const double v_tm = 0.5 * disc_tm * (
                    vanilla_payoff<Type>(base_tm * f_tm, strike) +
                    vanilla_payoff<Type>(base_tm / f_tm, strike));
                const double v_tp = 0.5 * disc_tp * (
                    vanilla_payoff<Type>(base_tp * f_tp, strike) +
                    vanilla_payoff<Type>(base_tp / f_tp, strike));

                o[0][i] = 0.5 * (pv_p + pv_n);
                o[1][i] = 0.5 * (del_p + del_n);
                o[2][i] = 0.5 * (gam_p + gam_n);
                o[3][i] = 0.5 * (veg_p + veg_n);
                o[4][i] = (v_tm - v_tp) * inv_2h;
                o[5][i] = 0.5 * (rho_p + rho_n);
            }
        } else {
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double zi = z[i];
                const double st = base * fac[i];
                const double d_log_dsig = std::fma(sqrt_T, zi, -sigma_T);

                const bool itm = (Type == OptionType::Call) ? (st > strike) : (strike > st);
                constexpr double kSign = (Type == OptionType::Call) ? 1.0 : -1.0;

                const double pay = itm ? (kSign * (st - strike)) : 0.0;
                const double dp_dS0 = itm ? (kSign * st * inv_s0) : 0.0;
                const double dp_dsig = itm ? (kSign * st * d_log_dsig) : 0.0;
                const double dp_dr = itm ? (kSign * st * T) : 0.0;

                const double del = disc * dp_dS0;
                const double v_tm = disc_tm * vanilla_payoff<Type>(base_tm * fac_tm[i], strike);
                const double v_tp = disc_tp * vanilla_payoff<Type>(base_tp * fac_tp[i], strike);

                o[0][i] = disc * pay;
                o[1][i] = del;
                o[2][i] = del * (zi - vol_sqrt_T) * inv_s0_vol_sqrt_t;
                o[3][i] = disc * dp_dsig;
                o[4][i] = (v_tm - v_tp) * inv_2h;
                o[5][i] = std::fma(neg_T_disc, pay, disc * dp_dr);
            }
        }
    };

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double o0[6][kStrip];
    alignas(64) double o1[6][kStrip];

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        rng.next_normals_pair(z0, z1);
        eval_strip(z0, o0);
        eval_strip(z1, o1);
        for (std::size_t k = 0; k < 6; ++k) {
            acc[k].add_full_strip(o0[k]);
            acc[k].add_full_strip(o1[k]);
        }
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        rng.next_normals_pair(z0, z1);
        eval_strip(z0, o0);
        if (rem >= kStrip) {
            for (std::size_t k = 0; k < 6; ++k) acc[k].add_full_strip(o0[k]);
            rem -= kStrip;
            if (rem > 0) {
                eval_strip(z1, o1);
                for (std::size_t k = 0; k < 6; ++k) acc[k].add_partial(o1[k], rem);
            }
        } else {
            for (std::size_t k = 0; k < 6; ++k) acc[k].add_partial(o0[k], rem);
        }
    }

    std::array<WorkerAccum, 6> res{};
    for (std::size_t k = 0; k < 6; ++k) {
        res[k] = acc[k].finalize();
    }
    return res;
}

// ---------------------------------------------------------------------------
// 4. Multi-step GBM 5-Greeks (European, GeomAsian, ArithAsian, Lookback)
// ---------------------------------------------------------------------------

enum class SmoothKind : std::uint8_t {
    European,
    GeometricAsian,
    ArithmeticAsian,
    LookbackFixed,
    LookbackFloating,
};

template <SmoothKind Kind, OptionType Type, bool Antithetic>
std::array<WorkerAccum, 6>
gbm_multistep_greeks_impl(const GbmCoeffs& c,
                          const GbmCoeffs& c_tm,
                          const GbmCoeffs& c_tp,
                          double h_theta,
                          double eps_s0_rel,
                          double strike,
                          std::uint64_t seed,
                          std::size_t chunk_id,
                          std::size_t chunk_obs) noexcept {
    constexpr bool kTracksMax =
        (Kind == SmoothKind::LookbackFixed && Type == OptionType::Call) ||
        (Kind == SmoothKind::LookbackFloating && Type == OptionType::Put);
    constexpr double kSign = (Type == OptionType::Call) ? 1.0 : -1.0;

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    std::array<ChunkAccum, 6> acc{};

    const std::size_t m = c.steps;
    const double dm = static_cast<double>(m);
    const double inv_steps = 1.0 / dm;
    const double log_s0 = c.log_s0;
    const double inv_s0 = c.inv_s0;
    const double T = c.params.T;
    const double disc = c.disc;
    const double neg_T_disc = -T * disc;
    const double disc_tm = c_tm.disc;
    const double disc_tp = c_tp.disc;
    const double inv_2h = 0.5 / h_theta;

    const double eps_s0 = eps_s0_rel * c.params.s0;
    const double inv_2eps_s0 = 0.5 / eps_s0;
    const double scale_plus = 1.0 + eps_s0_rel;
    const double scale_minus = 1.0 - eps_s0_rel;

    // Effective log-normal moments for single-Gaussian mixed PW-LR Gamma (European & GeomAsian).
    double sigma_eff = c.vol_sqrt_T;
    double mean_log_shift = c.log_s0 + c.drift_T;
    if constexpr (Kind == SmoothKind::GeometricAsian) {
        const double factor = std::sqrt(((dm + 1.0) * (2.0 * dm + 1.0)) / (6.0 * dm * dm));
        sigma_eff = c.params.sigma * c.sqrt_T * factor;
        mean_log_shift = c.log_s0 +
            (c.params.r - c.params.q - 0.5 * c.params.sigma * c.params.sigma) * T *
            ((dm + 1.0) / (2.0 * dm));
    }
    const bool has_vol = (sigma_eff > 0.0);
    const double inv_sig_eff = has_vol ? (1.0 / sigma_eff) : 0.0;
    const double inv_s0_sig_eff = has_vol ? (1.0 / (c.params.s0 * sigma_eff)) : 0.0;
    const double geom_d2 = T * ((dm + 1.0) / (2.0 * dm));

    struct SideState {
        alignas(64) double ls_val[kStrip];
        alignas(64) double ls_d1[kStrip];
        alignas(64) double st_val[kStrip];
        alignas(64) double st_d1[kStrip];
        alignas(64) double st_d2[kStrip];
        alignas(64) double tm_ls[kStrip];
        alignas(64) double tp_ls[kStrip];
        alignas(64) double tm_st[kStrip];
        alignas(64) double tp_st[kStrip];

        void init(double ls0) noexcept {
            fill_const(ls_val, ls0);
            fill_const(ls_d1, 0.0);
            fill_const(tm_ls, ls0);
            fill_const(tp_ls, ls0);
            if constexpr (Kind == SmoothKind::LookbackFixed || Kind == SmoothKind::LookbackFloating) {
                fill_const(st_val, ls0);
                fill_const(st_d1, 0.0);
                fill_const(st_d2, 0.0);
                fill_const(tm_st, ls0);
                fill_const(tp_st, ls0);
            } else if constexpr (Kind != SmoothKind::European) {
                fill_const(st_val, 0.0);
                fill_const(st_d1, 0.0);
                fill_const(st_d2, 0.0);
                fill_const(tm_st, 0.0);
                fill_const(tp_st, 0.0);
            }
        }
    };

    auto step_side = [&](SideState& st,
                         const double* PRICER_RESTRICT z,
                         bool negate_z,
                         double t_cur) noexcept {
        if (!negate_z) {
            gbm_step_log_ad_strip(st.ls_val, st.ls_d1, z,
                                  c.drift_dt, c.vol_sqrt_dt, c.sigma_dt, c.sqrt_dt);
            gbm_step_log_strip(st.tm_ls, z, c_tm.drift_dt, c_tm.vol_sqrt_dt);
            gbm_step_log_strip(st.tp_ls, z, c_tp.drift_dt, c_tp.vol_sqrt_dt);
        } else {
            gbm_step_log_ad_strip_neg(st.ls_val, st.ls_d1, z,
                                      c.drift_dt, c.vol_sqrt_dt, c.sigma_dt, c.sqrt_dt);
            gbm_step_log_strip_neg(st.tm_ls, z, c_tm.drift_dt, c_tm.vol_sqrt_dt);
            gbm_step_log_strip_neg(st.tp_ls, z, c_tp.drift_dt, c_tp.vol_sqrt_dt);
        }

        if constexpr (Kind == SmoothKind::GeometricAsian) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                st.st_val[i] += st.ls_val[i];
                st.st_d1[i] += st.ls_d1[i];
                st.tm_st[i] += st.tm_ls[i];
                st.tp_st[i] += st.tp_ls[i];
            }
        } else if constexpr (Kind == SmoothKind::ArithmeticAsian) {
            alignas(64) double s_cur[kStrip];
            alignas(64) double s_tm[kStrip];
            alignas(64) double s_tp[kStrip];
            fast_exp_strip<kStrip>(st.ls_val, s_cur);
            fast_exp_strip<kStrip>(st.tm_ls, s_tm);
            fast_exp_strip<kStrip>(st.tp_ls, s_tp);
            for (std::size_t i = 0; i < kStrip; ++i) {
                st.st_val[i] += s_cur[i];
                st.st_d1[i] = std::fma(s_cur[i], st.ls_d1[i], st.st_d1[i]);
                st.st_d2[i] = std::fma(s_cur[i], t_cur, st.st_d2[i]);
                st.tm_st[i] += s_tm[i];
                st.tp_st[i] += s_tp[i];
            }
        } else if constexpr (Kind == SmoothKind::LookbackFixed || Kind == SmoothKind::LookbackFloating) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double lv = st.ls_val[i];
                const bool bet = kTracksMax ? (lv > st.st_val[i]) : (lv < st.st_val[i]);
                st.st_val[i] = bet ? lv : st.st_val[i];
                st.st_d1[i] = bet ? st.ls_d1[i] : st.st_d1[i];
                st.st_d2[i] = bet ? t_cur : st.st_d2[i];

                const double tmv = st.tm_ls[i];
                const double tpv = st.tp_ls[i];
                if constexpr (kTracksMax) {
                    st.tm_st[i] = (tmv > st.tm_st[i]) ? tmv : st.tm_st[i];
                    st.tp_st[i] = (tpv > st.tp_st[i]) ? tpv : st.tp_st[i];
                } else {
                    st.tm_st[i] = (tmv < st.tm_st[i]) ? tmv : st.tm_st[i];
                    st.tp_st[i] = (tpv < st.tp_st[i]) ? tpv : st.tp_st[i];
                }
            }
        }
    };

    auto eval_side = [&](const SideState& st, double (&o)[6][kStrip]) noexcept {
        alignas(64) double e_base[kStrip];
        alignas(64) double e_base2[kStrip];
        alignas(64) double e_tm[kStrip];
        alignas(64) double e_tm2[kStrip];
        alignas(64) double e_tp[kStrip];
        alignas(64) double e_tp2[kStrip];

        if constexpr (Kind == SmoothKind::European) {
            fast_exp_strip<kStrip>(st.ls_val, e_base);
            fast_exp_strip<kStrip>(st.tm_ls, e_tm);
            fast_exp_strip<kStrip>(st.tp_ls, e_tp);
        } else if constexpr (Kind == SmoothKind::GeometricAsian) {
            fast_exp_scaled_strip<kStrip>(st.st_val, inv_steps, e_base);
            fast_exp_scaled_strip<kStrip>(st.tm_st, inv_steps, e_tm);
            fast_exp_scaled_strip<kStrip>(st.tp_st, inv_steps, e_tp);
        } else if constexpr (Kind == SmoothKind::LookbackFixed) {
            fast_exp_strip<kStrip>(st.st_val, e_base);
            fast_exp_strip<kStrip>(st.tm_st, e_tm);
            fast_exp_strip<kStrip>(st.tp_st, e_tp);
        } else if constexpr (Kind == SmoothKind::LookbackFloating) {
            fast_exp_strip<kStrip>(st.st_val, e_base);
            fast_exp_strip<kStrip>(st.ls_val, e_base2);
            fast_exp_strip<kStrip>(st.tm_ls, e_tm);
            fast_exp_strip<kStrip>(st.tm_st, e_tm2);
            fast_exp_strip<kStrip>(st.tp_ls, e_tp);
            fast_exp_strip<kStrip>(st.tp_st, e_tp2);
        }

        for (std::size_t i = 0; i < kStrip; ++i) {
            double pay = 0.0;
            double dp_d0 = 0.0;
            double dp_d1 = 0.0;
            double dp_d2 = 0.0;
            double gam = 0.0;
            double v_tm = 0.0;
            double v_tp = 0.0;

            if constexpr (Kind == SmoothKind::European) {
                const double spot = e_base[i];
                const bool itm = (Type == OptionType::Call) ? (spot > strike) : (strike > spot);
                pay = itm ? (kSign * (spot - strike)) : 0.0;
                dp_d0 = itm ? (kSign * spot * inv_s0) : 0.0;
                dp_d1 = itm ? (kSign * spot * st.ls_d1[i]) : 0.0;
                dp_d2 = itm ? (kSign * spot * T) : 0.0;

                const double del = disc * dp_d0;
                const double z_t = (st.ls_val[i] - mean_log_shift) * inv_sig_eff;
                gam = del * (z_t - sigma_eff) * inv_s0_sig_eff;
                v_tm = disc_tm * vanilla_payoff<Type>(e_tm[i], strike);
                v_tp = disc_tp * vanilla_payoff<Type>(e_tp[i], strike);
            } else if constexpr (Kind == SmoothKind::GeometricAsian) {
                const double log_g = st.st_val[i] * inv_steps;
                const double g_spot = e_base[i];
                const bool itm = (Type == OptionType::Call) ? (g_spot > strike) : (strike > g_spot);
                pay = itm ? (kSign * (g_spot - strike)) : 0.0;
                dp_d0 = itm ? (kSign * g_spot * inv_s0) : 0.0;
                dp_d1 = itm ? (kSign * g_spot * (st.st_d1[i] * inv_steps)) : 0.0;
                dp_d2 = itm ? (kSign * g_spot * geom_d2) : 0.0;

                const double del = disc * dp_d0;
                const double z_g = (log_g - mean_log_shift) * inv_sig_eff;
                gam = del * (z_g - sigma_eff) * inv_s0_sig_eff;
                v_tm = disc_tm * vanilla_payoff<Type>(e_tm[i], strike);
                v_tp = disc_tp * vanilla_payoff<Type>(e_tp[i], strike);
            } else if constexpr (Kind == SmoothKind::ArithmeticAsian) {
                const double avg = st.st_val[i] * inv_steps;
                const bool itm = (Type == OptionType::Call) ? (avg > strike) : (strike > avg);
                pay = itm ? (kSign * (avg - strike)) : 0.0;
                dp_d0 = itm ? (kSign * avg * inv_s0) : 0.0;
                dp_d1 = itm ? (kSign * st.st_d1[i] * inv_steps) : 0.0;
                dp_d2 = itm ? (kSign * st.st_d2[i] * inv_steps) : 0.0;

                // CRN central diff of pathwise Delta via homogeneity: A(S) = (S/S0) * A(S0).
                const double d_scale = kSign * disc * (avg * inv_s0);
                const bool itm_p = (Type == OptionType::Call)
                    ? (avg * scale_plus > strike) : (avg * scale_plus < strike);
                const bool itm_m = (Type == OptionType::Call)
                    ? (avg * scale_minus > strike) : (avg * scale_minus < strike);
                gam = ((itm_p ? d_scale : 0.0) - (itm_m ? d_scale : 0.0)) * inv_2eps_s0;

                v_tm = disc_tm * vanilla_payoff<Type>(st.tm_st[i] * inv_steps, strike);
                v_tp = disc_tp * vanilla_payoff<Type>(st.tp_st[i] * inv_steps, strike);
            } else if constexpr (Kind == SmoothKind::LookbackFixed) {
                const double ext_spot = e_base[i];
                const bool itm = (Type == OptionType::Call) ? (ext_spot > strike) : (strike > ext_spot);
                pay = itm ? (kSign * (ext_spot - strike)) : 0.0;
                dp_d0 = itm ? (kSign * ext_spot * inv_s0) : 0.0;
                dp_d1 = itm ? (kSign * ext_spot * st.st_d1[i]) : 0.0;
                dp_d2 = itm ? (kSign * ext_spot * st.st_d2[i]) : 0.0;

                const double d_scale = kSign * disc * (ext_spot * inv_s0);
                const bool itm_p = (Type == OptionType::Call)
                    ? (ext_spot * scale_plus > strike) : (ext_spot * scale_plus < strike);
                const bool itm_m = (Type == OptionType::Call)
                    ? (ext_spot * scale_minus > strike) : (ext_spot * scale_minus < strike);
                gam = ((itm_p ? d_scale : 0.0) - (itm_m ? d_scale : 0.0)) * inv_2eps_s0;

                v_tm = disc_tm * vanilla_payoff<Type>(e_tm[i], strike);
                v_tp = disc_tp * vanilla_payoff<Type>(e_tp[i], strike);
            } else { // LookbackFloating
                const double ext_spot = e_base[i];
                const double term_spot = e_base2[i];
                pay = kSign * (term_spot - ext_spot);
                dp_d0 = pay * inv_s0;
                dp_d1 = kSign * (term_spot * st.ls_d1[i] - ext_spot * st.st_d1[i]);
                dp_d2 = kSign * (term_spot * T - ext_spot * st.st_d2[i]);
                gam = 0.0;

                const double tm_pay = kSign * (e_tm[i] - e_tm2[i]);
                const double tp_pay = kSign * (e_tp[i] - e_tp2[i]);
                v_tm = disc_tm * tm_pay;
                v_tp = disc_tp * tp_pay;
            }

            o[0][i] = disc * pay;
            o[1][i] = disc * dp_d0;
            o[2][i] = gam;
            o[3][i] = disc * dp_d1;
            o[4][i] = (v_tm - v_tp) * inv_2h;
            o[5][i] = std::fma(neg_T_disc, pay, disc * dp_d2);
        }
    };

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double o0[6][kStrip];
    alignas(64) double o1[6][kStrip];

    auto run_pair = [&]() noexcept {
        SideState s0_p, s1_p;
        s0_p.init(log_s0);
        s1_p.init(log_s0);

        if constexpr (Antithetic) {
            SideState s0_n, s1_n;
            s0_n.init(log_s0);
            s1_n.init(log_s0);
            for (std::size_t s = 0; s < m; ++s) {
                const double t_cur = static_cast<double>(s + 1) * c.dt;
                rng.next_normals_pair(z0, z1);
                step_side(s0_p, z0, false, t_cur);
                step_side(s1_p, z1, false, t_cur);
                step_side(s0_n, z0, true, t_cur);
                step_side(s1_n, z1, true, t_cur);
            }
            alignas(64) double r0_p[6][kStrip], r0_n[6][kStrip];
            alignas(64) double r1_p[6][kStrip], r1_n[6][kStrip];
            eval_side(s0_p, r0_p);
            eval_side(s0_n, r0_n);
            eval_side(s1_p, r1_p);
            eval_side(s1_n, r1_n);
            for (std::size_t k = 0; k < 6; ++k) {
                for (std::size_t i = 0; i < kStrip; ++i) {
                    o0[k][i] = 0.5 * (r0_p[k][i] + r0_n[k][i]);
                    o1[k][i] = 0.5 * (r1_p[k][i] + r1_n[k][i]);
                }
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                const double t_cur = static_cast<double>(s + 1) * c.dt;
                rng.next_normals_pair(z0, z1);
                step_side(s0_p, z0, false, t_cur);
                step_side(s1_p, z1, false, t_cur);
            }
            eval_side(s0_p, o0);
            eval_side(s1_p, o1);
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        for (std::size_t k = 0; k < 6; ++k) {
            acc[k].add_full_strip(o0[k]);
            acc[k].add_full_strip(o1[k]);
        }
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            for (std::size_t k = 0; k < 6; ++k) acc[k].add_full_strip(o0[k]);
            rem -= kStrip;
            if (rem > 0) {
                for (std::size_t k = 0; k < 6; ++k) acc[k].add_partial(o1[k], rem);
            }
        } else {
            for (std::size_t k = 0; k < 6; ++k) acc[k].add_partial(o0[k], rem);
        }
    }

    std::array<WorkerAccum, 6> res{};
    for (std::size_t k = 0; k < 6; ++k) {
        res[k] = acc[k].finalize();
    }
    return res;
}

// ---------------------------------------------------------------------------
// 5. GBM Barrier CRN Greeks (Delta, Vega, Theta, Rho)
// ---------------------------------------------------------------------------

template <OptionType Type, BarrierType BType, bool Antithetic>
std::array<WorkerAccum, 5>
barrier_greeks_impl(const GbmCoeffs& c,
                    const GbmCoeffs& c_vp,
                    const GbmCoeffs& c_vm,
                    bool vega_forward,
                    double eps_sig,
                    const GbmCoeffs& c_rp,
                    const GbmCoeffs& c_rm,
                    double eps_r,
                    const GbmCoeffs& c_tm,
                    const GbmCoeffs& c_tp,
                    double h_theta,
                    double eps_s0_rel,
                    double strike,
                    double barrier,
                    std::uint64_t seed,
                    std::size_t chunk_id,
                    std::size_t chunk_obs) noexcept {
    constexpr bool kIsUp = (BType == BarrierType::UpOut || BType == BarrierType::UpIn);
    constexpr bool kIsKnockOut = (BType == BarrierType::UpOut || BType == BarrierType::DownOut);

    constexpr std::uint64_t kBit0  = 1ULL << 0;
    constexpr std::uint64_t kBitSp = 1ULL << 1;
    constexpr std::uint64_t kBitSm = 1ULL << 2;
    constexpr std::uint64_t kBitVp = 1ULL << 3;
    constexpr std::uint64_t kBitVm = 1ULL << 4;
    constexpr std::uint64_t kBitRp = 1ULL << 5;
    constexpr std::uint64_t kBitRm = 1ULL << 6;
    constexpr std::uint64_t kBitTm = 1ULL << 7;
    constexpr std::uint64_t kBitTp = 1ULL << 8;

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    std::array<ChunkAccum, 5> acc{};

    const std::size_t m = c.steps;
    const double log_s0 = c.log_s0;
    const double log_b = std::log(barrier);

    // Asymmetric log shifts keep S_plus - S_minus == 2 * eps_s0_rel * S0 exact.
    const double log_b_sp = log_b - std::log(1.0 + eps_s0_rel);
    const double log_b_sm = log_b - std::log(1.0 - eps_s0_rel);
    const double scale_sp = 1.0 + eps_s0_rel;
    const double scale_sm = 1.0 - eps_s0_rel;

    const double inv_2eps_s0 = 0.5 / (eps_s0_rel * c.params.s0);
    const double inv_vega_denom = vega_forward ? (1.0 / eps_sig) : (0.5 / eps_sig);
    const double inv_2eps_r = 0.5 / eps_r;
    const double inv_2h = 0.5 / h_theta;

    const double disc = c.disc;
    const double disc_rp = c_rp.disc;
    const double disc_rm = c_rm.disc;
    const double disc_tm = c_tm.disc;
    const double disc_tp = c_tp.disc;

    struct BarrierStripState {
        alignas(64) double ls_0[kStrip];
        alignas(64) double ls_vp[kStrip];
        alignas(64) double ls_vm[kStrip];
        alignas(64) double ls_rp[kStrip];
        alignas(64) double ls_rm[kStrip];
        alignas(64) double ls_tm[kStrip];
        alignas(64) double ls_tp[kStrip];
        alignas(64) std::uint64_t knocked[kStrip];

        void init(double ls0) noexcept {
            fill_const(ls_0, ls0);
            fill_const(ls_vp, ls0);
            fill_const(ls_vm, ls0);
            fill_const(ls_rp, ls0);
            fill_const(ls_rm, ls0);
            fill_const(ls_tm, ls0);
            fill_const(ls_tp, ls0);
            fill_u64(knocked, 0ULL);
        }
    };

    auto hit_cond = [](double ls, double lb) noexcept -> bool {
        if constexpr (kIsUp) {
            return ls >= lb;
        } else {
            return ls <= lb;
        }
    };

    auto eval_bar = [&](double spot, std::uint64_t kb, std::uint64_t bit) noexcept -> double {
        const double raw = vanilla_payoff<Type>(spot, strike);
        const bool is_knocked = ((kb & bit) != 0ULL);
        if constexpr (kIsKnockOut) {
            return is_knocked ? 0.0 : raw;
        } else {
            return is_knocked ? raw : 0.0;
        }
    };

    auto step_state = [&](BarrierStripState& st,
                          const double* PRICER_RESTRICT z,
                          bool negate_z) noexcept {
        const double sgn = negate_z ? -1.0 : 1.0;
        const double v0  = sgn * c.vol_sqrt_dt;
        const double vvp = sgn * c_vp.vol_sqrt_dt;
        const double vvm = sgn * c_vm.vol_sqrt_dt;
        const double vrp = sgn * c_rp.vol_sqrt_dt;
        const double vrm = sgn * c_rm.vol_sqrt_dt;
        const double vtm = sgn * c_tm.vol_sqrt_dt;
        const double vtp = sgn * c_tp.vol_sqrt_dt;

        for (std::size_t i = 0; i < kStrip; ++i) {
            const double zi = z[i];
            std::uint64_t kb = st.knocked[i];

            const double l0 = std::fma(v0, zi, st.ls_0[i] + c.drift_dt);
            st.ls_0[i] = l0;
            kb |= hit_cond(l0, log_b) ? kBit0 : 0ULL;
            kb |= hit_cond(l0, log_b_sp) ? kBitSp : 0ULL;
            kb |= hit_cond(l0, log_b_sm) ? kBitSm : 0ULL;

            const double lvp = std::fma(vvp, zi, st.ls_vp[i] + c_vp.drift_dt);
            st.ls_vp[i] = lvp;
            kb |= hit_cond(lvp, log_b) ? kBitVp : 0ULL;

            if (!vega_forward) {
                const double lvm = std::fma(vvm, zi, st.ls_vm[i] + c_vm.drift_dt);
                st.ls_vm[i] = lvm;
                kb |= hit_cond(lvm, log_b) ? kBitVm : 0ULL;
            }

            const double lrp = std::fma(vrp, zi, st.ls_rp[i] + c_rp.drift_dt);
            st.ls_rp[i] = lrp;
            kb |= hit_cond(lrp, log_b) ? kBitRp : 0ULL;

            const double lrm = std::fma(vrm, zi, st.ls_rm[i] + c_rm.drift_dt);
            st.ls_rm[i] = lrm;
            kb |= hit_cond(lrm, log_b) ? kBitRm : 0ULL;

            const double ltm = std::fma(vtm, zi, st.ls_tm[i] + c_tm.drift_dt);
            st.ls_tm[i] = ltm;
            kb |= hit_cond(ltm, log_b) ? kBitTm : 0ULL;

            const double ltp = std::fma(vtp, zi, st.ls_tp[i] + c_tp.drift_dt);
            st.ls_tp[i] = ltp;
            kb |= hit_cond(ltp, log_b) ? kBitTp : 0ULL;

            st.knocked[i] = kb;
        }
    };

    auto eval_state = [&](const BarrierStripState& st, double (&o)[5][kStrip]) noexcept {
        alignas(64) double s_0[kStrip];
        alignas(64) double s_vp[kStrip];
        alignas(64) double s_vm[kStrip];
        alignas(64) double s_rp[kStrip];
        alignas(64) double s_rm[kStrip];
        alignas(64) double s_tm[kStrip];
        alignas(64) double s_tp[kStrip];

        fast_exp_strip<kStrip>(st.ls_0, s_0);
        fast_exp_strip<kStrip>(st.ls_vp, s_vp);
        if (!vega_forward) {
            fast_exp_strip<kStrip>(st.ls_vm, s_vm);
        }
        fast_exp_strip<kStrip>(st.ls_rp, s_rp);
        fast_exp_strip<kStrip>(st.ls_rm, s_rm);
        fast_exp_strip<kStrip>(st.ls_tm, s_tm);
        fast_exp_strip<kStrip>(st.ls_tp, s_tp);

        for (std::size_t i = 0; i < kStrip; ++i) {
            const std::uint64_t kb = st.knocked[i];
            const double st_0 = s_0[i];
            const double p_0 = disc * eval_bar(st_0, kb, kBit0);
            const double p_sp = disc * eval_bar(st_0 * scale_sp, kb, kBitSp);
            const double p_sm = disc * eval_bar(st_0 * scale_sm, kb, kBitSm);

            const double p_vp = disc * eval_bar(s_vp[i], kb, kBitVp);
            const double p_vm = vega_forward
                ? p_0
                : (disc * eval_bar(s_vm[i], kb, kBitVm));

            const double p_rp = disc_rp * eval_bar(s_rp[i], kb, kBitRp);
            const double p_rm = disc_rm * eval_bar(s_rm[i], kb, kBitRm);

            const double p_tm = disc_tm * eval_bar(s_tm[i], kb, kBitTm);
            const double p_tp = disc_tp * eval_bar(s_tp[i], kb, kBitTp);

            o[0][i] = p_0;
            o[1][i] = (p_sp - p_sm) * inv_2eps_s0;
            o[2][i] = (p_vp - p_vm) * inv_vega_denom;
            o[3][i] = (p_tm - p_tp) * inv_2h;
            o[4][i] = (p_rp - p_rm) * inv_2eps_r;
        }
    };

    alignas(64) double z0[kStrip], z1[kStrip];
    alignas(64) double o0[5][kStrip];
    alignas(64) double o1[5][kStrip];

    auto run_pair = [&]() noexcept {
        BarrierStripState l0_p, l1_p;
        l0_p.init(log_s0);
        l1_p.init(log_s0);

        if constexpr (Antithetic) {
            BarrierStripState l0_n, l1_n;
            l0_n.init(log_s0);
            l1_n.init(log_s0);
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                step_state(l0_p, z0, false);
                step_state(l1_p, z1, false);
                step_state(l0_n, z0, true);
                step_state(l1_n, z1, true);
            }
            alignas(64) double r0_p[5][kStrip], r0_n[5][kStrip];
            alignas(64) double r1_p[5][kStrip], r1_n[5][kStrip];
            eval_state(l0_p, r0_p);
            eval_state(l0_n, r0_n);
            eval_state(l1_p, r1_p);
            eval_state(l1_n, r1_n);
            for (std::size_t k = 0; k < 5; ++k) {
                for (std::size_t i = 0; i < kStrip; ++i) {
                    o0[k][i] = 0.5 * (r0_p[k][i] + r0_n[k][i]);
                    o1[k][i] = 0.5 * (r1_p[k][i] + r1_n[k][i]);
                }
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                step_state(l0_p, z0, false);
                step_state(l1_p, z1, false);
            }
            eval_state(l0_p, o0);
            eval_state(l1_p, o1);
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= 2 * kStrip) {
        run_pair();
        for (std::size_t k = 0; k < 5; ++k) {
            acc[k].add_full_strip(o0[k]);
            acc[k].add_full_strip(o1[k]);
        }
        rem -= 2 * kStrip;
    }
    if (rem > 0) {
        run_pair();
        if (rem >= kStrip) {
            for (std::size_t k = 0; k < 5; ++k) acc[k].add_full_strip(o0[k]);
            rem -= kStrip;
            if (rem > 0) {
                for (std::size_t k = 0; k < 5; ++k) acc[k].add_partial(o1[k], rem);
            }
        } else {
            for (std::size_t k = 0; k < 5; ++k) acc[k].add_partial(o0[k], rem);
        }
    }

    std::array<WorkerAccum, 5> res{};
    for (std::size_t k = 0; k < 5; ++k) {
        res[k] = acc[k].finalize();
    }
    return res;
}

template <bool Antithetic>
WorkerAccum dispatch_gbm_multistep(const GbmCoeffs& c,
                                   const PayoffSpec& spec,
                                   std::uint64_t seed,
                                   std::size_t chunk_id,
                                   std::size_t chunk_obs) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? gbm_multistep_euro_impl<OptionType::Call, Antithetic>(c, p->strike, seed, chunk_id, chunk_obs)
            : gbm_multistep_euro_impl<OptionType::Put, Antithetic>(c, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? gbm_multistep_geom_asian_impl<OptionType::Call, Antithetic>(c, p->strike, seed, chunk_id, chunk_obs)
            : gbm_multistep_geom_asian_impl<OptionType::Put, Antithetic>(c, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? gbm_multistep_arith_asian_impl<OptionType::Call, Antithetic>(c, p->strike, seed, chunk_id, chunk_obs)
            : gbm_multistep_arith_asian_impl<OptionType::Put, Antithetic>(c, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<BarrierSpec>(&spec)) {
        auto run_b = [&]<OptionType OT>() noexcept -> WorkerAccum {
            switch (p->barrier_type) {
                case BarrierType::UpOut:
                    return gbm_multistep_barrier_impl<OT, BarrierType::UpOut, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
                case BarrierType::DownOut:
                    return gbm_multistep_barrier_impl<OT, BarrierType::DownOut, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
                case BarrierType::UpIn:
                    return gbm_multistep_barrier_impl<OT, BarrierType::UpIn, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
                case BarrierType::DownIn:
                    return gbm_multistep_barrier_impl<OT, BarrierType::DownIn, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
            }
            return WorkerAccum{};
        };
        return (p->type == OptionType::Call)
            ? run_b.template operator()<OptionType::Call>()
            : run_b.template operator()<OptionType::Put>();
    }
    if (const auto* p = std::get_if<LookbackSpec>(&spec)) {
        auto run_lb = [&]<OptionType OT>() noexcept -> WorkerAccum {
            return (p->style == LookbackStyle::FixedStrike)
                ? gbm_multistep_lookback_impl<OT, LookbackStyle::FixedStrike, Antithetic>(
                      c, p->strike, seed, chunk_id, chunk_obs)
                : gbm_multistep_lookback_impl<OT, LookbackStyle::FloatingStrike, Antithetic>(
                      c, p->strike, seed, chunk_id, chunk_obs);
        };
        return (p->type == OptionType::Call)
            ? run_lb.template operator()<OptionType::Call>()
            : run_lb.template operator()<OptionType::Put>();
    }
    return WorkerAccum{};
}

template <bool Antithetic>
std::array<WorkerAccum, 6>
dispatch_gbm_multistep_greeks(const GbmCoeffs& c,
                              const GbmCoeffs& c_tm,
                              const GbmCoeffs& c_tp,
                              double h_theta,
                              double eps_s0_rel,
                              const SmoothPayoffSpec& spec,
                              std::uint64_t seed,
                              std::size_t chunk_id,
                              std::size_t chunk_obs) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? gbm_multistep_greeks_impl<SmoothKind::European, OptionType::Call, Antithetic>(
                  c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs)
            : gbm_multistep_greeks_impl<SmoothKind::European, OptionType::Put, Antithetic>(
                  c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? gbm_multistep_greeks_impl<SmoothKind::GeometricAsian, OptionType::Call, Antithetic>(
                  c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs)
            : gbm_multistep_greeks_impl<SmoothKind::GeometricAsian, OptionType::Put, Antithetic>(
                  c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? gbm_multistep_greeks_impl<SmoothKind::ArithmeticAsian, OptionType::Call, Antithetic>(
                  c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs)
            : gbm_multistep_greeks_impl<SmoothKind::ArithmeticAsian, OptionType::Put, Antithetic>(
                  c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<LookbackSpec>(&spec)) {
        auto run_lb = [&]<OptionType OT>() noexcept -> std::array<WorkerAccum, 6> {
            return (p->style == LookbackStyle::FixedStrike)
                ? gbm_multistep_greeks_impl<SmoothKind::LookbackFixed, OT, Antithetic>(
                      c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs)
                : gbm_multistep_greeks_impl<SmoothKind::LookbackFloating, OT, Antithetic>(
                      c, c_tm, c_tp, h_theta, eps_s0_rel, p->strike, seed, chunk_id, chunk_obs);
        };
        return (p->type == OptionType::Call)
            ? run_lb.template operator()<OptionType::Call>()
            : run_lb.template operator()<OptionType::Put>();
    }
    return {};
}

template <bool Antithetic>
std::array<WorkerAccum, 5>
dispatch_barrier_greeks(const GbmCoeffs& c,
                        const GbmCoeffs& c_vp,
                        const GbmCoeffs& c_vm,
                        bool vega_forward,
                        double eps_sig,
                        const GbmCoeffs& c_rp,
                        const GbmCoeffs& c_rm,
                        double eps_r,
                        const GbmCoeffs& c_tm,
                        const GbmCoeffs& c_tp,
                        double h_theta,
                        double eps_s0_rel,
                        const BarrierSpec& spec,
                        std::uint64_t seed,
                        std::size_t chunk_id,
                        std::size_t chunk_obs) noexcept {
    auto run_b = [&]<OptionType OT>() noexcept -> std::array<WorkerAccum, 5> {
        switch (spec.barrier_type) {
            case BarrierType::UpOut:
                return barrier_greeks_impl<OT, BarrierType::UpOut, Antithetic>(
                    c, c_vp, c_vm, vega_forward, eps_sig, c_rp, c_rm, eps_r,
                    c_tm, c_tp, h_theta, eps_s0_rel, spec.strike, spec.barrier,
                    seed, chunk_id, chunk_obs);
            case BarrierType::DownOut:
                return barrier_greeks_impl<OT, BarrierType::DownOut, Antithetic>(
                    c, c_vp, c_vm, vega_forward, eps_sig, c_rp, c_rm, eps_r,
                    c_tm, c_tp, h_theta, eps_s0_rel, spec.strike, spec.barrier,
                    seed, chunk_id, chunk_obs);
            case BarrierType::UpIn:
                return barrier_greeks_impl<OT, BarrierType::UpIn, Antithetic>(
                    c, c_vp, c_vm, vega_forward, eps_sig, c_rp, c_rm, eps_r,
                    c_tm, c_tp, h_theta, eps_s0_rel, spec.strike, spec.barrier,
                    seed, chunk_id, chunk_obs);
            case BarrierType::DownIn:
                return barrier_greeks_impl<OT, BarrierType::DownIn, Antithetic>(
                    c, c_vp, c_vm, vega_forward, eps_sig, c_rp, c_rm, eps_r,
                    c_tm, c_tp, h_theta, eps_s0_rel, spec.strike, spec.barrier,
                    seed, chunk_id, chunk_obs);
        }
        return {};
    };
    return (spec.type == OptionType::Call)
        ? run_b.template operator()<OptionType::Call>()
        : run_b.template operator()<OptionType::Put>();
}

} // namespace

WorkerAccum run_gbm_euro_1step_chunk(const GbmCoeffs& c,
                                     const EuropeanSpec& spec,
                                     SamplingMode mode,
                                     std::uint64_t seed,
                                     std::size_t chunk_id,
                                     std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return (spec.type == OptionType::Call)
            ? gbm_euro_1step_impl<OptionType::Call, true>(c, spec.strike, seed, chunk_id, chunk_obs)
            : gbm_euro_1step_impl<OptionType::Put, true>(c, spec.strike, seed, chunk_id, chunk_obs);
    }
    return (spec.type == OptionType::Call)
        ? gbm_euro_1step_impl<OptionType::Call, false>(c, spec.strike, seed, chunk_id, chunk_obs)
        : gbm_euro_1step_impl<OptionType::Put, false>(c, spec.strike, seed, chunk_id, chunk_obs);
}

WorkerAccum run_gbm_multistep_chunk(const GbmCoeffs& c,
                                    const PayoffSpec& spec,
                                    SamplingMode mode,
                                    std::uint64_t seed,
                                    std::size_t chunk_id,
                                    std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return dispatch_gbm_multistep<true>(c, spec, seed, chunk_id, chunk_obs);
    }
    return dispatch_gbm_multistep<false>(c, spec, seed, chunk_id, chunk_obs);
}

std::array<WorkerAccum, 6>
run_gbm_euro_1step_greeks_chunk(const GbmCoeffs& c,
                                const GbmCoeffs& c_tm,
                                const GbmCoeffs& c_tp,
                                double h_theta,
                                const EuropeanSpec& spec,
                                SamplingMode mode,
                                std::uint64_t seed,
                                std::size_t chunk_id,
                                std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return (spec.type == OptionType::Call)
            ? gbm_euro_1step_greeks_impl<OptionType::Call, true>(
                  c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs)
            : gbm_euro_1step_greeks_impl<OptionType::Put, true>(
                  c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
    }
    return (spec.type == OptionType::Call)
        ? gbm_euro_1step_greeks_impl<OptionType::Call, false>(
              c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs)
        : gbm_euro_1step_greeks_impl<OptionType::Put, false>(
              c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
}

std::array<WorkerAccum, 6>
run_gbm_multistep_greeks_chunk(const GbmCoeffs& c,
                               const GbmCoeffs& c_tm,
                               const GbmCoeffs& c_tp,
                               double h_theta,
                               double eps_s0_rel,
                               const SmoothPayoffSpec& spec,
                               SamplingMode mode,
                               std::uint64_t seed,
                               std::size_t chunk_id,
                               std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return dispatch_gbm_multistep_greeks<true>(
            c, c_tm, c_tp, h_theta, eps_s0_rel, spec, seed, chunk_id, chunk_obs);
    }
    return dispatch_gbm_multistep_greeks<false>(
        c, c_tm, c_tp, h_theta, eps_s0_rel, spec, seed, chunk_id, chunk_obs);
}

std::array<WorkerAccum, 5>
run_barrier_greeks_chunk(const GbmCoeffs& c,
                         const GbmCoeffs& c_vp,
                         const GbmCoeffs& c_vm,
                         bool vega_forward,
                         double eps_sig,
                         const GbmCoeffs& c_rp,
                         const GbmCoeffs& c_rm,
                         double eps_r,
                         const GbmCoeffs& c_tm,
                         const GbmCoeffs& c_tp,
                         double h_theta,
                         double eps_s0_rel,
                         const BarrierSpec& spec,
                         SamplingMode mode,
                         std::uint64_t seed,
                         std::size_t chunk_id,
                         std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return dispatch_barrier_greeks<true>(
            c, c_vp, c_vm, vega_forward, eps_sig, c_rp, c_rm, eps_r,
            c_tm, c_tp, h_theta, eps_s0_rel, spec, seed, chunk_id, chunk_obs);
    }
    return dispatch_barrier_greeks<false>(
        c, c_vp, c_vm, vega_forward, eps_sig, c_rp, c_rm, eps_r,
        c_tm, c_tp, h_theta, eps_s0_rel, spec, seed, chunk_id, chunk_obs);
}

} // namespace pricer::mc

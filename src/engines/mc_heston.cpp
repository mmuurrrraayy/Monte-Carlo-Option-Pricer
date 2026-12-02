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

// Full Truncation Euler (Lord, Koekkoek & Van Dijk 2010):
// v_pos = max(v, 0) in drift/diffusion, raw v in variance update.
inline void heston_step_strip(double* PRICER_RESTRICT log_s,
                              double* PRICER_RESTRICT v,
                              const double* PRICER_RESTRICT z1,
                              const double* PRICER_RESTRICT z2,
                              const HestonCoeffs& c) noexcept {
    const double rho = c.params.rho;
    const double sqrt_1_m_rho2 = c.sqrt_1_m_rho2;
    const double half_dt = c.half_dt;
    const double rq_dt = c.rq_dt;
    const double sqrt_dt = c.sqrt_dt;
    const double xi_sqrt_dt = c.xi_sqrt_dt;
    const double kappa_dt = c.kappa_dt;
    const double theta = c.params.theta;

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double vi = v[i];
        const double v_pos = (vi < 0.0) ? 0.0 : vi;
        const double sqrt_v = std::sqrt(v_pos);
        const double zv = std::fma(rho, z1[i], sqrt_1_m_rho2 * z2[i]);
        const double drift = std::fma(-half_dt, v_pos, rq_dt);
        log_s[i] = std::fma(sqrt_v * sqrt_dt, z1[i], log_s[i] + drift);
        v[i] = std::fma(xi_sqrt_dt * sqrt_v, zv, std::fma(kappa_dt, theta - v_pos, vi));
    }
}

inline void heston_step_strip_neg(double* PRICER_RESTRICT log_s,
                                  double* PRICER_RESTRICT v,
                                  const double* PRICER_RESTRICT z1,
                                  const double* PRICER_RESTRICT z2,
                                  const HestonCoeffs& c) noexcept {
    const double rho = c.params.rho;
    const double sqrt_1_m_rho2 = c.sqrt_1_m_rho2;
    const double half_dt = c.half_dt;
    const double rq_dt = c.rq_dt;
    const double sqrt_dt = c.sqrt_dt;
    const double xi_sqrt_dt = c.xi_sqrt_dt;
    const double kappa_dt = c.kappa_dt;
    const double theta = c.params.theta;

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double vi = v[i];
        const double v_pos = (vi < 0.0) ? 0.0 : vi;
        const double sqrt_v = std::sqrt(v_pos);
        const double nz1 = -z1[i];
        const double nz2 = -z2[i];
        const double zv = std::fma(rho, nz1, sqrt_1_m_rho2 * nz2);
        const double drift = std::fma(-half_dt, v_pos, rq_dt);
        log_s[i] = std::fma(sqrt_v * sqrt_dt, nz1, log_s[i] + drift);
        v[i] = std::fma(xi_sqrt_dt * sqrt_v, zv, std::fma(kappa_dt, theta - v_pos, vi));
    }
}

// ---------------------------------------------------------------------------
// 1. Multi-step Heston Pricing (All 5 Payoffs)
// ---------------------------------------------------------------------------

enum class HestonPayoffKind : std::uint8_t {
    European,
    GeometricAsian,
    ArithmeticAsian,
    BarrierUpOut,
    BarrierDownOut,
    BarrierUpIn,
    BarrierDownIn,
    LookbackFixed,
    LookbackFloating,
};

template <HestonPayoffKind Kind, OptionType Type, bool Antithetic>
WorkerAccum heston_price_impl(const HestonCoeffs& c,
                              double strike,
                              double barrier,
                              std::uint64_t seed,
                              std::size_t chunk_id,
                              std::size_t chunk_obs) noexcept {
    constexpr bool kIsBarrier =
        Kind == HestonPayoffKind::BarrierUpOut || Kind == HestonPayoffKind::BarrierDownOut ||
        Kind == HestonPayoffKind::BarrierUpIn  || Kind == HestonPayoffKind::BarrierDownIn;
    [[maybe_unused]] constexpr bool kIsUp =
        Kind == HestonPayoffKind::BarrierUpOut || Kind == HestonPayoffKind::BarrierUpIn;
    [[maybe_unused]] constexpr bool kIsKnockOut =
        Kind == HestonPayoffKind::BarrierUpOut || Kind == HestonPayoffKind::BarrierDownOut;
    constexpr bool kIsLookback =
        Kind == HestonPayoffKind::LookbackFixed || Kind == HestonPayoffKind::LookbackFloating;
    [[maybe_unused]] constexpr bool kTracksMax =
        (Kind == HestonPayoffKind::LookbackFixed && Type == OptionType::Call) ||
        (Kind == HestonPayoffKind::LookbackFloating && Type == OptionType::Put);

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    ChunkAccum accum;

    const std::size_t m = c.steps;
    const double inv_steps = 1.0 / static_cast<double>(m);
    const double log_s0 = c.log_s0;
    const double v0 = c.params.v0;
    const double log_b = kIsBarrier ? std::log(barrier) : 0.0;
    const double disc = c.disc;
    const double half_disc = 0.5 * disc;

    alignas(64) double z1[kStrip], z2[kStrip];
    alignas(64) double ls_p[kStrip], v_p[kStrip], st_p[kStrip];
    alignas(64) double ls_n[kStrip], v_n[kStrip], st_n[kStrip];
    alignas(64) std::uint64_t kn_p[kStrip], kn_n[kStrip];
    alignas(64) double out[kStrip];

    auto update_state = [&](const double* PRICER_RESTRICT ls,
                            double* PRICER_RESTRICT st,
                            std::uint64_t* PRICER_RESTRICT kn) noexcept {
        if constexpr (Kind == HestonPayoffKind::GeometricAsian) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                st[i] += ls[i];
            }
        } else if constexpr (Kind == HestonPayoffKind::ArithmeticAsian) {
            alignas(64) double s_tmp[kStrip];
            fast_exp_strip<kStrip>(ls, s_tmp);
            for (std::size_t i = 0; i < kStrip; ++i) {
                st[i] += s_tmp[i];
            }
        } else if constexpr (kIsBarrier) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                if constexpr (kIsUp) {
                    kn[i] |= (ls[i] >= log_b) ? 1ULL : 0ULL;
                } else {
                    kn[i] |= (ls[i] <= log_b) ? 1ULL : 0ULL;
                }
            }
        } else if constexpr (kIsLookback) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                if constexpr (kTracksMax) {
                    st[i] = (ls[i] > st[i]) ? ls[i] : st[i];
                } else {
                    st[i] = (ls[i] < st[i]) ? ls[i] : st[i];
                }
            }
        }
    };

    auto eval_strip = [&](const double* PRICER_RESTRICT ls,
                          const double* PRICER_RESTRICT st,
                          const std::uint64_t* PRICER_RESTRICT kn,
                          double* PRICER_RESTRICT pay_out) noexcept {
        alignas(64) double s0[kStrip];
        alignas(64) double s1[kStrip];
        if constexpr (Kind == HestonPayoffKind::European) {
            fast_exp_strip<kStrip>(ls, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                pay_out[i] = vanilla_payoff<Type>(s0[i], strike);
            }
        } else if constexpr (Kind == HestonPayoffKind::GeometricAsian) {
            fast_exp_scaled_strip<kStrip>(st, inv_steps, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                pay_out[i] = vanilla_payoff<Type>(s0[i], strike);
            }
        } else if constexpr (Kind == HestonPayoffKind::ArithmeticAsian) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                pay_out[i] = vanilla_payoff<Type>(st[i] * inv_steps, strike);
            }
        } else if constexpr (kIsBarrier) {
            fast_exp_strip<kStrip>(ls, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double raw = vanilla_payoff<Type>(s0[i], strike);
                if constexpr (kIsKnockOut) {
                    pay_out[i] = (kn[i] != 0ULL) ? 0.0 : raw;
                } else {
                    pay_out[i] = (kn[i] != 0ULL) ? raw : 0.0;
                }
            }
        } else if constexpr (Kind == HestonPayoffKind::LookbackFixed) {
            fast_exp_strip<kStrip>(st, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                pay_out[i] = vanilla_payoff<Type>(s0[i], strike);
            }
        } else {
            fast_exp_strip<kStrip>(ls, s0);
            fast_exp_strip<kStrip>(st, s1);
            for (std::size_t i = 0; i < kStrip; ++i) {
                pay_out[i] = (Type == OptionType::Call) ? (s0[i] - s1[i]) : (s1[i] - s0[i]);
            }
        }
    };

    auto run_strip = [&]() noexcept {
        fill_const(ls_p, log_s0);
        fill_const(v_p, v0);
        if constexpr (kIsLookback) {
            fill_const(st_p, log_s0);
        } else if constexpr (Kind == HestonPayoffKind::GeometricAsian ||
                             Kind == HestonPayoffKind::ArithmeticAsian) {
            fill_const(st_p, 0.0);
        } else if constexpr (kIsBarrier) {
            fill_u64(kn_p, 0ULL);
        }

        if constexpr (Antithetic) {
            fill_const(ls_n, log_s0);
            fill_const(v_n, v0);
            if constexpr (kIsLookback) {
                fill_const(st_n, log_s0);
            } else if constexpr (Kind == HestonPayoffKind::GeometricAsian ||
                                 Kind == HestonPayoffKind::ArithmeticAsian) {
                fill_const(st_n, 0.0);
            } else if constexpr (kIsBarrier) {
                fill_u64(kn_n, 0ULL);
            }

            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z1, z2);
                heston_step_strip(ls_p, v_p, z1, z2, c);
                heston_step_strip_neg(ls_n, v_n, z1, z2, c);
                if constexpr (Kind != HestonPayoffKind::European) {
                    update_state(ls_p, st_p, kn_p);
                    update_state(ls_n, st_n, kn_n);
                }
            }
            alignas(64) double pay_p[kStrip];
            alignas(64) double pay_n[kStrip];
            eval_strip(ls_p, st_p, kn_p, pay_p);
            eval_strip(ls_n, st_n, kn_n, pay_n);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out[i] = half_disc * (pay_p[i] + pay_n[i]);
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z1, z2);
                heston_step_strip(ls_p, v_p, z1, z2, c);
                if constexpr (Kind != HestonPayoffKind::European) {
                    update_state(ls_p, st_p, kn_p);
                }
            }
            alignas(64) double pay_p[kStrip];
            eval_strip(ls_p, st_p, kn_p, pay_p);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out[i] = disc * pay_p[i];
            }
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= kStrip) {
        run_strip();
        accum.add_full_strip(out);
        rem -= kStrip;
    }
    if (rem > 0) {
        run_strip();
        accum.add_partial(out, rem);
    }
    return accum.finalize();
}

// ---------------------------------------------------------------------------
// 2. Heston Sensitivities (Pathwise Delta + CRN d_v0, d_long_run_var, Theta, Rho)
// ---------------------------------------------------------------------------

enum class HestonSmoothKind : std::uint8_t {
    European,
    GeometricAsian,
    ArithmeticAsian,
    LookbackFixed,
    LookbackFloating,
};

template <HestonSmoothKind Kind, OptionType Type, bool Antithetic>
std::array<WorkerAccum, 6>
heston_greeks_impl(const HestonCoeffs& c,
                   const HestonCoeffs& c_v0p,
                   const HestonCoeffs& c_v0m,
                   bool v0_forward,
                   double eps_v0,
                   const HestonCoeffs& c_lrvp,
                   const HestonCoeffs& c_lrvm,
                   double eps_lrv,
                   const HestonCoeffs& c_rp,
                   const HestonCoeffs& c_rm,
                   double eps_r,
                   const HestonCoeffs& c_tm,
                   const HestonCoeffs& c_tp,
                   double h_theta,
                   double strike,
                   std::uint64_t seed,
                   std::size_t chunk_id,
                   std::size_t chunk_obs) noexcept {
    constexpr bool kIsLookback =
        Kind == HestonSmoothKind::LookbackFixed || Kind == HestonSmoothKind::LookbackFloating;
    [[maybe_unused]] constexpr bool kTracksMax =
        (Kind == HestonSmoothKind::LookbackFixed && Type == OptionType::Call) ||
        (Kind == HestonSmoothKind::LookbackFloating && Type == OptionType::Put);
    constexpr double kSign = (Type == OptionType::Call) ? 1.0 : -1.0;

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    std::array<ChunkAccum, 6> acc{};

    const std::size_t m = c.steps;
    const double inv_steps = 1.0 / static_cast<double>(m);
    const double log_s0 = c.log_s0;
    const double inv_s0 = c.inv_s0;
    const double v0 = c.params.v0;
    const double v0_p = c_v0p.params.v0;
    const double v0_m = c_v0m.params.v0;

    const double disc = c.disc;
    const double disc_rp = c_rp.disc;
    const double disc_rm = c_rm.disc;
    const double disc_tm = c_tm.disc;
    const double disc_tp = c_tp.disc;

    const double inv_v0_denom = v0_forward ? (1.0 / eps_v0) : (0.5 / eps_v0);
    const double inv_2eps_lrv = 0.5 / eps_lrv;
    const double inv_2eps_r = 0.5 / eps_r;
    const double inv_2h = 0.5 / h_theta;

    auto update_st = [](const double* PRICER_RESTRICT ls, double* PRICER_RESTRICT st) noexcept {
        if constexpr (Kind == HestonSmoothKind::GeometricAsian) {
            for (std::size_t i = 0; i < kStrip; ++i) st[i] += ls[i];
        } else if constexpr (Kind == HestonSmoothKind::ArithmeticAsian) {
            alignas(64) double s_tmp[kStrip];
            fast_exp_strip<kStrip>(ls, s_tmp);
            for (std::size_t i = 0; i < kStrip; ++i) st[i] += s_tmp[i];
        } else if constexpr (kIsLookback) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                if constexpr (kTracksMax) {
                    st[i] = (ls[i] > st[i]) ? ls[i] : st[i];
                } else {
                    st[i] = (ls[i] < st[i]) ? ls[i] : st[i];
                }
            }
        }
    };

    auto eval_payoff_strip = [&](const double* PRICER_RESTRICT ls,
                                 const double* PRICER_RESTRICT st,
                                 double d_scale,
                                 double* PRICER_RESTRICT out_pv) noexcept {
        alignas(64) double s0[kStrip];
        alignas(64) double s1[kStrip];
        if constexpr (Kind == HestonSmoothKind::European) {
            fast_exp_strip<kStrip>(ls, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out_pv[i] = d_scale * vanilla_payoff<Type>(s0[i], strike);
            }
        } else if constexpr (Kind == HestonSmoothKind::GeometricAsian) {
            fast_exp_scaled_strip<kStrip>(st, inv_steps, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out_pv[i] = d_scale * vanilla_payoff<Type>(s0[i], strike);
            }
        } else if constexpr (Kind == HestonSmoothKind::ArithmeticAsian) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                out_pv[i] = d_scale * vanilla_payoff<Type>(st[i] * inv_steps, strike);
            }
        } else if constexpr (Kind == HestonSmoothKind::LookbackFixed) {
            fast_exp_strip<kStrip>(st, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out_pv[i] = d_scale * vanilla_payoff<Type>(s0[i], strike);
            }
        } else {
            fast_exp_strip<kStrip>(ls, s0);
            fast_exp_strip<kStrip>(st, s1);
            for (std::size_t i = 0; i < kStrip; ++i) {
                out_pv[i] = d_scale * (kSign * (s0[i] - s1[i]));
            }
        }
    };

    auto eval_base_strip = [&](const double* PRICER_RESTRICT ls,
                               const double* PRICER_RESTRICT st,
                               double* PRICER_RESTRICT val_out,
                               double* PRICER_RESTRICT del_out) noexcept {
        alignas(64) double s0[kStrip];
        alignas(64) double s1[kStrip];
        if constexpr (Kind == HestonSmoothKind::European) {
            fast_exp_strip<kStrip>(ls, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double spot = s0[i];
                const bool itm = (Type == OptionType::Call) ? (spot > strike) : (strike > spot);
                val_out[i] = disc * (itm ? (kSign * (spot - strike)) : 0.0);
                del_out[i] = disc * (itm ? (kSign * spot * inv_s0) : 0.0);
            }
        } else if constexpr (Kind == HestonSmoothKind::GeometricAsian) {
            fast_exp_scaled_strip<kStrip>(st, inv_steps, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double spot = s0[i];
                const bool itm = (Type == OptionType::Call) ? (spot > strike) : (strike > spot);
                val_out[i] = disc * (itm ? (kSign * (spot - strike)) : 0.0);
                del_out[i] = disc * (itm ? (kSign * spot * inv_s0) : 0.0);
            }
        } else if constexpr (Kind == HestonSmoothKind::ArithmeticAsian) {
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double avg = st[i] * inv_steps;
                const bool itm = (Type == OptionType::Call) ? (avg > strike) : (strike > avg);
                val_out[i] = disc * (itm ? (kSign * (avg - strike)) : 0.0);
                del_out[i] = disc * (itm ? (kSign * avg * inv_s0) : 0.0);
            }
        } else if constexpr (Kind == HestonSmoothKind::LookbackFixed) {
            fast_exp_strip<kStrip>(st, s0);
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double spot = s0[i];
                const bool itm = (Type == OptionType::Call) ? (spot > strike) : (strike > spot);
                val_out[i] = disc * (itm ? (kSign * (spot - strike)) : 0.0);
                del_out[i] = disc * (itm ? (kSign * spot * inv_s0) : 0.0);
            }
        } else {
            fast_exp_strip<kStrip>(ls, s0);
            fast_exp_strip<kStrip>(st, s1);
            for (std::size_t i = 0; i < kStrip; ++i) {
                const double pv = disc * (kSign * (s0[i] - s1[i]));
                val_out[i] = pv;
                del_out[i] = pv * inv_s0;
            }
        }
    };

    struct PathBuf {
        alignas(64) double ls[kStrip];
        alignas(64) double v[kStrip];
        alignas(64) double st[kStrip];
    };

    alignas(64) double z1[kStrip], z2[kStrip];

    auto run_single_side = [&](XoshiroStrip<kStrip>& side_rng,
                               bool negate_z,
                               double (&o)[6][kStrip]) noexcept {
        PathBuf b0, b_v0p, b_v0m, b_lrvp, b_lrvm, b_rp, b_rm, b_tm, b_tp;
        auto init_buf = [&](PathBuf& b, double v_init) noexcept {
            fill_const(b.ls, log_s0);
            fill_const(b.v, v_init);
            if constexpr (kIsLookback) {
                fill_const(b.st, log_s0);
            } else if constexpr (Kind != HestonSmoothKind::European) {
                fill_const(b.st, 0.0);
            }
        };

        init_buf(b0, v0);
        init_buf(b_v0p, v0_p);
        init_buf(b_v0m, v0_m);
        init_buf(b_lrvp, v0);
        init_buf(b_lrvm, v0);
        init_buf(b_rp, v0);
        init_buf(b_rm, v0);
        init_buf(b_tm, v0);
        init_buf(b_tp, v0);

        auto step_one = [&](PathBuf& b, const HestonCoeffs& hc) noexcept {
            if (!negate_z) {
                heston_step_strip(b.ls, b.v, z1, z2, hc);
            } else {
                heston_step_strip_neg(b.ls, b.v, z1, z2, hc);
            }
            if constexpr (Kind != HestonSmoothKind::European) {
                update_st(b.ls, b.st);
            }
        };

        for (std::size_t s = 0; s < m; ++s) {
            side_rng.next_normals_pair(z1, z2);
            step_one(b0, c);
            step_one(b_v0p, c_v0p);
            if (!v0_forward) {
                step_one(b_v0m, c_v0m);
            }
            step_one(b_lrvp, c_lrvp);
            step_one(b_lrvm, c_lrvm);
            step_one(b_rp, c_rp);
            step_one(b_rm, c_rm);
            step_one(b_tm, c_tm);
            step_one(b_tp, c_tp);
        }

        alignas(64) double pv0[kStrip];
        alignas(64) double del0[kStrip];
        alignas(64) double p_v0p[kStrip];
        alignas(64) double p_v0m[kStrip];
        alignas(64) double p_lrvp[kStrip];
        alignas(64) double p_lrvm[kStrip];
        alignas(64) double p_rp[kStrip];
        alignas(64) double p_rm[kStrip];
        alignas(64) double p_tm[kStrip];
        alignas(64) double p_tp[kStrip];

        eval_base_strip(b0.ls, b0.st, pv0, del0);
        eval_payoff_strip(b_v0p.ls, b_v0p.st, disc, p_v0p);
        if (!v0_forward) {
            eval_payoff_strip(b_v0m.ls, b_v0m.st, disc, p_v0m);
        }
        eval_payoff_strip(b_lrvp.ls, b_lrvp.st, disc, p_lrvp);
        eval_payoff_strip(b_lrvm.ls, b_lrvm.st, disc, p_lrvm);
        eval_payoff_strip(b_rp.ls, b_rp.st, disc_rp, p_rp);
        eval_payoff_strip(b_rm.ls, b_rm.st, disc_rm, p_rm);
        eval_payoff_strip(b_tm.ls, b_tm.st, disc_tm, p_tm);
        eval_payoff_strip(b_tp.ls, b_tp.st, disc_tp, p_tp);

        const double* p_v0m_ptr = v0_forward ? pv0 : p_v0m;
        for (std::size_t i = 0; i < kStrip; ++i) {
            o[0][i] = pv0[i];
            o[1][i] = del0[i];
            o[2][i] = (p_v0p[i] - p_v0m_ptr[i]) * inv_v0_denom;
            o[3][i] = (p_lrvp[i] - p_lrvm[i]) * inv_2eps_lrv;
            o[4][i] = (p_tm[i] - p_tp[i]) * inv_2h;
            o[5][i] = (p_rp[i] - p_rm[i]) * inv_2eps_r;
        }
    };

    alignas(64) double o[6][kStrip];
    alignas(64) double o_neg[6][kStrip];

    auto run_strip = [&]() noexcept {
        if constexpr (Antithetic) {
            // Snapshot RNG so the negative leg replays exact (-z1, -z2) in half the L1 footprint.
            XoshiroStrip<kStrip> rng_saved = rng;
            run_single_side(rng, false, o);
            run_single_side(rng_saved, true, o_neg);
            for (std::size_t k = 0; k < 6; ++k) {
                for (std::size_t i = 0; i < kStrip; ++i) {
                    o[k][i] = 0.5 * (o[k][i] + o_neg[k][i]);
                }
            }
        } else {
            run_single_side(rng, false, o);
        }
    };

    std::size_t rem = chunk_obs;
    while (rem >= kStrip) {
        run_strip();
        for (std::size_t k = 0; k < 6; ++k) {
            acc[k].add_full_strip(o[k]);
        }
        rem -= kStrip;
    }
    if (rem > 0) {
        run_strip();
        for (std::size_t k = 0; k < 6; ++k) {
            acc[k].add_partial(o[k], rem);
        }
    }

    std::array<WorkerAccum, 6> res{};
    for (std::size_t k = 0; k < 6; ++k) {
        res[k] = acc[k].finalize();
    }
    return res;
}

template <bool Antithetic>
WorkerAccum dispatch_heston_price(const HestonCoeffs& c,
                                  const PayoffSpec& spec,
                                  std::uint64_t seed,
                                  std::size_t chunk_id,
                                  std::size_t chunk_obs) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? heston_price_impl<HestonPayoffKind::European, OptionType::Call, Antithetic>(
                  c, p->strike, 0.0, seed, chunk_id, chunk_obs)
            : heston_price_impl<HestonPayoffKind::European, OptionType::Put, Antithetic>(
                  c, p->strike, 0.0, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? heston_price_impl<HestonPayoffKind::GeometricAsian, OptionType::Call, Antithetic>(
                  c, p->strike, 0.0, seed, chunk_id, chunk_obs)
            : heston_price_impl<HestonPayoffKind::GeometricAsian, OptionType::Put, Antithetic>(
                  c, p->strike, 0.0, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? heston_price_impl<HestonPayoffKind::ArithmeticAsian, OptionType::Call, Antithetic>(
                  c, p->strike, 0.0, seed, chunk_id, chunk_obs)
            : heston_price_impl<HestonPayoffKind::ArithmeticAsian, OptionType::Put, Antithetic>(
                  c, p->strike, 0.0, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<BarrierSpec>(&spec)) {
        auto run_b = [&]<OptionType OT>() noexcept -> WorkerAccum {
            switch (p->barrier_type) {
                case BarrierType::UpOut:
                    return heston_price_impl<HestonPayoffKind::BarrierUpOut, OT, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
                case BarrierType::DownOut:
                    return heston_price_impl<HestonPayoffKind::BarrierDownOut, OT, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
                case BarrierType::UpIn:
                    return heston_price_impl<HestonPayoffKind::BarrierUpIn, OT, Antithetic>(
                        c, p->strike, p->barrier, seed, chunk_id, chunk_obs);
                case BarrierType::DownIn:
                    return heston_price_impl<HestonPayoffKind::BarrierDownIn, OT, Antithetic>(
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
                ? heston_price_impl<HestonPayoffKind::LookbackFixed, OT, Antithetic>(
                      c, p->strike, 0.0, seed, chunk_id, chunk_obs)
                : heston_price_impl<HestonPayoffKind::LookbackFloating, OT, Antithetic>(
                      c, p->strike, 0.0, seed, chunk_id, chunk_obs);
        };
        return (p->type == OptionType::Call)
            ? run_lb.template operator()<OptionType::Call>()
            : run_lb.template operator()<OptionType::Put>();
    }
    return WorkerAccum{};
}

template <bool Antithetic>
std::array<WorkerAccum, 6>
dispatch_heston_greeks(const HestonCoeffs& c,
                       const HestonCoeffs& c_v0p,
                       const HestonCoeffs& c_v0m,
                       bool v0_forward,
                       double eps_v0,
                       const HestonCoeffs& c_lrvp,
                       const HestonCoeffs& c_lrvm,
                       double eps_lrv,
                       const HestonCoeffs& c_rp,
                       const HestonCoeffs& c_rm,
                       double eps_r,
                       const HestonCoeffs& c_tm,
                       const HestonCoeffs& c_tp,
                       double h_theta,
                       const SmoothPayoffSpec& spec,
                       std::uint64_t seed,
                       std::size_t chunk_id,
                       std::size_t chunk_obs) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? heston_greeks_impl<HestonSmoothKind::European, OptionType::Call, Antithetic>(
                  c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                  c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs)
            : heston_greeks_impl<HestonSmoothKind::European, OptionType::Put, Antithetic>(
                  c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                  c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? heston_greeks_impl<HestonSmoothKind::GeometricAsian, OptionType::Call, Antithetic>(
                  c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                  c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs)
            : heston_greeks_impl<HestonSmoothKind::GeometricAsian, OptionType::Put, Antithetic>(
                  c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                  c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        return (p->type == OptionType::Call)
            ? heston_greeks_impl<HestonSmoothKind::ArithmeticAsian, OptionType::Call, Antithetic>(
                  c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                  c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs)
            : heston_greeks_impl<HestonSmoothKind::ArithmeticAsian, OptionType::Put, Antithetic>(
                  c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                  c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs);
    }
    if (const auto* p = std::get_if<LookbackSpec>(&spec)) {
        auto run_lb = [&]<OptionType OT>() noexcept -> std::array<WorkerAccum, 6> {
            return (p->style == LookbackStyle::FixedStrike)
                ? heston_greeks_impl<HestonSmoothKind::LookbackFixed, OT, Antithetic>(
                      c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                      c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs)
                : heston_greeks_impl<HestonSmoothKind::LookbackFloating, OT, Antithetic>(
                      c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
                      c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, p->strike, seed, chunk_id, chunk_obs);
        };
        return (p->type == OptionType::Call)
            ? run_lb.template operator()<OptionType::Call>()
            : run_lb.template operator()<OptionType::Put>();
    }
    return {};
}

} // namespace

WorkerAccum run_heston_multistep_chunk(const HestonCoeffs& c,
                                       const PayoffSpec& spec,
                                       SamplingMode mode,
                                       std::uint64_t seed,
                                       std::size_t chunk_id,
                                       std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return dispatch_heston_price<true>(c, spec, seed, chunk_id, chunk_obs);
    }
    return dispatch_heston_price<false>(c, spec, seed, chunk_id, chunk_obs);
}

std::array<WorkerAccum, 6>
run_heston_greeks_chunk(const HestonCoeffs& c,
                        const HestonCoeffs& c_v0p,
                        const HestonCoeffs& c_v0m,
                        bool v0_forward,
                        double eps_v0,
                        const HestonCoeffs& c_lrvp,
                        const HestonCoeffs& c_lrvm,
                        double eps_lrv,
                        const HestonCoeffs& c_rp,
                        const HestonCoeffs& c_rm,
                        double eps_r,
                        const HestonCoeffs& c_tm,
                        const HestonCoeffs& c_tp,
                        double h_theta,
                        const SmoothPayoffSpec& spec,
                        SamplingMode mode,
                        std::uint64_t seed,
                        std::size_t chunk_id,
                        std::size_t chunk_obs) noexcept {
    if (mode == SamplingMode::Antithetic) {
        return dispatch_heston_greeks<true>(
            c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
            c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, spec, seed, chunk_id, chunk_obs);
    }
    return dispatch_heston_greeks<false>(
        c, c_v0p, c_v0m, v0_forward, eps_v0, c_lrvp, c_lrvm, eps_lrv,
        c_rp, c_rm, eps_r, c_tm, c_tp, h_theta, spec, seed, chunk_id, chunk_obs);
}

} // namespace pricer::mc

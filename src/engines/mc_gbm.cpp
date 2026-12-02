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
// 2. Multi-step European GBM Pricing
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

// ---------------------------------------------------------------------------
// 3. Exact 1-step European GBM 5-Greeks
//    (Pathwise Delta/Vega/Rho + Mixed PW-LR Gamma + CRN Central-Diff Theta)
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

        constexpr double kSign = (Type == OptionType::Call) ? 1.0 : -1.0;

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
// 4. Multi-step European GBM 5-Greeks
// ---------------------------------------------------------------------------

template <OptionType Type, bool Antithetic>
std::array<WorkerAccum, 6>
gbm_multistep_euro_greeks_impl(const GbmCoeffs& c,
                               const GbmCoeffs& c_tm,
                               const GbmCoeffs& c_tp,
                               double h_theta,
                               double strike,
                               std::uint64_t seed,
                               std::size_t chunk_id,
                               std::size_t chunk_obs) noexcept {
    constexpr double kSign = (Type == OptionType::Call) ? 1.0 : -1.0;

    XoshiroStrip<kStrip> rng = XoshiroStrip<kStrip>::from_chunk(seed, chunk_id);
    std::array<ChunkAccum, 6> acc{};

    const std::size_t m = c.steps;
    const double log_s0 = c.log_s0;
    const double inv_s0 = c.inv_s0;
    const double T = c.params.T;
    const double disc = c.disc;
    const double neg_T_disc = -T * disc;
    const double disc_tm = c_tm.disc;
    const double disc_tp = c_tp.disc;
    const double inv_2h = 0.5 / h_theta;

    const double sigma_eff = c.vol_sqrt_T;
    const double mean_log_shift = c.log_s0 + c.drift_T;
    const double inv_sig_eff = (sigma_eff > 0.0) ? (1.0 / sigma_eff) : 0.0;
    const double inv_s0_sig_eff = (sigma_eff > 0.0) ? (1.0 / (c.params.s0 * sigma_eff)) : 0.0;

    struct SideState {
        alignas(64) double ls_val[kStrip];
        alignas(64) double ls_d1[kStrip];
        alignas(64) double tm_ls[kStrip];
        alignas(64) double tp_ls[kStrip];

        void init(double ls0) noexcept {
            fill_const(ls_val, ls0);
            fill_const(ls_d1, 0.0);
            fill_const(tm_ls, ls0);
            fill_const(tp_ls, ls0);
        }
    };

    auto step_side = [&](SideState& st, const double* PRICER_RESTRICT z, bool negate_z) noexcept {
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
    };

    auto eval_side = [&](const SideState& st, double (&o)[6][kStrip]) noexcept {
        alignas(64) double e_base[kStrip];
        alignas(64) double e_tm[kStrip];
        alignas(64) double e_tp[kStrip];

        fast_exp_strip<kStrip>(st.ls_val, e_base);
        fast_exp_strip<kStrip>(st.tm_ls, e_tm);
        fast_exp_strip<kStrip>(st.tp_ls, e_tp);

        for (std::size_t i = 0; i < kStrip; ++i) {
            const double spot = e_base[i];
            const bool itm = (Type == OptionType::Call) ? (spot > strike) : (strike > spot);
            const double pay = itm ? (kSign * (spot - strike)) : 0.0;
            const double dp_d0 = itm ? (kSign * spot * inv_s0) : 0.0;
            const double dp_d1 = itm ? (kSign * spot * st.ls_d1[i]) : 0.0;
            const double dp_d2 = itm ? (kSign * spot * T) : 0.0;

            const double del = disc * dp_d0;
            const double z_t = (st.ls_val[i] - mean_log_shift) * inv_sig_eff;
            const double gam = del * (z_t - sigma_eff) * inv_s0_sig_eff;
            const double v_tm = disc_tm * vanilla_payoff<Type>(e_tm[i], strike);
            const double v_tp = disc_tp * vanilla_payoff<Type>(e_tp[i], strike);

            o[0][i] = disc * pay;
            o[1][i] = del;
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
                rng.next_normals_pair(z0, z1);
                step_side(s0_p, z0, false);
                step_side(s1_p, z1, false);
                step_side(s0_n, z0, true);
                step_side(s1_n, z1, true);
            }
            alignas(64) double o0_n[6][kStrip];
            alignas(64) double o1_n[6][kStrip];
            eval_side(s0_p, o0);
            eval_side(s1_p, o1);
            eval_side(s0_n, o0_n);
            eval_side(s1_n, o1_n);
            for (std::size_t k = 0; k < 6; ++k) {
                for (std::size_t i = 0; i < kStrip; ++i) {
                    o0[k][i] = 0.5 * (o0[k][i] + o0_n[k][i]);
                    o1[k][i] = 0.5 * (o1[k][i] + o1_n[k][i]);
                }
            }
        } else {
            for (std::size_t s = 0; s < m; ++s) {
                rng.next_normals_pair(z0, z1);
                step_side(s0_p, z0, false);
                step_side(s1_p, z1, false);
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

} // namespace

// ---------------------------------------------------------------------------
// Public Internal Chunk Dispatchers
// ---------------------------------------------------------------------------

WorkerAccum run_gbm_euro_1step_chunk(const GbmCoeffs& c,
                                     const EuropeanSpec& spec,
                                     SamplingMode mode,
                                     std::uint64_t seed,
                                     std::size_t chunk_id,
                                     std::size_t chunk_obs) noexcept {
    if (spec.type == OptionType::Call) {
        if (mode == SamplingMode::Antithetic) {
            return gbm_euro_1step_impl<OptionType::Call, true>(
                c, spec.strike, seed, chunk_id, chunk_obs);
        }
        return gbm_euro_1step_impl<OptionType::Call, false>(
            c, spec.strike, seed, chunk_id, chunk_obs);
    }
    if (mode == SamplingMode::Antithetic) {
        return gbm_euro_1step_impl<OptionType::Put, true>(
            c, spec.strike, seed, chunk_id, chunk_obs);
    }
    return gbm_euro_1step_impl<OptionType::Put, false>(
        c, spec.strike, seed, chunk_id, chunk_obs);
}

WorkerAccum run_gbm_euro_multistep_chunk(const GbmCoeffs& c,
                                         const EuropeanSpec& spec,
                                         SamplingMode mode,
                                         std::uint64_t seed,
                                         std::size_t chunk_id,
                                         std::size_t chunk_obs) noexcept {
    if (spec.type == OptionType::Call) {
        if (mode == SamplingMode::Antithetic) {
            return gbm_multistep_euro_impl<OptionType::Call, true>(
                c, spec.strike, seed, chunk_id, chunk_obs);
        }
        return gbm_multistep_euro_impl<OptionType::Call, false>(
            c, spec.strike, seed, chunk_id, chunk_obs);
    }
    if (mode == SamplingMode::Antithetic) {
        return gbm_multistep_euro_impl<OptionType::Put, true>(
            c, spec.strike, seed, chunk_id, chunk_obs);
    }
    return gbm_multistep_euro_impl<OptionType::Put, false>(
        c, spec.strike, seed, chunk_id, chunk_obs);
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
    if (spec.type == OptionType::Call) {
        if (mode == SamplingMode::Antithetic) {
            return gbm_euro_1step_greeks_impl<OptionType::Call, true>(
                c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
        }
        return gbm_euro_1step_greeks_impl<OptionType::Call, false>(
            c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
    }
    if (mode == SamplingMode::Antithetic) {
        return gbm_euro_1step_greeks_impl<OptionType::Put, true>(
            c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
    }
    return gbm_euro_1step_greeks_impl<OptionType::Put, false>(
        c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
}

std::array<WorkerAccum, 6>
run_gbm_euro_multistep_greeks_chunk(const GbmCoeffs& c,
                                    const GbmCoeffs& c_tm,
                                    const GbmCoeffs& c_tp,
                                    double h_theta,
                                    const EuropeanSpec& spec,
                                    SamplingMode mode,
                                    std::uint64_t seed,
                                    std::size_t chunk_id,
                                    std::size_t chunk_obs) noexcept {
    if (spec.type == OptionType::Call) {
        if (mode == SamplingMode::Antithetic) {
            return gbm_multistep_euro_greeks_impl<OptionType::Call, true>(
                c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
        }
        return gbm_multistep_euro_greeks_impl<OptionType::Call, false>(
            c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
    }
    if (mode == SamplingMode::Antithetic) {
        return gbm_multistep_euro_greeks_impl<OptionType::Put, true>(
            c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
    }
    return gbm_multistep_euro_greeks_impl<OptionType::Put, false>(
        c, c_tm, c_tp, h_theta, spec.strike, seed, chunk_id, chunk_obs);
}

} // namespace pricer::mc

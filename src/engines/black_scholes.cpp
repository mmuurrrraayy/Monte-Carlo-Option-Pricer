#include "pricer/engines/black_scholes.hpp"
#include "core/math_kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <cstdlib>
#endif

namespace pricer {

namespace {

constexpr std::size_t kIvStrip = 8;

[[nodiscard]] constexpr std::size_t round_up_strip(std::size_t n) noexcept {
    return (n + (kStrip - 1)) & ~(kStrip - 1);
}

template <OptionType Type>
void bs_price_strip(const double* PRICER_RESTRICT spot,
                    const double* PRICER_RESTRICT strike,
                    const double* PRICER_RESTRICT rate,
                    const double* PRICER_RESTRICT div_yield,
                    const double* PRICER_RESTRICT vol,
                    const double* PRICER_RESTRICT tau_arr,
                    double* PRICER_RESTRICT out_price) noexcept {
    alignas(64) double s_over_k[kStrip];
    alignas(64) double log_sk[kStrip];
    alignas(64) double neg_r_tau[kStrip];
    alignas(64) double neg_q_tau[kStrip];
    alignas(64) double disc_r_buf[kStrip];
    alignas(64) double disc_q_buf[kStrip];
    alignas(64) double arg1[kStrip];
    alignas(64) double arg2[kStrip];
    alignas(64) double s_dq_buf[kStrip];
    alignas(64) double k_dr_buf[kStrip];
    alignas(64) double n1[kStrip];
    alignas(64) double n2[kStrip];

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double tau = tau_arr[i];
        const double safe_tau = (tau <= 0.0) ? 1.0 : tau;
        s_over_k[i] = spot[i] / strike[i];
        neg_r_tau[i] = -(rate[i] * safe_tau);
        neg_q_tau[i] = -(div_yield[i] * safe_tau);
    }

    kernels::fast_log_strip<kStrip>(s_over_k, log_sk);
    kernels::fast_exp_strip<kStrip>(neg_r_tau, disc_r_buf);
    kernels::fast_exp_strip<kStrip>(neg_q_tau, disc_q_buf);

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double S = spot[i];
        const double K = strike[i];
        const double r = rate[i];
        const double q = div_yield[i];
        const double sigma = vol[i];
        const double tau = tau_arr[i];

        const double safe_tau = (tau <= 0.0) ? 1.0 : tau;
        const double safe_sigma = (sigma <= 0.0) ? 1.0 : sigma;

        const double sqrt_t = std::sqrt(safe_tau);
        const double vol_sqrt_t = safe_sigma * sqrt_t;
        const double drift = std::fma(0.5 * safe_sigma, safe_sigma, r - q);
        const double d1 = std::fma(drift, safe_tau, log_sk[i]) / vol_sqrt_t;
        const double d2 = d1 - vol_sqrt_t;

        s_dq_buf[i] = S * disc_q_buf[i];
        k_dr_buf[i] = K * disc_r_buf[i];

        if constexpr (Type == OptionType::Call) {
            arg1[i] = d1;
            arg2[i] = d2;
        } else {
            arg1[i] = -d1;
            arg2[i] = -d2;
        }
    }

    kernels::fast_norm_cdf_strip<kStrip>(arg1, n1);
    kernels::fast_norm_cdf_strip<kStrip>(arg2, n2);

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double S = spot[i];
        const double K = strike[i];
        const double sigma = vol[i];
        const double tau = tau_arr[i];
        const double s_dq = s_dq_buf[i];
        const double k_dr = k_dr_buf[i];

        double bs_val = 0.0;
        double zero_vol_diff = 0.0;
        double intr_diff = 0.0;
        if constexpr (Type == OptionType::Call) {
            bs_val = std::fma(s_dq, n1[i], -(k_dr * n2[i]));
            zero_vol_diff = s_dq - k_dr;
            intr_diff = S - K;
        } else {
            bs_val = std::fma(k_dr, n2[i], -(s_dq * n1[i]));
            zero_vol_diff = k_dr - s_dq;
            intr_diff = K - S;
        }

        const double zero_vol_val = (zero_vol_diff < 0.0) ? 0.0 : zero_vol_diff;
        const double intrinsic = (intr_diff < 0.0) ? 0.0 : intr_diff;
        const double pos_tau = (sigma <= 0.0) ? zero_vol_val : bs_val;
        out_price[i] = (tau <= 0.0) ? intrinsic : pos_tau;
    }
}

template <OptionType Type>
void bs_price_and_greeks_strip(const double* PRICER_RESTRICT spot,
                               const double* PRICER_RESTRICT strike,
                               const double* PRICER_RESTRICT rate,
                               const double* PRICER_RESTRICT div_yield,
                               const double* PRICER_RESTRICT vol,
                               const double* PRICER_RESTRICT tau_arr,
                               double* PRICER_RESTRICT out_price,
                               double* PRICER_RESTRICT out_delta,
                               double* PRICER_RESTRICT out_gamma,
                               double* PRICER_RESTRICT out_vega,
                               double* PRICER_RESTRICT out_theta,
                               double* PRICER_RESTRICT out_rho) noexcept {
    alignas(64) double s_over_k[kStrip];
    alignas(64) double log_sk[kStrip];
    alignas(64) double neg_r_tau[kStrip];
    alignas(64) double neg_q_tau[kStrip];
    alignas(64) double disc_r_buf[kStrip];
    alignas(64) double disc_q_buf[kStrip];
    alignas(64) double arg1[kStrip];
    alignas(64) double arg2[kStrip];
    alignas(64) double safe_tau_buf[kStrip];
    alignas(64) double safe_sigma_buf[kStrip];
    alignas(64) double sqrt_t_buf[kStrip];
    alignas(64) double vol_sqrt_t_buf[kStrip];
    alignas(64) double s_dq_buf[kStrip];
    alignas(64) double k_dr_buf[kStrip];
    alignas(64) double n1[kStrip];
    alignas(64) double phi_d1[kStrip];
    alignas(64) double n2[kStrip];

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double tau = tau_arr[i];
        const double safe_tau = (tau <= 0.0) ? 1.0 : tau;
        safe_tau_buf[i] = safe_tau;
        s_over_k[i] = spot[i] / strike[i];
        neg_r_tau[i] = -(rate[i] * safe_tau);
        neg_q_tau[i] = -(div_yield[i] * safe_tau);
    }

    kernels::fast_log_strip<kStrip>(s_over_k, log_sk);
    kernels::fast_exp_strip<kStrip>(neg_r_tau, disc_r_buf);
    kernels::fast_exp_strip<kStrip>(neg_q_tau, disc_q_buf);

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double S = spot[i];
        const double K = strike[i];
        const double r = rate[i];
        const double q = div_yield[i];
        const double sigma = vol[i];

        const double safe_tau = safe_tau_buf[i];
        const double safe_sigma = (sigma <= 0.0) ? 1.0 : sigma;
        const double sqrt_t = std::sqrt(safe_tau);
        const double vol_sqrt_t = safe_sigma * sqrt_t;
        const double drift = std::fma(0.5 * safe_sigma, safe_sigma, r - q);
        const double d1 = std::fma(drift, safe_tau, log_sk[i]) / vol_sqrt_t;
        const double d2 = d1 - vol_sqrt_t;

        safe_sigma_buf[i] = safe_sigma;
        sqrt_t_buf[i] = sqrt_t;
        vol_sqrt_t_buf[i] = vol_sqrt_t;
        s_dq_buf[i] = S * disc_q_buf[i];
        k_dr_buf[i] = K * disc_r_buf[i];

        if constexpr (Type == OptionType::Call) {
            arg1[i] = d1;
            arg2[i] = d2;
        } else {
            arg1[i] = -d1;
            arg2[i] = -d2;
        }
    }

    // phi(-d1) == phi(d1)
    kernels::fast_norm_cdf_and_pdf_strip<kStrip>(arg1, n1, phi_d1);
    kernels::fast_norm_cdf_strip<kStrip>(arg2, n2);

    for (std::size_t i = 0; i < kStrip; ++i) {
        const double S = spot[i];
        const double K = strike[i];
        const double r = rate[i];
        const double q = div_yield[i];
        const double sigma = vol[i];
        const double tau = tau_arr[i];

        const bool mask_exp = (tau <= 0.0);
        const bool mask_zvol = (sigma <= 0.0);
        const bool mask_deg = static_cast<bool>(
            static_cast<unsigned>(mask_exp) | static_cast<unsigned>(mask_zvol));

        const double safe_tau = safe_tau_buf[i];
        const double safe_sigma = safe_sigma_buf[i];
        const double sqrt_t = sqrt_t_buf[i];
        const double vol_sqrt_t = vol_sqrt_t_buf[i];
        const double disc_q = disc_q_buf[i];
        const double s_dq = s_dq_buf[i];
        const double k_dr = k_dr_buf[i];

        const double dq_phi = disc_q * phi_d1[i];
        const double s_dq_phi = S * dq_phi;
        const double gamma_bs = dq_phi / (S * vol_sqrt_t);
        const double vega_bs = s_dq_phi * sqrt_t;
        out_gamma[i] = mask_deg ? 0.0 : gamma_bs;
        out_vega[i] = mask_deg ? 0.0 : vega_bs;

        const double theta_diff = (-0.5 * s_dq_phi * safe_sigma) / sqrt_t;
        const double s_dq_n1 = s_dq * n1[i];
        const double k_dr_n2 = k_dr * n2[i];

        if constexpr (Type == OptionType::Call) {
            const bool itm_zv = (s_dq > k_dr);
            const bool itm_exp = (S > K);

            const double p_bs = s_dq_n1 - k_dr_n2;
            const double p_zv = (s_dq - k_dr < 0.0) ? 0.0 : (s_dq - k_dr);
            const double p_exp = (S - K < 0.0) ? 0.0 : (S - K);
            out_price[i] = mask_exp ? p_exp : (mask_zvol ? p_zv : p_bs);

            const double d_bs = disc_q * n1[i];
            const double d_zv = itm_zv ? disc_q : 0.0;
            const double d_exp = itm_exp ? 1.0 : 0.0;
            out_delta[i] = mask_exp ? d_exp : (mask_zvol ? d_zv : d_bs);

            const double th_bs = std::fma(q, s_dq_n1, std::fma(-r, k_dr_n2, theta_diff));
            const double th_zv_raw = std::fma(q, s_dq, -(r * k_dr));
            const double th_zv = itm_zv ? th_zv_raw : 0.0;
            out_theta[i] = mask_exp ? 0.0 : (mask_zvol ? th_zv : th_bs);

            const double rh_bs = safe_tau * k_dr_n2;
            const double rh_zv = itm_zv ? (safe_tau * k_dr) : 0.0;
            out_rho[i] = mask_exp ? 0.0 : (mask_zvol ? rh_zv : rh_bs);
        } else {
            const bool itm_zv = (k_dr > s_dq);
            const bool itm_exp = (K > S);

            const double p_bs = k_dr_n2 - s_dq_n1;
            const double p_zv = (k_dr - s_dq < 0.0) ? 0.0 : (k_dr - s_dq);
            const double p_exp = (K - S < 0.0) ? 0.0 : (K - S);
            out_price[i] = mask_exp ? p_exp : (mask_zvol ? p_zv : p_bs);

            const double d_bs = -(disc_q * n1[i]);
            const double d_zv = itm_zv ? (-disc_q) : 0.0;
            const double d_exp = itm_exp ? (-1.0) : 0.0;
            out_delta[i] = mask_exp ? d_exp : (mask_zvol ? d_zv : d_bs);

            const double th_bs = std::fma(-q, s_dq_n1, std::fma(r, k_dr_n2, theta_diff));
            const double th_zv_raw = std::fma(r, k_dr, -(q * s_dq));
            const double th_zv = itm_zv ? th_zv_raw : 0.0;
            out_theta[i] = mask_exp ? 0.0 : (mask_zvol ? th_zv : th_bs);

            const double rh_bs = -(safe_tau * k_dr_n2);
            const double rh_zv = itm_zv ? (-(safe_tau * k_dr)) : 0.0;
            out_rho[i] = mask_exp ? 0.0 : (mask_zvol ? rh_zv : rh_bs);
        }
    }
}

// 8-wide safeguarded-Halley IV solver in discounted OTM space (s = sigma * sqrt(tau)).
template <OptionType Type>
void implied_vol_strip8(const double* PRICER_RESTRICT spot,
                        const double* PRICER_RESTRICT strike,
                        const double* PRICER_RESTRICT rate,
                        const double* PRICER_RESTRICT div_yield,
                        const double* PRICER_RESTRICT tau_arr,
                        const double* PRICER_RESTRICT market_prices,
                        double* PRICER_RESTRICT out_iv) noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kQNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kVegaFloor = 1e-30;
    constexpr double kTolRel = 1e-12;

    alignas(64) double safe_S_buf[kIvStrip];
    alignas(64) double safe_K_buf[kIvStrip];
    alignas(64) double safe_r_buf[kIvStrip];
    alignas(64) double safe_q_buf[kIvStrip];
    alignas(64) double safe_tau_buf[kIvStrip];
    alignas(64) double s_over_k[kIvStrip];
    alignas(64) double log_sk[kIvStrip];
    alignas(64) double neg_r_tau[kIvStrip];
    alignas(64) double neg_q_tau[kIvStrip];
    alignas(64) double disc_r_buf[kIvStrip];
    alignas(64) double disc_q_buf[kIvStrip];
    alignas(64) std::uint64_t inputs_ok_buf[kIvStrip];

    alignas(64) double A[kIvStrip];
    alignas(64) double B[kIvStrip];
    alignas(64) double u[kIvStrip];
    alignas(64) double p_target[kIvStrip];
    alignas(64) double sqrt_tau[kIvStrip];
    alignas(64) double s[kIvStrip];
    alignas(64) double lo_s[kIvStrip];
    alignas(64) double hi_s[kIvStrip];
    alignas(64) double s_hard_min[kIvStrip];
    alignas(64) double s_hard_max[kIvStrip];
    alignas(64) std::uint64_t valid[kIvStrip];
    alignas(64) std::uint64_t active[kIvStrip];
    alignas(64) std::uint64_t lo_confirmed[kIvStrip];
    alignas(64) std::uint64_t hi_confirmed[kIvStrip];

    for (std::size_t i = 0; i < kIvStrip; ++i) {
        const double S = spot[i];
        const double K = strike[i];
        const double r = rate[i];
        const double q = div_yield[i];
        const double tau = tau_arr[i];

        const std::uint64_t inputs_ok_u =
            static_cast<std::uint64_t>(S > 0.0) & static_cast<std::uint64_t>(S < kInf) &
            static_cast<std::uint64_t>(K > 0.0) & static_cast<std::uint64_t>(K < kInf) &
            static_cast<std::uint64_t>(tau > 0.0) & static_cast<std::uint64_t>(tau < kInf) &
            static_cast<std::uint64_t>(std::fabs(r) < kInf) &
            static_cast<std::uint64_t>(std::fabs(q) < kInf);
        const bool inputs_ok = (inputs_ok_u != 0ULL);

        const double safe_S = inputs_ok ? S : 1.0;
        const double safe_K = inputs_ok ? K : 1.0;
        const double safe_r = inputs_ok ? r : 0.0;
        const double safe_q = inputs_ok ? q : 0.0;
        const double safe_tau = inputs_ok ? tau : 1.0;

        inputs_ok_buf[i] = inputs_ok_u;
        safe_S_buf[i] = safe_S;
        safe_K_buf[i] = safe_K;
        safe_r_buf[i] = safe_r;
        safe_q_buf[i] = safe_q;
        safe_tau_buf[i] = safe_tau;
        s_over_k[i] = safe_S / safe_K;
        neg_r_tau[i] = -(safe_r * safe_tau);
        neg_q_tau[i] = -(safe_q * safe_tau);
    }

    kernels::fast_log_strip<kIvStrip>(s_over_k, log_sk);
    kernels::fast_exp_strip<kIvStrip>(neg_r_tau, disc_r_buf);
    kernels::fast_exp_strip<kIvStrip>(neg_q_tau, disc_q_buf);

    std::uint64_t any_valid = 0ULL;

    for (std::size_t i = 0; i < kIvStrip; ++i) {
        const double pm = market_prices[i];
        const double s_dq = safe_S_buf[i] * disc_q_buf[i];
        const double k_dr = safe_K_buf[i] * disc_r_buf[i];

        double intrinsic = 0.0;
        double upper = 0.0;
        if constexpr (Type == OptionType::Call) {
            const double diff = s_dq - k_dr;
            intrinsic = (diff < 0.0) ? 0.0 : diff;
            upper = s_dq;
        } else {
            const double diff = k_dr - s_dq;
            intrinsic = (diff < 0.0) ? 0.0 : diff;
            upper = k_dr;
        }

        const std::uint64_t is_valid_u =
            inputs_ok_buf[i] &
            static_cast<std::uint64_t>(pm > intrinsic) &
            static_cast<std::uint64_t>(pm < upper);
        const bool is_valid = (is_valid_u != 0ULL);

        valid[i] = is_valid_u;
        active[i] = is_valid_u;
        lo_confirmed[i] = 0ULL;
        hi_confirmed[i] = 0ULL;
        any_valid |= is_valid_u;

        // OTM reduction in discounted space:
        //   P_otm(s) = A * Phi(-u/s + s/2) - B * Phi(-u/s - s/2),  u = |ln(F/K)|.
        const double a_i = (s_dq < k_dr) ? s_dq : k_dr;
        const double b_i = (s_dq > k_dr) ? s_dq : k_dr;
        const double u_i = std::fabs(std::fma(safe_r_buf[i] - safe_q_buf[i],
                                              safe_tau_buf[i], log_sk[i]));
        const double st = std::sqrt(safe_tau_buf[i]);

        A[i] = a_i;
        B[i] = b_i;
        u[i] = u_i;
        p_target[i] = is_valid ? (pm - intrinsic) : (a_i * 0.1);
        sqrt_tau[i] = st;

        // Manaster-Koehler initial guess: s_0 = sqrt(2*u), clamped to [1e-4, 5.0] * sqrt(tau).
        const double s_mk = std::sqrt(u_i + u_i);
        const double s_lo_init = 1e-4 * st;
        const double s_hi_init = 5.0 * st;
        const double s_clamped_lo = (s_mk < s_lo_init) ? s_lo_init : s_mk;
        s[i] = (s_clamped_lo > s_hi_init) ? s_hi_init : s_clamped_lo;

        lo_s[i] = 1e-6 * st;
        hi_s[i] = 10.0 * st;
        s_hard_min[i] = 1e-12 * st;
        s_hard_max[i] = 1e4 * st;
    }

    if (any_valid == 0ULL) {
        for (std::size_t i = 0; i < kIvStrip; ++i) {
            out_iv[i] = kQNaN;
        }
        return;
    }

    alignas(64) double z1[kIvStrip];
    alignas(64) double z2[kIvStrip];
    alignas(64) double cdf_z1[kIvStrip];
    alignas(64) double phi_z1[kIvStrip];
    alignas(64) double cdf_z2[kIvStrip];

    auto halley_step = [&]() noexcept -> std::uint64_t {
        for (std::size_t i = 0; i < kIvStrip; ++i) {
            const double inv_s = 1.0 / s[i];
            const double half_s = 0.5 * s[i];
            const double neg_u_over_s = -(u[i] * inv_s);
            z1[i] = neg_u_over_s + half_s;
            z2[i] = neg_u_over_s - half_s;
        }

        kernels::fast_norm_cdf_and_pdf_strip<kIvStrip>(z1, cdf_z1, phi_z1);
        kernels::fast_norm_cdf_strip<kIvStrip>(z2, cdf_z2);

        std::uint64_t any_act = 0ULL;
        for (std::size_t i = 0; i < kIvStrip; ++i) {
            const double si = s[i];
            const double inv_s = 1.0 / si;
            const double price = std::fma(A[i], cdf_z1[i], -(B[i] * cdf_z2[i]));
            const double f = price - p_target[i];
            const double vega_s = A[i] * phi_z1[i];

            const std::uint64_t is_act_u = active[i];
            const std::uint64_t f_neg_u = static_cast<std::uint64_t>(f < 0.0);
            const std::uint64_t f_pos_u = static_cast<std::uint64_t>(f > 0.0);
            const std::uint64_t f_zero_u = static_cast<std::uint64_t>(f == 0.0);

            const std::uint64_t upd_lo_u = is_act_u & f_neg_u;
            const std::uint64_t upd_hi_u = is_act_u & f_pos_u;

            double lo_i = lo_s[i];
            double hi_i = hi_s[i];
            const double lo_max = (si > lo_i) ? si : lo_i;
            const double hi_min = (si < hi_i) ? si : hi_i;
            lo_i = (upd_lo_u != 0ULL) ? lo_max : lo_i;
            hi_i = (upd_hi_u != 0ULL) ? hi_min : hi_i;

            const std::uint64_t lo_conf_u = lo_confirmed[i] | upd_lo_u;
            const std::uint64_t hi_conf_u = hi_confirmed[i] | upd_hi_u;
            lo_confirmed[i] = lo_conf_u;
            hi_confirmed[i] = hi_conf_u;

            // Safeguarded Halley: fall back to Newton when denom <= 0.25 * vega_s.
            const std::uint64_t vega_ok_u = static_cast<std::uint64_t>(vega_s >= kVegaFloor);
            const double halley_denom = std::fma(-0.5 * f, (z1[i] * z2[i]) * inv_s, vega_s);
            const double eff_denom = (halley_denom > 0.25 * vega_s) ? halley_denom : vega_s;
            const double safe_denom = (vega_ok_u != 0ULL) ? eff_denom : 1.0;
            const double s_cand = si - (f / safe_denom);

            // Expand unconfirmed bounds if the root lies outside initial [1e-6, 10.0].
            const std::uint64_t low_vega_u = (1ULL ^ vega_ok_u) & is_act_u;
            const std::uint64_t want_hi_exp_u =
                (1ULL ^ hi_conf_u) & upd_lo_u &
                (low_vega_u |
                 static_cast<std::uint64_t>(s_cand >= hi_i) |
                 static_cast<std::uint64_t>(si >= 0.5 * hi_i));
            const double hi_exp = (hi_i * 2.0 < s_hard_max[i]) ? (hi_i * 2.0) : s_hard_max[i];
            hi_i = (want_hi_exp_u != 0ULL) ? hi_exp : hi_i;

            const std::uint64_t want_lo_exp_u =
                (1ULL ^ lo_conf_u) & upd_hi_u &
                static_cast<std::uint64_t>(si <= 2.0 * lo_i);
            const double lo_exp = (lo_i * 0.5 > s_hard_min[i]) ? (lo_i * 0.5) : s_hard_min[i];
            lo_i = (want_lo_exp_u != 0ULL) ? lo_exp : lo_i;

            lo_s[i] = lo_i;
            hi_s[i] = hi_i;

            const std::uint64_t accept_halley_u =
                vega_ok_u &
                static_cast<std::uint64_t>(s_cand > lo_i) &
                static_cast<std::uint64_t>(s_cand < hi_i);
            const double s_next = (accept_halley_u != 0ULL) ? s_cand : (0.5 * (lo_i + hi_i));

            const double st = sqrt_tau[i];
            const double tol_s = kTolRel * ((st > s_next) ? st : s_next);
            const std::uint64_t halley_conv_u =
                accept_halley_u & static_cast<std::uint64_t>(std::fabs(s_next - si) <= tol_s);
            const std::uint64_t bracket_conv_u =
                lo_conf_u & hi_conf_u & static_cast<std::uint64_t>((hi_i - lo_i) <= tol_s);
            const std::uint64_t converged_u = f_zero_u | halley_conv_u | bracket_conv_u;

            s[i] = (is_act_u != 0ULL) ? s_next : si;
            const std::uint64_t next_act_u = is_act_u & (1ULL ^ converged_u);
            active[i] = next_act_u;
            any_act |= next_act_u;
        }
        return any_act;
    };

    std::uint64_t rem_active = 0ULL;
    for (int iter = 0; iter < 12; ++iter) {
        rem_active = halley_step();
        if (rem_active == 0ULL) {
            break;
        }
    }
    if (rem_active != 0ULL) [[unlikely]] {
        for (int iter = 0; iter < 64; ++iter) {
            rem_active = halley_step();
            if (rem_active == 0ULL) {
                break;
            }
        }
    }

    for (std::size_t i = 0; i < kIvStrip; ++i) {
        out_iv[i] = (valid[i] != 0ULL) ? (s[i] / sqrt_tau[i]) : kQNaN;
    }
}

template <OptionType Type>
void price_chain_impl(const OptionChainSoA& in, double* PRICER_RESTRICT out_price) noexcept {
    if (in.count == 0) {
        return;
    }
    const double* PRICER_RESTRICT spot = in.spot.data();
    const double* PRICER_RESTRICT strike = in.strike.data();
    const double* PRICER_RESTRICT rate = in.rate.data();
    const double* PRICER_RESTRICT div_yield = in.div_yield.data();
    const double* PRICER_RESTRICT vol = in.vol.data();
    const double* PRICER_RESTRICT tau = in.tau.data();

    const std::size_t full = in.count & ~(kStrip - 1);
    for (std::size_t i = 0; i < full; i += kStrip) {
        bs_price_strip<Type>(spot + i, strike + i, rate + i,
                             div_yield + i, vol + i, tau + i, out_price + i);
    }
    if (full < in.count) {
        alignas(64) double tmp[kStrip];
        bs_price_strip<Type>(spot + full, strike + full, rate + full,
                             div_yield + full, vol + full, tau + full, tmp);
        const std::size_t rem = in.count - full;
        for (std::size_t k = 0; k < rem; ++k) {
            out_price[full + k] = tmp[k];
        }
    }
}

template <OptionType Type>
void price_chain_aligned_impl(const OptionChainSoA& in, AlignedBuffer& out_price) noexcept {
    if (in.padded_n == 0) {
        return;
    }
    const double* PRICER_RESTRICT spot = in.spot.data();
    const double* PRICER_RESTRICT strike = in.strike.data();
    const double* PRICER_RESTRICT rate = in.rate.data();
    const double* PRICER_RESTRICT div_yield = in.div_yield.data();
    const double* PRICER_RESTRICT vol = in.vol.data();
    const double* PRICER_RESTRICT tau = in.tau.data();
    double* PRICER_RESTRICT out = out_price.data();

    for (std::size_t i = 0; i < in.padded_n; i += kStrip) {
        bs_price_strip<Type>(spot + i, strike + i, rate + i,
                             div_yield + i, vol + i, tau + i, out + i);
    }
}

template <OptionType Type>
void price_and_greeks_chain_impl(const OptionChainSoA& in, ChainGreeksSoA& out) noexcept {
    if (in.padded_n == 0) {
        return;
    }
    const double* PRICER_RESTRICT spot = in.spot.data();
    const double* PRICER_RESTRICT strike = in.strike.data();
    const double* PRICER_RESTRICT rate = in.rate.data();
    const double* PRICER_RESTRICT div_yield = in.div_yield.data();
    const double* PRICER_RESTRICT vol = in.vol.data();
    const double* PRICER_RESTRICT tau = in.tau.data();

    double* PRICER_RESTRICT out_price = out.price.data();
    double* PRICER_RESTRICT out_delta = out.delta.data();
    double* PRICER_RESTRICT out_gamma = out.gamma.data();
    double* PRICER_RESTRICT out_vega = out.vega.data();
    double* PRICER_RESTRICT out_theta = out.theta.data();
    double* PRICER_RESTRICT out_rho = out.rho.data();

    for (std::size_t i = 0; i < in.padded_n; i += kStrip) {
        bs_price_and_greeks_strip<Type>(
            spot + i, strike + i, rate + i, div_yield + i, vol + i, tau + i,
            out_price + i, out_delta + i, out_gamma + i,
            out_vega + i, out_theta + i, out_rho + i);
    }
}

template <OptionType Type>
void implied_vol_chain_impl(const OptionChainSoA& in,
                            const double* PRICER_RESTRICT market_prices,
                            double* PRICER_RESTRICT out_iv) noexcept {
    if (in.count == 0) {
        return;
    }
    const double* PRICER_RESTRICT spot = in.spot.data();
    const double* PRICER_RESTRICT strike = in.strike.data();
    const double* PRICER_RESTRICT rate = in.rate.data();
    const double* PRICER_RESTRICT div_yield = in.div_yield.data();
    const double* PRICER_RESTRICT tau = in.tau.data();

    const std::size_t full = in.count & ~(kIvStrip - 1);
    for (std::size_t i = 0; i < full; i += kIvStrip) {
        implied_vol_strip8<Type>(spot + i, strike + i, rate + i,
                                 div_yield + i, tau + i, market_prices + i, out_iv + i);
    }
    if (full < in.count) {
        const std::size_t rem = in.count - full;
        alignas(64) double mp_tmp[kIvStrip]{};
        for (std::size_t k = 0; k < rem; ++k) {
            mp_tmp[k] = market_prices[full + k];
        }
        alignas(64) double iv_tmp[kIvStrip];
        implied_vol_strip8<Type>(spot + full, strike + full, rate + full,
                                 div_yield + full, tau + full, mp_tmp, iv_tmp);
        for (std::size_t k = 0; k < rem; ++k) {
            out_iv[full + k] = iv_tmp[k];
        }
    }
}

} // namespace

AlignedBuffer::AlignedBuffer(std::size_t count) noexcept : size_(count) {
    if (count == 0) {
        return;
    }
    const std::size_t raw_bytes = count * sizeof(double);
    const std::size_t padded_bytes = (raw_bytes + (kAlignment - 1)) & ~(kAlignment - 1);
#if defined(_WIN32)
    ptr_ = static_cast<double*>(_aligned_malloc(padded_bytes, kAlignment));
#else
    ptr_ = static_cast<double*>(std::aligned_alloc(kAlignment, padded_bytes));
#endif
    if (ptr_ != nullptr) {
        std::memset(ptr_, 0, padded_bytes);
    } else {
        size_ = 0;
    }
}

AlignedBuffer::~AlignedBuffer() noexcept {
    reset();
}

void AlignedBuffer::reset() noexcept {
    if (ptr_ != nullptr) {
#if defined(_WIN32)
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
        size_ = 0;
    }
}

void AlignedBuffer::fill(double value) noexcept {
    for (std::size_t i = 0; i < size_; ++i) {
        ptr_[i] = value;
    }
}

OptionChainSoA::OptionChainSoA(std::size_t n) noexcept
    : spot(round_up_strip(n)),
      strike(round_up_strip(n)),
      rate(round_up_strip(n)),
      div_yield(round_up_strip(n)),
      vol(round_up_strip(n)),
      tau(round_up_strip(n)),
      count(n),
      padded_n(round_up_strip(n)) {
    if (is_allocated()) {
        for (std::size_t i = count; i < padded_n; ++i) {
            spot[i] = 100.0;
            strike[i] = 100.0;
            rate[i] = 0.0;
            div_yield[i] = 0.0;
            vol[i] = 0.2;
            tau[i] = 1.0;
        }
    }
}

ChainGreeksSoA::ChainGreeksSoA(std::size_t n) noexcept
    : price(round_up_strip(n)),
      delta(round_up_strip(n)),
      gamma(round_up_strip(n)),
      vega(round_up_strip(n)),
      theta(round_up_strip(n)),
      rho(round_up_strip(n)),
      count(n),
      padded_n(round_up_strip(n)) {}

double black_scholes_price(OptionType type, double S, double K, double r,
                           double q, double sigma, double tau) noexcept {
    if (type == OptionType::Call) {
        return black_scholes_price_ad<OptionType::Call>(S, K, r, q, sigma, tau);
    }
    return black_scholes_price_ad<OptionType::Put>(S, K, r, q, sigma, tau);
}

GreeksResult black_scholes_greeks(OptionType type, double S, double K, double r,
                                  double q, double sigma, double tau) noexcept {
    constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;

    if (tau <= 0.0) {
        if (type == OptionType::Call) {
            return GreeksResult{
                .price = S > K ? (S - K) : 0.0,
                .delta = S > K ? 1.0 : 0.0,
                .gamma = 0.0,
                .vega = 0.0,
                .theta = 0.0,
                .rho = 0.0,
            };
        }
        return GreeksResult{
            .price = K > S ? (K - S) : 0.0,
            .delta = K > S ? -1.0 : 0.0,
            .gamma = 0.0,
            .vega = 0.0,
            .theta = 0.0,
            .rho = 0.0,
        };
    }

    const double disc_r = std::exp(-r * tau);
    const double disc_q = std::exp(-q * tau);
    const double s_dq = S * disc_q;
    const double k_dr = K * disc_r;

    if (sigma <= 0.0) {
        if (type == OptionType::Call) {
            const bool itm = s_dq > k_dr;
            return GreeksResult{
                .price = itm ? (s_dq - k_dr) : 0.0,
                .delta = itm ? disc_q : 0.0,
                .gamma = 0.0,
                .vega = 0.0,
                .theta = itm ? (q * s_dq - r * k_dr) : 0.0,
                .rho = itm ? (k_dr * tau) : 0.0,
            };
        }
        const bool itm = k_dr > s_dq;
        return GreeksResult{
            .price = itm ? (k_dr - s_dq) : 0.0,
            .delta = itm ? -disc_q : 0.0,
            .gamma = 0.0,
            .vega = 0.0,
            .theta = itm ? (r * k_dr - q * s_dq) : 0.0,
            .rho = itm ? (-k_dr * tau) : 0.0,
        };
    }

    const double sqrt_t = std::sqrt(tau);
    const double vol_sqrt_t = sigma * sqrt_t;
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / vol_sqrt_t;
    const double d2 = d1 - vol_sqrt_t;
    const double phi_d1 = kInvSqrt2Pi * std::exp(-0.5 * d1 * d1);

    const double gamma = (disc_q * phi_d1) / (S * vol_sqrt_t);
    const double vega = s_dq * phi_d1 * sqrt_t;
    const double theta_diff = -0.5 * (s_dq * phi_d1 * sigma) / sqrt_t;

    if (type == OptionType::Call) {
        const double nd1 = norm_cdf(d1);
        const double nd2 = norm_cdf(d2);
        return GreeksResult{
            .price = s_dq * nd1 - k_dr * nd2,
            .delta = disc_q * nd1,
            .gamma = gamma,
            .vega = vega,
            .theta = theta_diff - r * k_dr * nd2 + q * s_dq * nd1,
            .rho = k_dr * tau * nd2,
        };
    }
    const double n_neg_d1 = norm_cdf(-d1);
    const double n_neg_d2 = norm_cdf(-d2);
    return GreeksResult{
        .price = k_dr * n_neg_d2 - s_dq * n_neg_d1,
        .delta = -disc_q * n_neg_d1,
        .gamma = gamma,
        .vega = vega,
        .theta = theta_diff + r * k_dr * n_neg_d2 - q * s_dq * n_neg_d1,
        .rho = -k_dr * tau * n_neg_d2,
    };
}

double black_scholes_implied_vol(OptionType type, double S, double K, double r,
                                 double q, double tau, double market_price) noexcept {
    alignas(64) double s_arr[kIvStrip]  = {S, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    alignas(64) double k_arr[kIvStrip]  = {K, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    alignas(64) double r_arr[kIvStrip]  = {r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    alignas(64) double q_arr[kIvStrip]  = {q, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    alignas(64) double t_arr[kIvStrip]  = {tau, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    alignas(64) double mp_arr[kIvStrip] = {market_price, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    alignas(64) double out[kIvStrip];

    if (type == OptionType::Call) {
        implied_vol_strip8<OptionType::Call>(s_arr, k_arr, r_arr, q_arr, t_arr, mp_arr, out);
    } else {
        implied_vol_strip8<OptionType::Put>(s_arr, k_arr, r_arr, q_arr, t_arr, mp_arr, out);
    }
    return out[0];
}

void price_chain(OptionType type, const OptionChainSoA& in,
                 double* PRICER_RESTRICT out_price) noexcept {
    if (type == OptionType::Call) {
        price_chain_impl<OptionType::Call>(in, out_price);
    } else {
        price_chain_impl<OptionType::Put>(in, out_price);
    }
}

void price_chain(OptionType type, const OptionChainSoA& in,
                 AlignedBuffer& out_price) noexcept {
    if (type == OptionType::Call) {
        price_chain_aligned_impl<OptionType::Call>(in, out_price);
    } else {
        price_chain_aligned_impl<OptionType::Put>(in, out_price);
    }
}

void price_and_greeks_chain(OptionType type, const OptionChainSoA& in,
                            ChainGreeksSoA& out) noexcept {
    if (type == OptionType::Call) {
        price_and_greeks_chain_impl<OptionType::Call>(in, out);
    } else {
        price_and_greeks_chain_impl<OptionType::Put>(in, out);
    }
}

void implied_vol_chain(OptionType type, const OptionChainSoA& in,
                       const double* PRICER_RESTRICT market_prices,
                       double* PRICER_RESTRICT out_iv) noexcept {
    if (type == OptionType::Call) {
        implied_vol_chain_impl<OptionType::Call>(in, market_prices, out_iv);
    } else {
        implied_vol_chain_impl<OptionType::Put>(in, market_prices, out_iv);
    }
}

} // namespace pricer

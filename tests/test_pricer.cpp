#include "check.h"

#include "pricer/pricer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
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
#include <pthread.h>
#include <sched.h>
#endif

namespace {

using namespace pricer;

// Maps IEEE-754 sign-magnitude bits to monotonic unsigned order for ULP distance.
std::uint64_t ulp_distance(double a, double b) noexcept {
    if (a == b) return 0;
    auto to_ordered = [](double x) noexcept -> std::uint64_t {
        const auto bits = std::bit_cast<std::uint64_t>(x);
        return (bits & (1ULL << 63)) ? (~bits + 1ULL) : (bits | (1ULL << 63));
    };
    const std::uint64_t oa = to_ordered(a);
    const std::uint64_t ob = to_ordered(b);
    return oa > ob ? (oa - ob) : (ob - oa);
}

void test_toolchain() {
    std::printf("== Toolchain & Strip Configuration ==\n");

    constexpr long cxx_std = __cplusplus;
    check::is_true("cxx23_or_newer", cxx_std >= 202302L);
    check::is_true("strip_width_is_64", kStrip == 64);

#if defined(PRICER_FAST_TESTS)
    std::printf("note: PRICER_FAST_TESTS is enabled\n");
#endif
}

void test_types_and_validation() {
    std::printf("\n== Types & Parameter Validation ==\n");

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -pinf;

    {
        auto ok = MarketParams::create(100.0, -0.015, 0.20, 1.0, -0.005);
        check::is_true("market_neg_r_q_valid", ok.has_value() && ok->r == -0.015 && ok->q == -0.005);
        auto z_vol = MarketParams::create(100.0, 0.0, 0.0, 0.5, 0.02);
        check::is_true("market_zero_sigma_valid", z_vol.has_value() && z_vol->sigma == 0.0 && z_vol->q == 0.02);
    }

    check::is_true("market_s0_zero",
        !MarketParams::create(0.0, 0.05, 0.2, 1.0).has_value() &&
        MarketParams::create(0.0, 0.05, 0.2, 1.0).error() == ValidationError::NonPositiveSpot);
    check::is_true("market_s0_nan",
        MarketParams::create(qnan, 0.05, 0.2, 1.0).error() == ValidationError::NonPositiveSpot);
    check::is_true("market_s0_inf",
        MarketParams::create(pinf, 0.05, 0.2, 1.0).error() == ValidationError::NonPositiveSpot);
    check::is_true("market_r_nan",
        MarketParams::create(100.0, qnan, 0.2, 1.0).error() == ValidationError::InvalidRate);
    check::is_true("market_r_ninf",
        MarketParams::create(100.0, ninf, 0.2, 1.0).error() == ValidationError::InvalidRate);
    check::is_true("market_sigma_neg",
        MarketParams::create(100.0, 0.05, -0.01, 1.0).error() == ValidationError::NegativeVolatility);
    check::is_true("market_sigma_nan",
        MarketParams::create(100.0, 0.05, qnan, 1.0).error() == ValidationError::NegativeVolatility);
    check::is_true("market_T_zero",
        MarketParams::create(100.0, 0.05, 0.2, 0.0).error() == ValidationError::NonPositiveMaturity);
    check::is_true("market_T_inf",
        MarketParams::create(100.0, 0.05, 0.2, pinf).error() == ValidationError::NonPositiveMaturity);
    check::is_true("market_q_nan",
        MarketParams::create(100.0, 0.05, 0.2, 1.0, qnan).error() == ValidationError::InvalidDividendYield);
    check::is_true("market_q_inf",
        MarketParams::create(100.0, 0.05, 0.2, 1.0, pinf).error() == ValidationError::InvalidDividendYield);

    check::is_true("euro_spec_bad_strike_zero",
        EuropeanSpec::create(OptionType::Call, 0.0).error() == ValidationError::NonPositiveStrike);
    check::is_true("euro_spec_bad_strike_nan",
        EuropeanSpec::create(OptionType::Put, qnan).error() == ValidationError::NonPositiveStrike);
    check::is_true("euro_spec_valid",
        EuropeanSpec::create(OptionType::Call, 100.0).has_value());
}

void test_portable_math() {
    std::printf("\n== Strip-Mined Portable Math Kernels ==\n");
    constexpr std::size_t N = 100'000;
    std::vector<double> in(N);
    std::vector<double> out(N);
    std::vector<double> out2(N);

    {
        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = -50.0 + 100.0 * t;
        }
        exp_batch(in.data(), out.data(), N);

        double max_rel = 0.0;
        std::uint64_t max_ulp = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const double ref = std::exp(in[i]);
            const double rel = std::fabs(out[i] - ref) / ref;
            max_rel = std::max(max_rel, rel);
            max_ulp = std::max(max_ulp, ulp_distance(out[i], ref));
        }
        std::printf("  exp_batch [-50, 50]: max_rel = %.3e, max_ulp = %llu\n",
                    max_rel, static_cast<unsigned long long>(max_ulp));
        check::is_true("exp_batch_rel_lt_1e-15", max_rel < 1e-15);
        check::is_true("exp_batch_ulp_le_4", max_ulp <= 4);

        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = -708.396 + (709.08 + 708.396) * t;
        }
        exp_batch(in.data(), out.data(), N);
        bool all_finite = true;
        for (std::size_t i = 0; i < N; ++i) {
            if (!std::isfinite(out[i]) || out[i] <= 0.0) {
                all_finite = false;
            }
        }
        check::is_true("exp_batch_finite_wide_range", all_finite);

        const double edge_in[5] = {-1000.0, -708.396, 0.0, 1000.0, 709.08};
        double edge_out[5]{};
        exp_batch(edge_in, edge_out, 5);
        check::is_true("exp_batch_clamp_neg1000",
            std::isfinite(edge_out[0]) && edge_out[0] > 0.0 && edge_out[0] == edge_out[1]);
        check::is_true("exp_batch_zero_exact", edge_out[2] == 1.0);
        check::is_true("exp_batch_clamp_pos1000",
            std::isfinite(edge_out[3]) && edge_out[3] == edge_out[4]);
    }

    {
        const double log_lo = std::log(0x1.0p-53);
        const double log_hi = std::log(1e12);
        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = std::exp(log_lo + (log_hi - log_lo) * t);
        }
        log_batch(in.data(), out.data(), N);

        double max_rel = 0.0;
        std::uint64_t max_ulp = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const double ref = std::log(in[i]);
            if (std::fabs(in[i] - 1.0) > 1e-3) {
                const double rel = std::fabs(out[i] - ref) / std::fabs(ref);
                max_rel = std::max(max_rel, rel);
                max_ulp = std::max(max_ulp, ulp_distance(out[i], ref));
            }
        }
        std::printf("  log_batch [2^-53, 1e12]: max_rel = %.3e, max_ulp = %llu\n",
                    max_rel, static_cast<unsigned long long>(max_ulp));
        check::is_true("log_batch_rel_lt_1e-15", max_rel < 1e-15);
        check::is_true("log_batch_ulp_le_4", max_ulp <= 4);

        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = 0.5 + 1.5 * t;
        }
        log_batch(in.data(), out.data(), N);
        double max_abs_near1 = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            max_abs_near1 = std::max(max_abs_near1, std::fabs(out[i] - std::log(in[i])));
        }
        std::printf("  log_batch [0.5, 2.0]:    max_abs = %.3e\n", max_abs_near1);
        check::is_true("log_batch_near1_abs_lt_1e-15", max_abs_near1 < 1e-15);

        const double edge_in[4] = {0x1.0p-53, 1.0 - 0x1.0p-53, 1.0, 1e12};
        double edge_out[4]{};
        log_batch(edge_in, edge_out, 4);
        check::close("log_batch_edge_2m53", edge_out[0], std::log(0x1.0p-53), 1e-14);
        check::close("log_batch_edge_1m2m53", edge_out[1], std::log(1.0 - 0x1.0p-53), 1e-16);
        check::is_true("log_batch_edge_one_exact", edge_out[2] == 0.0);
        check::close("log_batch_edge_1e12", edge_out[3], std::log(1e12), 1e-14);
    }

    {
        constexpr double two_pi = 2.0 * std::numbers::pi;
        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = -two_pi + 2.0 * two_pi * t;
        }
        sincos_batch(in.data(), out.data(), out2.data(), N);

        double max_sin_abs = 0.0;
        double max_cos_abs = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            max_sin_abs = std::max(max_sin_abs, std::fabs(out[i] - std::sin(in[i])));
            max_cos_abs = std::max(max_cos_abs, std::fabs(out2[i] - std::cos(in[i])));
        }
        std::printf("  sincos_batch [-2pi, 2pi]: max_sin_abs = %.3e, max_cos_abs = %.3e\n",
                    max_sin_abs, max_cos_abs);
        check::is_true("sincos_sin_abs_lt_1e-15", max_sin_abs < 1e-15);
        check::is_true("sincos_cos_abs_lt_1e-15", max_cos_abs < 1e-15);
    }

    {
        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = -8.0 + 16.0 * t;
        }
        norm_cdf_batch(in.data(), out.data(), N);
        double max_abs = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            max_abs = std::max(max_abs, std::fabs(out[i] - norm_cdf(in[i])));
        }

        for (std::size_t i = 0; i < N; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(N - 1);
            in[i] = -20.0 + 20.0 * t;
        }
        norm_cdf_batch(in.data(), out.data(), N);
        double max_rel_left = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double ref = norm_cdf(in[i]);
            max_rel_left = std::max(max_rel_left, std::fabs(out[i] - ref) / ref);
        }
        std::printf("  norm_cdf_batch [-8, 8] abs = %.3e, [-20, 0] rel = %.3e\n",
                    max_abs, max_rel_left);
        check::is_true("norm_cdf_abs_lt_1e-14", max_abs < 1e-14);
        check::is_true("norm_cdf_left_rel_lt_1e-13", max_rel_left < 1e-13);

        const double edge_in[4] = {-50.0, 0.0, 50.0, -1e100};
        double edge[4]{};
        norm_cdf_batch(edge_in, edge, 4);
        check::is_true("norm_cdf_edge_neg50", edge[0] == 0.0);
        check::is_true("norm_cdf_edge_zero", edge[1] == 0.5);
        check::is_true("norm_cdf_edge_pos50", edge[2] == 1.0);
        check::is_true("norm_cdf_edge_huge_neg", edge[3] == 0.0);

        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double nan_exp_in[4] = {qnan, 0.0, -1000.0, 1000.0};
        const double nan_log_in[4] = {qnan, 0.0, -1.0, 1.0};
        const double nan_cdf_in[4] = {qnan, 0.0, -50.0, 50.0};
        double nan_exp[4]{}, nan_log[4]{}, nan_cdf[4]{}, nan_pdf[4]{};
        exp_batch(nan_exp_in, nan_exp, 4);
        log_batch(nan_log_in, nan_log, 4);
        norm_cdf_and_pdf_batch(nan_cdf_in, nan_cdf, nan_pdf, 4);

        check::is_true("exp_batch_propagates_nan",
            std::isnan(nan_exp[0]) && nan_exp[1] == 1.0 && std::isfinite(nan_exp[2]) && std::isfinite(nan_exp[3]));
        check::is_true("log_batch_propagates_nan_nonpos",
            std::isnan(nan_log[0]) && std::isnan(nan_log[1]) && std::isnan(nan_log[2]) && nan_log[3] == 0.0);
        check::is_true("norm_cdf_pdf_propagates_nan",
            std::isnan(nan_cdf[0]) && std::isnan(nan_pdf[0]) &&
            nan_cdf[1] == 0.5 && nan_cdf[2] == 0.0 && nan_cdf[3] == 1.0);
    }
}

void test_xoshiro_and_box_muller() {
    std::printf("\n== Xoshiro256++ 64-Lane Strip & Box-Muller ==\n");

    {
        constexpr std::uint64_t seed = 123456789ULL;
        constexpr std::uint64_t chunk_id = 7ULL;
        ChunkRng vec_rng = ChunkRng::from_chunk(seed, chunk_id);

        std::array<Xoshiro256PlusPlus, kStrip> scalar_rngs;
        for (std::size_t i = 0; i < kStrip; ++i) {
            scalar_rngs[i] = Xoshiro256PlusPlus(
                seed ^ mix64(chunk_id * static_cast<std::uint64_t>(kStrip) + static_cast<std::uint64_t>(i)));
        }

        bool bits_match = true;
        bool u01_match = true;
        alignas(64) std::uint64_t v_words[kStrip];
        alignas(64) double v_u01[kStrip];

        for (int step = 0; step < 500; ++step) {
            vec_rng.next_u64(v_words);
            for (std::size_t lane = 0; lane < kStrip; ++lane) {
                if (v_words[lane] != scalar_rngs[lane].next()) {
                    bits_match = false;
                }
            }
            vec_rng.next_uniform_open01(v_u01);
            for (std::size_t lane = 0; lane < kStrip; ++lane) {
                const double su = scalar_rngs[lane].next_uniform_open01();
                if (std::bit_cast<std::uint64_t>(v_u01[lane]) != std::bit_cast<std::uint64_t>(su)) {
                    u01_match = false;
                }
                if (!(v_u01[lane] > 0.0 && v_u01[lane] < 1.0)) {
                    u01_match = false;
                }
            }
        }
        check::is_true("xoshiro_strip64_bit_exact_u64", bits_match);
        check::is_true("xoshiro_strip64_bit_exact_u01", u01_match);
    }

    {
        Xoshiro256PlusPlus a({1ULL, 2ULL, 3ULL, 4ULL});
        Xoshiro256PlusPlus b({1ULL, 2ULL, 3ULL, 4ULL});
        for (int i = 0; i < 17; ++i) (void)a.next();
        a.jump();
        b.jump();
        for (int i = 0; i < 17; ++i) (void)b.next();
        check::is_true("xoshiro_jump_commutes_next", a.s == b.s);

        Xoshiro256PlusPlus c({0x123456789abcdef0ULL, 0xfedcba9876543210ULL, 0x0f0f0f0f0f0f0f0fULL, 0xaaaaaaaaaaaaaaaaULL});
        Xoshiro256PlusPlus d = c;
        c.jump();
        c.long_jump();
        d.long_jump();
        d.jump();
        check::is_true("xoshiro_long_jump_commutes", c.s == d.s);

        Xoshiro256PlusPlus x({0x1111111111111111ULL, 0x2222222222222222ULL, 0x3333333333333333ULL, 0x4444444444444444ULL});
        Xoshiro256PlusPlus y({0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL, 0x0123456789abcdefULL});
        Xoshiro256PlusPlus xy({x.s[0] ^ y.s[0], x.s[1] ^ y.s[1], x.s[2] ^ y.s[2], x.s[3] ^ y.s[3]});
        x.jump();
        y.jump();
        xy.jump();
        const bool jump_linear =
            (xy.s[0] == (x.s[0] ^ y.s[0])) && (xy.s[1] == (x.s[1] ^ y.s[1])) &&
            (xy.s[2] == (x.s[2] ^ y.s[2])) && (xy.s[3] == (x.s[3] ^ y.s[3]));
        check::is_true("xoshiro_jump_gf2_linear", jump_linear);

        x.long_jump();
        y.long_jump();
        xy.long_jump();
        const bool lj_linear =
            (xy.s[0] == (x.s[0] ^ y.s[0])) && (xy.s[1] == (x.s[1] ^ y.s[1])) &&
            (xy.s[2] == (x.s[2] ^ y.s[2])) && (xy.s[3] == (x.s[3] ^ y.s[3]));
        check::is_true("xoshiro_long_jump_gf2_linear", lj_linear);

        Xoshiro256PlusPlus ref({1ULL, 0ULL, 0ULL, 0ULL});
        check::is_true("xoshiro_first_output_exact", ref.next() == ((1ULL << 23) + 1ULL));
        Xoshiro256PlusPlus zstate({0ULL, 0ULL, 0ULL, 0ULL});
        zstate.jump();
        zstate.long_jump();
        check::is_true("xoshiro_zero_invariant",
            zstate.s[0] == 0 && zstate.s[1] == 0 && zstate.s[2] == 0 && zstate.s[3] == 0);
    }

    {
        const std::uint64_t extreme_bits[4] = {
            0ULL,
            ~0ULL,
            1ULL << 12,
            1ULL << 63,
        };
        double u[4]{};
        ChunkRng::bits_to_open01_batch(extreme_bits, u, 4);
        check::is_true("u01_zero_bits_strictly_pos", u[0] == 0x1.0p-53 && u[0] > 0.0);
        check::is_true("u01_allones_strictly_lt1", u[1] == (1.0 - 0x1.0p-53) && u[1] < 1.0);
        check::is_true("u01_symmetric_endpoints", (u[0] + u[1]) == 1.0);
        check::is_true("u01_interior_open01", u[2] > 0.0 && u[2] < 1.0 && u[3] > 0.0 && u[3] < 1.0);
    }

    {
        constexpr double u1_ext = 0x1.0p-53;
        const double u1_vals[4] = {u1_ext, u1_ext, u1_ext, u1_ext};
        const double u2_vals[4] = {0.0, 0.125, 0.37, 1.0 - 0x1.0p-53};
        double out0[4]{}, out1[4]{};
        ChunkRng::box_muller_from_uniforms(u1_vals, u2_vals, out0, out1, 4);

        double max_err = 0.0;
        bool all_ok = true;
        const double r_ref = std::sqrt(-2.0 * std::log(u1_ext));
        for (int k = 0; k < 4; ++k) {
            const double th = 2.0 * std::numbers::pi * u2_vals[k];
            const double ref0 = r_ref * std::cos(th);
            const double ref1 = r_ref * std::sin(th);
            if (!std::isfinite(out0[k]) || !std::isfinite(out1[k])) all_ok = false;
            max_err = std::max(max_err, std::fabs(out0[k] - ref0));
            max_err = std::max(max_err, std::fabs(out1[k] - ref1));
        }
        std::printf("  BoxMuller extreme u1=2^-53: |Z|=%.5f, max_err=%.3e\n", r_ref, max_err);
        check::is_true("box_muller_extreme_finite", all_ok && std::fabs(out0[0] - r_ref) < 1e-14);
        check::is_true("box_muller_extreme_lt_1e-14", max_err < 1e-14);
    }

    {
        constexpr std::size_t kSamples = 1'000'000;
        constexpr int kBins = 20;
        std::array<std::size_t, kBins> bins{};
        std::size_t tail_gt3 = 0;
        std::size_t tail_gt4 = 0;

        double sum1 = 0.0, sum2 = 0.0, sum3 = 0.0, sum4 = 0.0;
        ChunkRng rng = ChunkRng::from_chunk(42ULL, 0ULL);
        alignas(64) double buf[2 * kStrip];

        std::size_t count = 0;
        while (count < kSamples) {
            rng.next_normals_pair(buf, buf + kStrip);
            const std::size_t take = std::min(2 * kStrip, kSamples - count);
            for (std::size_t k = 0; k < take; ++k) {
                const double z = buf[k];
                const double z2 = z * z;
                sum1 += z;
                sum2 += z2;
                sum3 += z2 * z;
                sum4 += z2 * z2;

                const double az = std::fabs(z);
                if (az > 3.0) ++tail_gt3;
                if (az > 4.0) ++tail_gt4;

                const double u = norm_cdf(z);
                int b = static_cast<int>(u * static_cast<double>(kBins));
                if (b < 0) b = 0;
                if (b >= kBins) b = kBins - 1;
                ++bins[static_cast<std::size_t>(b)];
            }
            count += take;
        }

        const double dn = static_cast<double>(kSamples);
        const double mean = sum1 / dn;
        const double m2 = sum2 / dn - mean * mean;
        const double m3 = sum3 / dn - 3.0 * mean * (sum2 / dn) + 2.0 * mean * mean * mean;
        const double m4 = sum4 / dn - 4.0 * mean * (sum3 / dn)
                        + 6.0 * mean * mean * (sum2 / dn) - 3.0 * mean * mean * mean * mean;
        const double sd = std::sqrt(m2);
        const double skew = m3 / (sd * sd * sd);
        const double kurt = m4 / (m2 * m2);

        const double expected = dn / static_cast<double>(kBins);
        double chi2 = 0.0;
        for (std::size_t c : bins) {
            const double diff = static_cast<double>(c) - expected;
            chi2 += (diff * diff) / expected;
        }

        const double p3_exact = 2.0 * norm_cdf(-3.0);
        const double p4_exact = 2.0 * norm_cdf(-4.0);
        const double p3_emp = static_cast<double>(tail_gt3) / dn;
        const double p4_emp = static_cast<double>(tail_gt4) / dn;
        const double se3 = std::sqrt(p3_exact * (1.0 - p3_exact) / dn);
        const double se4 = std::sqrt(p4_exact * (1.0 - p4_exact) / dn);

        std::printf("  BoxMuller (N=1M): mean=%+.5f var=%.5f skew=%+.5f kurt=%.5f chi2_19=%.2f\n",
                    mean, m2, skew, kurt, chi2);
        check::close("bm_mean_4sigma", mean, 0.0, 0.004);
        check::close("bm_var_4sigma", m2, 1.0, 0.0057);
        check::close("bm_skew_4sigma", skew, 0.0, 0.0098);
        check::close("bm_kurt_4sigma", kurt, 3.0, 0.0196);
        check::is_true("bm_chi2_lt_48", chi2 < 48.0);
        check::within_se("bm_tail_gt3", p3_emp, se3, p3_exact, 4.0);
        check::within_se("bm_tail_gt4", p4_emp, se4, p4_exact, 4.0);
    }
}

template <typename T>
T test_composite_fn(T s, T sigma, T r, double K, double tau) noexcept {
    using std::exp;
    using std::log;
    using std::sqrt;
    const T sqrt_t = sqrt(T(tau));
    const T vol_sqrt_t = sigma * sqrt_t;
    const T d1 = (log(s / K) + (r + 0.5 * sigma * sigma) * tau) / vol_sqrt_t;
    const T d2 = d1 - vol_sqrt_t;
    return s * norm_cdf(d1) - K * exp(-r * tau) * norm_cdf(d2);
}

void test_dual_and_jet() {
    std::printf("\n== Scalar Dual & Jet Automatic Differentiation ==\n");

    constexpr double K = 100.0;
    constexpr double tau = 1.25;
    auto central_fd4 = [](auto fn, double x, double h) noexcept -> double {
        return (-fn(x + 2.0 * h) + 8.0 * fn(x + h) - 8.0 * fn(x - h) + fn(x - 2.0 * h))
               / (12.0 * h);
    };
    constexpr double h_s = 1e-3;
    constexpr double h_v = 1e-4;
    constexpr double h_r = 1e-4;

    {
        constexpr double s0 = 105.0;
        constexpr double sig = 0.23;
        constexpr double r0 = 0.045;

        const double fd_s = central_fd4([&](double s) { return test_composite_fn(s, sig, r0, K, tau); }, s0, h_s);
        const double fd_v = central_fd4([&](double v) { return test_composite_fn(s0, v, r0, K, tau); }, sig, h_v);
        const double fd_r = central_fd4([&](double r) { return test_composite_fn(s0, sig, r, K, tau); }, r0, h_r);

        const auto ds = test_composite_fn(Dual<double>::variable(s0), Dual<double>::constant(sig), Dual<double>::constant(r0), K, tau);
        const auto dv = test_composite_fn(Dual<double>::constant(s0), Dual<double>::variable(sig), Dual<double>::constant(r0), K, tau);
        const auto dr = test_composite_fn(Dual<double>::constant(s0), Dual<double>::constant(sig), Dual<double>::variable(r0), K, tau);

        const double sqrt_t = std::sqrt(tau);
        const double d1 = (std::log(s0 / K) + (r0 + 0.5 * sig * sig) * tau) / (sig * sqrt_t);
        const double d2 = d1 - sig * sqrt_t;
        const double phi_d1 = std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::numbers::pi);
        const double exact_delta = norm_cdf(d1);
        const double exact_vega  = s0 * phi_d1 * sqrt_t;
        const double exact_rho   = K * tau * std::exp(-r0 * tau) * norm_cdf(d2);

        check::close("dual_double_val", ds.val, test_composite_fn(s0, sig, r0, K, tau), 1e-13);
        check::close("dual_double_dS_fd", ds.d, fd_s, 1e-9);
        check::close("dual_double_dSigma_fd", dv.d, fd_v, 1e-9);
        check::close("dual_double_dR_fd", dr.d, fd_r, 1e-9);
        check::close("dual_double_dS_exact", ds.d, exact_delta, 1e-13);
        check::close("dual_double_dSigma_exact", dv.d, exact_vega, 1e-12);
        check::close("dual_double_dR_exact", dr.d, exact_rho, 1e-12);

        const auto itm = max(Dual<double>::variable(110.0) - K, 0.0);
        const auto otm = max(Dual<double>::variable(90.0) - K, 0.0);
        check::close("dual_double_max_itm_d", itm.d, 1.0, 1e-15);
        check::close("dual_double_max_otm_d", otm.d, 0.0, 1e-15);
    }

    {
        const double spots[4] = {80.0, 95.0, 105.0, 130.0};
        const double sigs[4]  = {0.15, 0.25, 0.30, 0.40};
        const double rates[4] = {-0.01, 0.02, 0.05, 0.08};

        double max_jet_err = 0.0;
        for (int k = 0; k < 4; ++k) {
            const auto jet = test_composite_fn(
                Jet<double, 3>::variable<0>(spots[k]),
                Jet<double, 3>::variable<1>(sigs[k]),
                Jet<double, 3>::variable<2>(rates[k]),
                K, tau);
            const double ref = test_composite_fn(spots[k], sigs[k], rates[k], K, tau);
            const double fd0 = central_fd4([&](double s) { return test_composite_fn(s, sigs[k], rates[k], K, tau); }, spots[k], h_s);
            const double fd1 = central_fd4([&](double v) { return test_composite_fn(spots[k], v, rates[k], K, tau); }, sigs[k], h_v);
            const double fd2 = central_fd4([&](double r) { return test_composite_fn(spots[k], sigs[k], r, K, tau); }, rates[k], h_r);

            max_jet_err = std::max(max_jet_err, std::fabs(jet.val - ref));
            max_jet_err = std::max(max_jet_err, std::fabs(jet.d[0] - fd0));
            max_jet_err = std::max(max_jet_err, std::fabs(jet.d[1] - fd1));
            max_jet_err = std::max(max_jet_err, std::fabs(jet.d[2] - fd2));
        }
        std::printf("  Jet<double,3> max_err = %.3e\n", max_jet_err);
        check::is_true("jet_double_3_lt_1e-9", max_jet_err < 1e-9);

        bool max_ok = true;
        const double want_val[4] = {0.0, 0.0, 5.0, 30.0};
        const double want_d0[4]  = {0.0, 0.0, 1.0, 1.0};
        for (int k = 0; k < 4; ++k) {
            const auto payoff = max(Jet<double, 3>::variable<0>(spots[k]) - K, 0.0);
            max_ok = max_ok && (payoff.val == want_val[k]) && (payoff.d[0] == want_d0[k]);
        }
        check::is_true("jet_double_max_kink", max_ok);
    }
}

void test_black_scholes_oracle() {
    std::printf("\n== Black-Scholes Closed-Form Oracle, Parity & AD Verification ==\n");

    {
        constexpr std::size_t N = 1024;
        Xoshiro256PlusPlus rng(0x31415926ULL);

        double max_pcp = 0.0, max_delta_par = 0.0, max_gamma_eq = 0.0;
        double max_vega_eq = 0.0, max_theta_par = 0.0, max_rho_par = 0.0;
        double max_jet_err = 0.0, max_dual_theta_err = 0.0;
        double max_fd_err = 0.0;

        for (std::size_t i = 0; i < N; ++i) {
            const double S = 50.0 + 150.0 * rng.next_uniform_open01();
            const double K = S * (0.60 + 0.80 * rng.next_uniform_open01());
            const double r = -0.03 + 0.12 * rng.next_uniform_open01();
            const double q = -0.01 + 0.07 * rng.next_uniform_open01();
            const double sigma = 0.08 + 0.70 * rng.next_uniform_open01();
            const double tau = 0.05 + 2.50 * rng.next_uniform_open01();

            const double pc = black_scholes_price(OptionType::Call, S, K, r, q, sigma, tau);
            const double pp = black_scholes_price(OptionType::Put,  S, K, r, q, sigma, tau);
            const GreeksResult gc = black_scholes_greeks(OptionType::Call, S, K, r, q, sigma, tau);
            const GreeksResult gp = black_scholes_greeks(OptionType::Put,  S, K, r, q, sigma, tau);

            const double disc_r = std::exp(-r * tau);
            const double disc_q = std::exp(-q * tau);
            const double fwd_parity = S * disc_q - K * disc_r;

            max_pcp = std::max(max_pcp, std::fabs((pc - pp) - fwd_parity));
            max_pcp = std::max(max_pcp, std::fabs((gc.price - gp.price) - fwd_parity));
            max_delta_par = std::max(max_delta_par, std::fabs((gc.delta - gp.delta) - disc_q));
            max_gamma_eq  = std::max(max_gamma_eq,  std::fabs(gc.gamma - gp.gamma));
            max_vega_eq   = std::max(max_vega_eq,   std::fabs(gc.vega - gp.vega));
            max_theta_par = std::max(max_theta_par,
                std::fabs((gc.theta - gp.theta) - (q * S * disc_q - r * K * disc_r)));
            max_rho_par = std::max(max_rho_par,
                std::fabs((gc.rho - gp.rho) - (K * tau * disc_r)));

            auto check_ad = [&]<OptionType Type>(const GreeksResult& g) {
                const auto jet = black_scholes_price_ad<Type>(
                    Jet<double, 3>::variable<0>(S),
                    Jet<double, 3>::constant(K),
                    Jet<double, 3>::variable<2>(r),
                    Jet<double, 3>::constant(q),
                    Jet<double, 3>::variable<1>(sigma),
                    Jet<double, 3>::constant(tau));
                const auto dt = black_scholes_price_ad<Type>(
                    Dual<double>::constant(S),
                    Dual<double>::constant(K),
                    Dual<double>::constant(r),
                    Dual<double>::constant(q),
                    Dual<double>::constant(sigma),
                    Dual<double>::variable(tau));
                max_jet_err = std::max(max_jet_err, std::fabs(g.price - jet.val));
                max_jet_err = std::max(max_jet_err, std::fabs(g.delta - jet.d[0]));
                max_jet_err = std::max(max_jet_err, std::fabs(g.vega  - jet.d[1]));
                max_jet_err = std::max(max_jet_err, std::fabs(g.rho   - jet.d[2]));
                max_dual_theta_err = std::max(max_dual_theta_err, std::fabs(g.theta - (-dt.d)));
            };
            check_ad.template operator()<OptionType::Call>(gc);
            check_ad.template operator()<OptionType::Put>(gp);

            if (i < 128) {
                const double h_g = 1.5e-4 * S;
                const double p0 = black_scholes_price(OptionType::Call, S, K, r, q, sigma, tau);
                const double pp_s = black_scholes_price(OptionType::Call, S + h_g, K, r, q, sigma, tau);
                const double pm_s = black_scholes_price(OptionType::Call, S - h_g, K, r, q, sigma, tau);
                const double fd_gamma = (pp_s - 2.0 * p0 + pm_s) / (h_g * h_g);
                max_fd_err = std::max(max_fd_err, std::fabs(gc.gamma - fd_gamma));
            }
        }

        std::printf("  Parity (N=1024): PCP=%.2e Delta=%.2e Gamma=%.2e Vega=%.2e Theta=%.2e Rho=%.2e\n",
                    max_pcp, max_delta_par, max_gamma_eq, max_vega_eq, max_theta_par, max_rho_par);
        std::printf("  AD/FD oracle:    Jet=%.2e DualTheta=%.2e FDGamma=%.2e\n",
                    max_jet_err, max_dual_theta_err, max_fd_err);

        check::is_true("bs_put_call_parity_lt_1e-12", max_pcp < 1e-12);
        check::is_true("bs_delta_parity_lt_1e-12", max_delta_par < 1e-12);
        check::is_true("bs_gamma_call_eq_put_lt_1e-12", max_gamma_eq < 1e-12);
        check::is_true("bs_vega_call_eq_put_lt_1e-12", max_vega_eq < 1e-12);
        check::is_true("bs_theta_parity_lt_1e-12", max_theta_par < 1e-12);
        check::is_true("bs_rho_parity_lt_1e-12", max_rho_par < 1e-12);
        check::is_true("bs_greeks_vs_jet_lt_1e-12", max_jet_err < 1e-12);
        check::is_true("bs_theta_vs_dual_lt_1e-12", max_dual_theta_err < 1e-12);
        check::is_true("bs_gamma_vs_fd_lt_1e-7", max_fd_err < 1e-7);
    }

    {
        // Degenerate boundaries: tau = 0 and sigma = 0.
        const GreeksResult c_exp = black_scholes_greeks(OptionType::Call, 120.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        const GreeksResult p_exp = black_scholes_greeks(OptionType::Put,   80.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        check::close("bs_tau0_call_itm", c_exp.price, 20.0, 1e-14);
        check::close("bs_tau0_call_delta", c_exp.delta, 1.0, 1e-14);
        check::close("bs_tau0_put_itm", p_exp.price, 20.0, 1e-14);
        check::close("bs_tau0_put_delta", p_exp.delta, -1.0, 1e-14);

        const GreeksResult c_zv = black_scholes_greeks(OptionType::Call, 110.0, 100.0, 0.05, 0.02, 0.0, 1.0);
        const double expected_zv = 110.0 * std::exp(-0.02) - 100.0 * std::exp(-0.05);
        check::close("bs_sigma0_call_price", c_zv.price, expected_zv, 1e-13);
        check::close("bs_sigma0_call_delta", c_zv.delta, std::exp(-0.02), 1e-13);
        check::close("bs_sigma0_call_gamma", c_zv.gamma, 0.0, 1e-15);
    }
}

void test_stats_and_european() {
    std::printf("\n== Chunk Stats, Partial-Chunk Tails, European GBM MC & 5-Greeks ==\n");

    {
        auto verify_vs_welford = [](const char* label, const std::vector<double>& samples,
                                    std::size_t chunk_size) {
            double w_mean = 0.0;
            double w_m2 = 0.0;
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const double x = samples[i];
                const double delta = x - w_mean;
                w_mean += delta / static_cast<double>(i + 1);
                w_m2 += delta * (x - w_mean);
            }
            const double w_var = w_m2 / static_cast<double>(samples.size() - 1);

            std::vector<WorkerAccum> chunks;
            for (std::size_t start = 0; start < samples.size(); start += chunk_size) {
                const std::size_t end = std::min(samples.size(), start + chunk_size);
                ChunkAccum ca;
                std::size_t i = start;
                while (i + kStrip <= end) {
                    ca.add_full_strip(samples.data() + i);
                    i += kStrip;
                }
                if (i < end) {
                    ca.add_partial(samples.data() + i, end - i);
                }
                chunks.push_back(ca.finalize());
            }
            const PricingResult res = reduce_chunks(chunks);
            const double mean_rel = std::fabs(res.price - w_mean) / std::max(1.0, std::fabs(w_mean));
            const double var_rel = std::fabs(res.variance - w_var) / std::max(1e-12, w_var);
            std::printf("  %-26s mean_rel=%.2e  var_rel=%.2e\n", label, mean_rel, var_rel);
            check::is_true(label, res.paths == samples.size() && mean_rel < 1e-11 && var_rel < 1e-11);
        };

        Xoshiro256PlusPlus rng(0x57A75ULL);
        std::vector<double> normal_s(10'003);
        std::vector<double> cancel_s(10'003);
        for (std::size_t i = 0; i < normal_s.size(); ++i) {
            const double u = rng.next_uniform_open01() - 0.5;
            normal_s[i] = 10.0 + 3.5 * u;
            cancel_s[i] = 10'000.0 + 1.0 * u;
        }
        verify_vs_welford("chan_normal_vs_welford", normal_s, 1024);
        verify_vs_welford("chan_cancel_vs_welford", cancel_s, 777);

        ChunkAccum nan_ca;
        nan_ca.add_scalar(1.0);
        nan_ca.add_scalar(std::numeric_limits<double>::quiet_NaN());
        nan_ca.add_scalar(2.0);
        const WorkerAccum nan_w = nan_ca.finalize();
        const PricingResult nan_pr = to_pricing_result(nan_w);
        check::is_true("chunk_accum_preserves_nan_m2",
            std::isnan(nan_w.mean) && std::isnan(nan_w.m2) && std::isnan(nan_pr.std_error));
    }

    {
        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
        const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
        const double bs_ref = black_scholes_price(OptionType::Call, 100.0, 100.0, 0.05, 0.0, 0.20, 1.0);

        SimConfig bad_paths{};
        bad_paths.paths = 1;
        check::is_true("mc_std_rejects_paths_1",
            price_gbm(mp, euro, bad_paths).error() == ValidationError::InvalidPaths);
        bad_paths.paths = 3;
        bad_paths.sampling = SamplingMode::Antithetic;
        check::is_true("mc_anti_rejects_paths_3",
            price_gbm(mp, euro, bad_paths).error() == ValidationError::InvalidPaths);

        SimConfig bad_steps{};
        bad_steps.paths = 100;
        bad_steps.steps = 0;
        bad_steps.force_multi_step = true;
        check::is_true("mc_rejects_zero_steps",
            price_gbm(mp, euro, bad_steps).error() == ValidationError::InvalidSteps);

        // Explicit non-multiple-of-128 partial-chunk tests (1-step & multi-step, std & anti, price & Greeks).
        bool partial_price_ok = true;
        bool partial_greeks_ok = true;
        for (std::size_t n : {std::size_t{2}, std::size_t{7}, std::size_t{13},
                              std::size_t{131}, std::size_t{4099}}) {
            SimConfig cfg_s{.paths = n, .steps = 8, .seed = 101, .threads = 1,
                            .sampling = SamplingMode::Standard, .force_multi_step = false};
            SimConfig cfg_sm = cfg_s;
            cfg_sm.force_multi_step = true;

            const auto r_g1 = price_gbm(mp, euro, cfg_s);
            const auto r_gm = price_gbm(mp, euro, cfg_sm);
            const auto g_g1 = price_gbm_greeks(mp, euro, cfg_s);
            const auto g_gm = price_gbm_greeks(mp, euro, cfg_sm);

            if (!r_g1.has_value() || r_g1->paths != n || !std::isfinite(r_g1->price) || !std::isfinite(r_g1->std_error)) partial_price_ok = false;
            if (!r_gm.has_value() || r_gm->paths != n || !std::isfinite(r_gm->price) || !std::isfinite(r_gm->std_error)) partial_price_ok = false;
            if (!g_g1.has_value() || g_g1->paths != n || !std::isfinite(g_g1->delta.value)) partial_greeks_ok = false;
            if (!g_gm.has_value() || g_gm->paths != n || !std::isfinite(g_gm->gamma.value)) partial_greeks_ok = false;

            if (n >= 4099) {
                if (std::fabs((r_g1->price - bs_ref) / r_g1->std_error) > 4.0) partial_price_ok = false;
            }

            if (n >= 4) {
                const std::size_t expected_anti = 2 * (n / 2);
                SimConfig cfg_a = cfg_s;
                cfg_a.sampling = SamplingMode::Antithetic;
                SimConfig cfg_am = cfg_a;
                cfg_am.force_multi_step = true;

                const auto ra_g1 = price_gbm(mp, euro, cfg_a);
                const auto ra_gm = price_gbm(mp, euro, cfg_am);
                const auto ga_g1 = price_gbm_greeks(mp, euro, cfg_a);
                const auto ga_gm = price_gbm_greeks(mp, euro, cfg_am);

                if (!ra_g1.has_value() || ra_g1->paths != expected_anti || !std::isfinite(ra_g1->price)) partial_price_ok = false;
                if (!ra_gm.has_value() || ra_gm->paths != expected_anti || !std::isfinite(ra_gm->price)) partial_price_ok = false;
                if (!ga_g1.has_value() || ga_g1->paths != expected_anti || !std::isfinite(ga_g1->gamma.value)) partial_greeks_ok = false;
                if (!ga_gm.has_value() || ga_gm->paths != expected_anti || !std::isfinite(ga_gm->theta.value)) partial_greeks_ok = false;

                if (n >= 4099) {
                    if (std::fabs((ra_g1->price - bs_ref) / ra_g1->std_error) > 4.0) partial_price_ok = false;
                }
            }
        }
        check::is_true("partial_chunk_non_mult_128_price", partial_price_ok);
        check::is_true("partial_chunk_non_mult_128_greeks", partial_greeks_ok);
    }

    {
        const std::size_t n_1step = 200'000;
#if defined(PRICER_FAST_TESTS)
        const std::size_t n_multi = 50'000;
#else
        const std::size_t n_multi = 100'000;
#endif
        const auto mp_q = *MarketParams::create(100.0, 0.05, 0.25, 1.0, 0.03);
        const auto mp_neg_r = *MarketParams::create(100.0, -0.02, 0.20, 1.5, 0.01);

        const double ref_c_q  = black_scholes_price(OptionType::Call, 100.0, 105.0, 0.05, 0.03, 0.25, 1.0);
        const double ref_p_q  = black_scholes_price(OptionType::Put,  100.0, 105.0, 0.05, 0.03, 0.25, 1.0);
        const double ref_c_nr = black_scholes_price(OptionType::Call, 100.0, 95.0, -0.02, 0.01, 0.20, 1.5);
        const double ref_p_nr = black_scholes_price(OptionType::Put,  100.0, 95.0, -0.02, 0.01, 0.20, 1.5);

        SimConfig cfg1_s{.paths = n_1step, .steps = 1, .seed = 42, .threads = 1, .sampling = SamplingMode::Standard};
        SimConfig cfg1_a = cfg1_s; cfg1_a.sampling = SamplingMode::Antithetic;
        SimConfig cfgm_a{.paths = n_multi, .steps = 64, .seed = 43, .threads = 1,
                         .sampling = SamplingMode::Antithetic, .force_multi_step = true};

        const auto call105 = *EuropeanSpec::create(OptionType::Call, 105.0);
        const auto put105  = *EuropeanSpec::create(OptionType::Put,  105.0);
        const auto call95  = *EuropeanSpec::create(OptionType::Call, 95.0);
        const auto put95   = *EuropeanSpec::create(OptionType::Put,  95.0);

        const auto rc_std   = price_gbm(mp_q, call105, cfg1_s);
        const auto rc_anti  = price_gbm(mp_q, call105, cfg1_a);
        const auto rp_anti  = price_gbm(mp_q, put105,  cfg1_a);
        const auto rc_multi = price_gbm(mp_q, call105, cfgm_a);

        check::within_se("euro_call_q_1step_std", rc_std->price, rc_std->std_error, ref_c_q, 4.0);
        check::within_se("euro_call_q_1step_anti", rc_anti->price, rc_anti->std_error, ref_c_q, 4.0);
        check::within_se("euro_put_q_1step_anti", rp_anti->price, rp_anti->std_error, ref_p_q, 4.0);
        check::within_se("euro_call_q_multistep", rc_multi->price, rc_multi->std_error, ref_c_q, 4.0);

        const auto rc_nr = price_gbm(mp_neg_r, call95, cfg1_a);
        const auto rp_nr = price_gbm(mp_neg_r, put95,  cfg1_s);
        check::within_se("euro_call_neg_r_anti", rc_nr->price, rc_nr->std_error, ref_c_nr, 4.0);
        check::within_se("euro_put_neg_r_std", rp_nr->price, rp_nr->std_error, ref_p_nr, 4.0);
    }

    {
        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
        auto ratio_at_K = [&](double K) -> double {
            const auto pay = *EuropeanSpec::create(OptionType::Call, K);
            SimConfig cs{.paths = 200'000, .steps = 1, .seed = 777, .sampling = SamplingMode::Standard};
            SimConfig ca = cs; ca.sampling = SamplingMode::Antithetic;
            const auto rs = price_gbm(mp, pay, cs);
            const auto ra = price_gbm(mp, pay, ca);
            const double r = rs->std_error / ra->std_error;
            return r * r;
        };
        const double r60 = ratio_at_K(60.0);
        const double r100 = ratio_at_K(100.0);
        const double r140 = ratio_at_K(140.0);
        std::printf("  Antithetic equal-work var_ratio: K=60: %.2fx, K=100: %.2fx, K=140: %.2fx\n",
                    r60, r100, r140);
        check::is_true("anti_var_ratio_atm_gt_1.5", r100 > 1.5);
        check::is_true("anti_var_ratio_itm_gt_15", r60 > 15.0);
        check::is_true("anti_var_ratio_monotonic", r60 > r100 && r100 > r140 && r140 > 1.0);
    }

    {
        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.02);
        const double K = 100.0;
        const GreeksResult ref_c = black_scholes_greeks(OptionType::Call, 100.0, K, 0.05, 0.02, 0.20, 1.0);
        const GreeksResult ref_p = black_scholes_greeks(OptionType::Put,  100.0, K, 0.05, 0.02, 0.20, 1.0);
        const auto call_spec = *EuropeanSpec::create(OptionType::Call, K);
        const auto put_spec  = *EuropeanSpec::create(OptionType::Put,  K);

        SimConfig cfg{.paths = 200'000, .steps = 1, .seed = 2025, .sampling = SamplingMode::Antithetic};
        const auto gc = price_gbm_greeks(mp, call_spec, cfg);
        const auto gp = price_gbm_greeks(mp, put_spec,  cfg);

        check::within_se("euro_call_mc_price", gc->price.value, gc->price.std_error, ref_c.price, 4.0);
        check::within_se("euro_call_mc_delta", gc->delta.value, gc->delta.std_error, ref_c.delta, 4.0);
        check::within_se("euro_call_mc_gamma", gc->gamma.value, gc->gamma.std_error, ref_c.gamma, 4.0);
        check::within_se("euro_call_mc_vega",  gc->vega.value,  gc->vega.std_error,  ref_c.vega,  4.0);
        check::within_se("euro_call_mc_theta", gc->theta.value, gc->theta.std_error, ref_c.theta, 4.0);
        check::within_se("euro_call_mc_rho",   gc->rho.value,   gc->rho.std_error,   ref_c.rho,   4.0);

        check::within_se("euro_put_mc_price",  gp->price.value, gp->price.std_error, ref_p.price, 4.0);
        check::within_se("euro_put_mc_delta",  gp->delta.value, gp->delta.std_error, ref_p.delta, 4.0);
        check::within_se("euro_put_mc_gamma",  gp->gamma.value, gp->gamma.std_error, ref_p.gamma, 4.0);
        check::within_se("euro_put_mc_vega",   gp->vega.value,  gp->vega.std_error,  ref_p.vega,  4.0);
        check::within_se("euro_put_mc_theta",  gp->theta.value, gp->theta.std_error, ref_p.theta, 4.0);
        check::within_se("euro_put_mc_rho",    gp->rho.value,   gp->rho.std_error,   ref_p.rho,   4.0);

        // Multi-step European 5-Greeks parity vs closed-form Black-Scholes.
#if defined(PRICER_FAST_TESTS)
        SimConfig cfg_ms{.paths = 40'000, .steps = 32, .seed = 2026,
                         .sampling = SamplingMode::Antithetic, .force_multi_step = true};
#else
        SimConfig cfg_ms{.paths = 100'000, .steps = 64, .seed = 2026,
                         .sampling = SamplingMode::Antithetic, .force_multi_step = true};
#endif
        const auto gcm = price_gbm_greeks(mp, call_spec, cfg_ms);
        check::within_se("euro_ms_call_price", gcm->price.value, gcm->price.std_error, ref_c.price, 4.0);
        check::within_se("euro_ms_call_delta", gcm->delta.value, gcm->delta.std_error, ref_c.delta, 4.0);
        check::within_se("euro_ms_call_gamma", gcm->gamma.value, gcm->gamma.std_error, ref_c.gamma, 4.0);
        check::within_se("euro_ms_call_vega",  gcm->vega.value,  gcm->vega.std_error,  ref_c.vega,  4.0);
        check::within_se("euro_ms_call_theta", gcm->theta.value, gcm->theta.std_error, ref_c.theta, 4.0);
        check::within_se("euro_ms_call_rho",   gcm->rho.value,   gcm->rho.std_error,   ref_c.rho,   4.0);

        bool theta_scan_ok = true;
        for (double h : {0.001, 0.005, 0.02}) {
            GreeksConfig gcfg{};
            gcfg.theta_h = h;
            const auto gt = price_gbm_greeks(mp, call_spec, cfg, gcfg);
            if (!gt.has_value() || !(gt->theta.value < 0.0) ||
                std::fabs((gt->theta.value - ref_c.theta) / gt->theta.std_error) > 4.0) {
                theta_scan_ok = false;
            }
        }
        check::is_true("euro_theta_h_scan_stable", theta_scan_ok);
    }

    {
        // Empirical 1/sqrt(N) SE decay across independent replications.
        // Using 5 sample sizes spanning 256x with kReps replications gives
        // SE(OLS slope) = 1 / sqrt(2*(kReps-1)*S_xx) <= 0.020, making a
        // [-0.58, -0.42] slope check a ~4-sigma test rather than a noisy check.
        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
        const auto pay = *EuropeanSpec::create(OptionType::Call, 100.0);
#if defined(PRICER_FAST_TESTS)
        constexpr int kReps = 64;
        const std::vector<std::size_t> ns = {128, 512, 2'048, 8'192, 32'768};
#else
        constexpr int kReps = 96;
        const std::vector<std::size_t> ns = {1'000, 4'000, 16'000, 64'000, 256'000};
#endif
        std::vector<double> log_n, log_se;
        for (std::size_t N : ns) {
            std::vector<double> ps;
            ps.reserve(kReps);
            for (int rep = 0; rep < kReps; ++rep) {
                const std::uint64_t s = mix64(
                    0x5EED1234ULL ^ (static_cast<std::uint64_t>(N) << 20) ^
                    static_cast<std::uint64_t>(rep));
                SimConfig c{.paths = N, .steps = 1, .seed = s};
                ps.push_back(price_gbm(mp, pay, c)->price);
            }
            double mean = 0.0;
            for (double p : ps) mean += p;
            mean /= static_cast<double>(kReps);
            double m2 = 0.0;
            for (double p : ps) m2 += (p - mean) * (p - mean);
            const double obs_se = std::sqrt(m2 / static_cast<double>(kReps - 1));
            log_n.push_back(std::log(static_cast<double>(N)));
            log_se.push_back(std::log(obs_se));
        }
        const double k = static_cast<double>(log_n.size());
        double mx = 0.0, my = 0.0;
        for (std::size_t i = 0; i < log_n.size(); ++i) { mx += log_n[i]; my += log_se[i]; }
        mx /= k; my /= k;
        double sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (std::size_t i = 0; i < log_n.size(); ++i) {
            const double dx = log_n[i] - mx;
            const double dy = log_se[i] - my;
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        const double slope = sxy / sxx;
        const double r2 = (sxy * sxy) / (sxx * syy);
        std::printf("  Empirical SE scaling (%d reps): slope=%.4f, R^2=%.5f\n", kReps, slope, r2);
        check::is_true("se_scaling_slope_near_neg_half", slope < -0.42 && slope > -0.58);
        check::is_true("se_scaling_r2_gt_0.98", r2 > 0.98);
    }
}

void test_thread_pool() {
    std::printf("\n== Persistent ThreadPool & Bitwise Thread-Count Invariance ==\n");

    const std::size_t phys_cores = physical_core_count();
    std::printf("  detected physical cores: %zu\n", phys_cores);
    check::is_true("physical_core_count_ge_1", phys_cores >= 1);

    {
#if defined(_WIN32)
        auto get_current_affinity = []() -> DWORD_PTR {
            DWORD_PTR proc_mask = 0, sys_mask = 0;
            if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) || proc_mask == 0) {
                return 0;
            }
            const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), proc_mask);
            if (prev != 0) {
                (void)SetThreadAffinityMask(GetCurrentThread(), prev);
            }
            return prev;
        };
        const DWORD_PTR before_mask = get_current_affinity();
#elif defined(__linux__)
        cpu_set_t before_set{};
        const bool have_affinity =
            (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &before_set) == 0);
#endif
        ThreadPool pool((std::max)(phys_cores, std::size_t{6}), true);

        std::atomic<std::size_t> count{0};
        pool.parallel_for(0, 6, [&](std::size_t) noexcept { count.fetch_add(1); });
        check::is_true("tp_zero_chunks", count.load() == 0);

        pool.parallel_for(1, 6, [&](std::size_t c) noexcept { count.fetch_add(c + 1); });
        check::is_true("tp_one_chunk", count.load() == 1);

        std::vector<std::size_t> seen(128, 0);
        for (std::size_t thr : {std::size_t{1}, std::size_t{6}, std::size_t{2},
                                std::size_t{4}, std::size_t{0}, std::size_t{99}}) {
            std::fill(seen.begin(), seen.end(), 0);
            pool.parallel_for(seen.size(), thr, [&](std::size_t c) noexcept {
                seen[c] = c + 1;
            });
            bool all_ok = true;
            for (std::size_t i = 0; i < seen.size(); ++i) {
                if (seen[i] != i + 1) {
                    all_ok = false;
                    break;
                }
            }
            check::is_true("tp_all_chunks_executed", all_ok);
        }

#if defined(_WIN32)
        const DWORD_PTR after_mask = get_current_affinity();
        check::is_true("caller_affinity_preserved_win32", before_mask == after_mask);
#elif defined(__linux__)
        if (have_affinity) {
            cpu_set_t after_set{};
            const bool got_after =
                (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &after_set) == 0);
            check::is_true("caller_affinity_preserved_linux",
                           got_after && CPU_EQUAL(&before_set, &after_set));
        }
#endif
    }

    {
        ThreadPool unpinned(4, false);
        check::is_true("tp_unpinned_size", unpinned.size() == 4 && !unpinned.pin_to_physical_cores());
        std::vector<std::uint64_t> out(64, 0);
        unpinned.parallel_for(out.size(), 4, [&](std::size_t c) noexcept { out[c] = c * c; });
        bool ok = true;
        for (std::size_t i = 0; i < out.size(); ++i) {
            ok = ok && (out[i] == i * i);
        }
        check::is_true("tp_unpinned_exec", ok);
    }

    {
        auto bits_eq = [](double a, double b) noexcept -> bool {
            return std::memcmp(&a, &b, sizeof(double)) == 0;
        };
        auto ge_bits_eq = [&](const GreekEstimate& a, const GreekEstimate& b) noexcept -> bool {
            return bits_eq(a.value, b.value) && bits_eq(a.std_error, b.std_error);
        };

        ThreadPool pool(6, true);
        MCWorkspace ws;
        const std::size_t thread_counts[] = {1, 2, 4, 6};

        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.01);
        const auto euro_c = *EuropeanSpec::create(OptionType::Call, 100.0);
        const auto euro_p = *EuropeanSpec::create(OptionType::Put, 100.0);

        {
            const std::size_t n_paths = 65'553;
            SimConfig base_s{.paths = n_paths, .steps = 1, .seed = 777, .threads = 1, .sampling = SamplingMode::Standard};
            SimConfig base_a = base_s; base_a.sampling = SamplingMode::Antithetic;

            const auto ref_std  = price_gbm(mp, euro_c, base_s, &pool, &ws);
            const auto ref_anti = price_gbm(mp, euro_c, base_a, &pool, &ws);
            const auto ref_g    = price_gbm_greeks(mp, euro_c, base_s, {}, &pool, &ws);

            bool std_inv = ref_std.has_value();
            bool anti_inv = ref_anti.has_value();
            bool greeks_inv = ref_g.has_value();

            for (std::size_t thr : thread_counts) {
                SimConfig cs = base_s; cs.threads = thr;
                SimConfig ca = base_a; ca.threads = thr;
                const auto rs = price_gbm(mp, euro_c, cs, &pool, &ws);
                const auto ra = price_gbm(mp, euro_c, ca, &pool, &ws);
                const auto rg = price_gbm_greeks(mp, euro_c, cs, {}, &pool, &ws);

                std_inv = std_inv && rs.has_value()
                    && bits_eq(rs->price, ref_std->price)
                    && bits_eq(rs->std_error, ref_std->std_error)
                    && rs->paths == ref_std->paths;
                anti_inv = anti_inv && ra.has_value()
                    && bits_eq(ra->price, ref_anti->price)
                    && bits_eq(ra->std_error, ref_anti->std_error)
                    && ra->paths == ref_anti->paths;
                greeks_inv = greeks_inv && rg.has_value()
                    && ge_bits_eq(rg->price, ref_g->price)
                    && ge_bits_eq(rg->delta, ref_g->delta)
                    && ge_bits_eq(rg->gamma, ref_g->gamma)
                    && ge_bits_eq(rg->vega, ref_g->vega)
                    && ge_bits_eq(rg->theta, ref_g->theta)
                    && ge_bits_eq(rg->rho, ref_g->rho);
            }
            check::is_true("bitwise_invariance_euro_1step_std_1_2_4_6T", std_inv);
            check::is_true("bitwise_invariance_euro_1step_anti_1_2_4_6T", anti_inv);
            check::is_true("bitwise_invariance_euro_5greeks_1_2_4_6T", greeks_inv);
        }

        {
            const std::size_t n_paths = 32'777;
            SimConfig base_s{.paths = n_paths, .steps = 32, .seed = 888, .threads = 1,
                             .sampling = SamplingMode::Standard, .force_multi_step = true};
            SimConfig base_a = base_s; base_a.sampling = SamplingMode::Antithetic;

            const auto ref_ms   = price_gbm(mp, euro_p, base_s, &pool, &ws);
            const auto ref_msa  = price_gbm(mp, euro_p, base_a, &pool, &ws);
            const auto ref_msg  = price_gbm_greeks(mp, euro_p, base_a, {}, &pool, &ws);

            bool ms_inv = ref_ms.has_value();
            bool msa_inv = ref_msa.has_value();
            bool msg_inv = ref_msg.has_value();

            for (std::size_t thr : thread_counts) {
                SimConfig cs = base_s; cs.threads = thr;
                SimConfig ca = base_a; ca.threads = thr;
                const auto rms  = price_gbm(mp, euro_p, cs, &pool, &ws);
                const auto rmsa = price_gbm(mp, euro_p, ca, &pool, &ws);
                const auto rmsg = price_gbm_greeks(mp, euro_p, ca, {}, &pool, &ws);

                ms_inv = ms_inv && rms.has_value()
                    && bits_eq(rms->price, ref_ms->price)
                    && bits_eq(rms->std_error, ref_ms->std_error);
                msa_inv = msa_inv && rmsa.has_value()
                    && bits_eq(rmsa->price, ref_msa->price)
                    && bits_eq(rmsa->std_error, ref_msa->std_error);
                msg_inv = msg_inv && rmsg.has_value()
                    && ge_bits_eq(rmsg->price, ref_msg->price)
                    && ge_bits_eq(rmsg->delta, ref_msg->delta)
                    && ge_bits_eq(rmsg->gamma, ref_msg->gamma)
                    && ge_bits_eq(rmsg->vega, ref_msg->vega)
                    && ge_bits_eq(rmsg->theta, ref_msg->theta)
                    && ge_bits_eq(rmsg->rho, ref_msg->rho);
            }
            check::is_true("bitwise_invariance_euro_multistep_std_1_2_4_6T", ms_inv);
            check::is_true("bitwise_invariance_euro_multistep_anti_1_2_4_6T", msa_inv);
            check::is_true("bitwise_invariance_euro_multistep_5greeks_1_2_4_6T", msg_inv);
        }
    }
}

} // namespace

int main() {
    test_toolchain();
    test_types_and_validation();
    test_portable_math();
    test_xoshiro_and_box_muller();
    test_dual_and_jet();
    test_black_scholes_oracle();
    test_stats_and_european();
    test_thread_pool();
    return check::summary();
}

#include "check.h"

#include "pricer/pricer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <type_traits>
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

// Compile-time Design C API safety checks:
// BarrierSpec must be rejected by price_gbm_greeks and price_heston_greeks at compile time.
template <typename PayoffT>
concept CanCallGbmGreeks = requires(const MarketParams& mp, const PayoffT& p, const SimConfig& cfg) {
    price_gbm_greeks(mp, p, cfg);
};

template <typename PayoffT>
concept CanCallBarrierGreeks = requires(const MarketParams& mp, const PayoffT& p, const SimConfig& cfg) {
    price_barrier_greeks(mp, p, cfg);
};

template <typename PayoffT>
concept CanCallHestonGreeks = requires(const HestonParams& hp, const PayoffT& p, const SimConfig& cfg) {
    price_heston_greeks(hp, p, cfg);
};

static_assert(CanCallGbmGreeks<EuropeanSpec>);
static_assert(CanCallGbmGreeks<GeometricAsianSpec>);
static_assert(CanCallGbmGreeks<ArithmeticAsianSpec>);
static_assert(CanCallGbmGreeks<LookbackSpec>);
static_assert(CanCallGbmGreeks<SmoothPayoffSpec>);
static_assert(!CanCallGbmGreeks<BarrierSpec>);
static_assert(!CanCallGbmGreeks<PayoffSpec>);

static_assert(CanCallBarrierGreeks<BarrierSpec>);
static_assert(!CanCallBarrierGreeks<EuropeanSpec>);
static_assert(!CanCallBarrierGreeks<SmoothPayoffSpec>);

static_assert(CanCallHestonGreeks<EuropeanSpec>);
static_assert(CanCallHestonGreeks<GeometricAsianSpec>);
static_assert(CanCallHestonGreeks<ArithmeticAsianSpec>);
static_assert(CanCallHestonGreeks<LookbackSpec>);
static_assert(CanCallHestonGreeks<SmoothPayoffSpec>);
static_assert(!CanCallHestonGreeks<BarrierSpec>);
static_assert(!CanCallHestonGreeks<PayoffSpec>);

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

    {
        auto ok = HestonParams::create(100.0, -0.02, 0.0, 2.0, 0.04, 0.3, -1.0, 1.0, -0.01);
        check::is_true("heston_valid_neg_rq_zero_v0", ok.has_value() && ok->v0 == 0.0 && ok->rho == -1.0);
        auto ok2 = HestonParams::create(100.0, 0.03, 0.04, 2.0, 0.04, 0.3, 1.0, 1.0, 0.02);
        check::is_true("heston_valid_rho_pos1", ok2.has_value() && ok2->q == 0.02);
    }

    check::is_true("heston_s0_neg",
        HestonParams::create(-1.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.5, 1.0).error() == ValidationError::NonPositiveSpot);
    check::is_true("heston_r_inf",
        HestonParams::create(100.0, pinf, 0.04, 2.0, 0.04, 0.3, -0.5, 1.0).error() == ValidationError::InvalidRate);
    check::is_true("heston_v0_neg",
        HestonParams::create(100.0, 0.05, -1e-6, 2.0, 0.04, 0.3, -0.5, 1.0).error() == ValidationError::InvalidInitialVariance);
    check::is_true("heston_v0_nan",
        HestonParams::create(100.0, 0.05, qnan, 2.0, 0.04, 0.3, -0.5, 1.0).error() == ValidationError::InvalidInitialVariance);
    check::is_true("heston_kappa_zero",
        HestonParams::create(100.0, 0.05, 0.04, 0.0, 0.04, 0.3, -0.5, 1.0).error() == ValidationError::NonPositiveKappaOrTheta);
    check::is_true("heston_theta_neg",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, -0.04, 0.3, -0.5, 1.0).error() == ValidationError::NonPositiveKappaOrTheta);
    check::is_true("heston_xi_zero",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.0, -0.5, 1.0).error() == ValidationError::NonPositiveVolOfVol);
    check::is_true("heston_rho_gt1",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, 1.01, 1.0).error() == ValidationError::InvalidCorrelation);
    check::is_true("heston_rho_lt_m1",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, -1.01, 1.0).error() == ValidationError::InvalidCorrelation);
    check::is_true("heston_rho_nan",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, qnan, 1.0).error() == ValidationError::InvalidCorrelation);
    check::is_true("heston_T_neg",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.5, -1.0).error() == ValidationError::NonPositiveMaturity);
    check::is_true("heston_q_nan",
        HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.5, 1.0, qnan).error() == ValidationError::InvalidDividendYield);

    check::is_true("euro_spec_bad_strike",
        EuropeanSpec::create(OptionType::Call, 0.0).error() == ValidationError::NonPositiveStrike);
    check::is_true("asian_spec_bad_strike",
        GeometricAsianSpec::create(OptionType::Put, -10.0).error() == ValidationError::NonPositiveStrike &&
        ArithmeticAsianSpec::create(OptionType::Call, qnan).error() == ValidationError::NonPositiveStrike);
    check::is_true("lookback_spec_validation",
        LookbackSpec::create_fixed(OptionType::Call, 0.0).error() == ValidationError::NonPositiveStrike &&
        LookbackSpec::create_floating(OptionType::Put).has_value());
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

void test_black_scholes_chain_and_iv() {
    std::printf("\n== Black-Scholes SoA Chain, Closed-Form Greeks & Strip-Mined IV ==\n");

    {
        OptionChainSoA chain13(13);
        ChainGreeksSoA greeks13(13);
        check::is_true("soa_padded_n_13_is_64", chain13.padded_n == 64 && greeks13.padded_n == 64);

        auto is_64b_aligned = [](const void* p) noexcept -> bool {
            return (reinterpret_cast<std::uintptr_t>(p) % 64U) == 0U;
        };
        const bool all_aligned =
            is_64b_aligned(chain13.spot.data()) && is_64b_aligned(chain13.strike.data()) &&
            is_64b_aligned(chain13.rate.data()) && is_64b_aligned(chain13.div_yield.data()) &&
            is_64b_aligned(chain13.vol.data()) && is_64b_aligned(chain13.tau.data()) &&
            is_64b_aligned(greeks13.price.data()) && is_64b_aligned(greeks13.delta.data()) &&
            is_64b_aligned(greeks13.gamma.data()) && is_64b_aligned(greeks13.vega.data()) &&
            is_64b_aligned(greeks13.theta.data()) && is_64b_aligned(greeks13.rho.data());
        check::is_true("soa_64byte_aligned", all_aligned);

        bool tail_ok = true;
        for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                              std::size_t{5}, std::size_t{7}, std::size_t{13},
                              std::size_t{63}, std::size_t{64}, std::size_t{65}, std::size_t{131}}) {
            OptionChainSoA c(n);
            ChainGreeksSoA g(n);
            std::vector<double> p(n);
            std::vector<double> iv(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double K = 75.0 + 0.4 * static_cast<double>(i);
                const double sig = 0.15 + 0.002 * static_cast<double>(i);
                c.set(i, 100.0, K, 0.03, 0.01, sig, 0.75);
            }
            price_chain(OptionType::Call, c, p.data());
            price_and_greeks_chain(OptionType::Call, c, g);
            implied_vol_chain(OptionType::Call, c, p.data(), iv.data());
            for (std::size_t i = 0; i < n; ++i) {
                const double ref_p = black_scholes_price(
                    OptionType::Call, c.spot[i], c.strike[i], c.rate[i], c.div_yield[i], c.vol[i], c.tau[i]);
                if (!std::isfinite(p[i]) || std::fabs(p[i] - ref_p) > 1e-12 ||
                    std::fabs(g.price[i] - ref_p) > 1e-12 ||
                    !std::isfinite(iv[i]) || std::fabs(iv[i] - c.vol[i]) > 1e-11) {
                    tail_ok = false;
                }
            }
        }
        check::is_true("soa_non_multiple_of_64_tails", tail_ok);
    }

    {
        constexpr std::size_t N = 16'384;
        OptionChainSoA chain(N);
        ChainGreeksSoA g_call(N);
        ChainGreeksSoA g_put(N);
        AlignedBuffer p_call(chain.padded_n);
        AlignedBuffer p_put(chain.padded_n);

        Xoshiro256PlusPlus rng(0x31415926ULL);
        for (std::size_t i = 0; i < N; ++i) {
            const double S = 50.0 + 150.0 * rng.next_uniform_open01();
            const double K = S * (0.5 + 1.0 * rng.next_uniform_open01());
            const double r = -0.03 + 0.12 * rng.next_uniform_open01();
            const double q = -0.01 + 0.07 * rng.next_uniform_open01();
            const double sigma = 0.05 + 0.95 * rng.next_uniform_open01();
            const double tau = 0.02 + 3.0 * rng.next_uniform_open01();
            chain.set(i, S, K, r, q, sigma, tau);
        }

        price_chain(OptionType::Call, chain, p_call);
        price_chain(OptionType::Put, chain, p_put);
        price_and_greeks_chain(OptionType::Call, chain, g_call);
        price_and_greeks_chain(OptionType::Put, chain, g_put);

        double max_pcp = 0.0, max_pcp_g = 0.0, max_delta_par = 0.0;
        double max_gamma_eq = 0.0, max_vega_eq = 0.0, max_theta_par = 0.0, max_rho_par = 0.0;

        for (std::size_t i = 0; i < N; ++i) {
            const double S = chain.spot[i];
            const double K = chain.strike[i];
            const double r = chain.rate[i];
            const double q = chain.div_yield[i];
            const double tau = chain.tau[i];
            const double disc_r = std::exp(-r * tau);
            const double disc_q = std::exp(-q * tau);
            const double fwd_parity = S * disc_q - K * disc_r;

            max_pcp = std::max(max_pcp, std::fabs((p_call[i] - p_put[i]) - fwd_parity));
            max_pcp_g = std::max(max_pcp_g, std::fabs((g_call.price[i] - g_put.price[i]) - fwd_parity));
            max_delta_par = std::max(max_delta_par, std::fabs((g_call.delta[i] - g_put.delta[i]) - disc_q));
            max_gamma_eq = std::max(max_gamma_eq, std::fabs(g_call.gamma[i] - g_put.gamma[i]));
            max_vega_eq = std::max(max_vega_eq, std::fabs(g_call.vega[i] - g_put.vega[i]));
            const double theta_rhs = q * S * disc_q - r * K * disc_r;
            max_theta_par = std::max(max_theta_par, std::fabs((g_call.theta[i] - g_put.theta[i]) - theta_rhs));
            const double rho_rhs = K * tau * disc_r;
            max_rho_par = std::max(max_rho_par, std::fabs((g_call.rho[i] - g_put.rho[i]) - rho_rhs));
        }

        std::printf("  Parity (N=16384): PCP=%.2e Delta=%.2e Gamma=%.2e Vega=%.2e Theta=%.2e Rho=%.2e\n",
                    max_pcp, max_delta_par, max_gamma_eq, max_vega_eq, max_theta_par, max_rho_par);
        check::is_true("bs_put_call_parity_lt_1e-12", max_pcp < 1e-12 && max_pcp_g < 1e-12);
        check::is_true("bs_delta_parity_lt_1e-12", max_delta_par < 1e-12);
        check::is_true("bs_gamma_call_eq_put_lt_1e-12", max_gamma_eq < 1e-12);
        check::is_true("bs_vega_call_eq_put_lt_1e-12", max_vega_eq < 1e-12);
        check::is_true("bs_theta_parity_lt_1e-12", max_theta_par < 1e-12);
        check::is_true("bs_rho_parity_lt_1e-12", max_rho_par < 1e-12);
    }

    {
        constexpr std::size_t N = 1024;
        OptionChainSoA chain(N);
        ChainGreeksSoA g_call(N);
        ChainGreeksSoA g_put(N);

        Xoshiro256PlusPlus rng(0x27182818ULL);
        for (std::size_t i = 0; i < N; ++i) {
            const double S = 60.0 + 100.0 * rng.next_uniform_open01();
            const double K = S * (0.65 + 0.70 * rng.next_uniform_open01());
            const double r = -0.02 + 0.10 * rng.next_uniform_open01();
            const double q = 0.05 * rng.next_uniform_open01();
            const double sigma = 0.10 + 0.60 * rng.next_uniform_open01();
            const double tau = 0.10 + 2.50 * rng.next_uniform_open01();
            chain.set(i, S, K, r, q, sigma, tau);
        }

        price_and_greeks_chain(OptionType::Call, chain, g_call);
        price_and_greeks_chain(OptionType::Put, chain, g_put);

        double max_jet_err = 0.0;
        double max_dual_theta_err = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double S = chain.spot[i];
            const double K = chain.strike[i];
            const double r = chain.rate[i];
            const double q = chain.div_yield[i];
            const double sig = chain.vol[i];
            const double tau = chain.tau[i];

            auto check_ad_type = [&]<OptionType Type>(const ChainGreeksSoA& g) {
                const auto jet = black_scholes_price_ad<Type>(
                    Jet<double, 3>::variable<0>(S),
                    Jet<double, 3>::constant(K),
                    Jet<double, 3>::variable<2>(r),
                    Jet<double, 3>::constant(q),
                    Jet<double, 3>::variable<1>(sig),
                    Jet<double, 3>::constant(tau));

                const auto dual_t = black_scholes_price_ad<Type>(
                    Dual<double>::constant(S),
                    Dual<double>::constant(K),
                    Dual<double>::constant(r),
                    Dual<double>::constant(q),
                    Dual<double>::constant(sig),
                    Dual<double>::variable(tau));

                max_jet_err = std::max(max_jet_err, std::fabs(g.price[i] - jet.val));
                max_jet_err = std::max(max_jet_err, std::fabs(g.delta[i] - jet.d[0]));
                max_jet_err = std::max(max_jet_err, std::fabs(g.vega[i] - jet.d[1]));
                max_jet_err = std::max(max_jet_err, std::fabs(g.rho[i] - jet.d[2]));
                max_dual_theta_err = std::max(max_dual_theta_err, std::fabs(g.theta[i] - (-dual_t.d)));
            };
            check_ad_type.template operator()<OptionType::Call>(g_call);
            check_ad_type.template operator()<OptionType::Put>(g_put);
        }

        double max_fd_delta = 0.0, max_fd_gamma = 0.0, max_fd_vega = 0.0;
        double max_fd_theta = 0.0, max_fd_rho = 0.0;
        for (std::size_t i = 0; i < 128; ++i) {
            const double S = chain.spot[i];
            const double K = chain.strike[i];
            const double r = chain.rate[i];
            const double q = chain.div_yield[i];
            const double sig = chain.vol[i];
            const double tau = chain.tau[i];

            const double h_s = 1e-5 * S;
            const double h_g = 1.5e-4 * S;
            const double h_v = 1e-5 * sig;
            const double h_r = 2e-6;
            const double h_t = 1e-5 * tau;

            auto check_fd_type = [&](OptionType type, const ChainGreeksSoA& g) {
                auto P = [&](double s_, double r_, double sig_, double t_) {
                    return black_scholes_price(type, s_, K, r_, q, sig_, t_);
                };
                const double p0 = P(S, r, sig, tau);
                const double fd_delta = (P(S + h_s, r, sig, tau) - P(S - h_s, r, sig, tau)) / (2.0 * h_s);
                const double fd_gamma = (P(S + h_g, r, sig, tau) - 2.0 * p0 + P(S - h_g, r, sig, tau)) / (h_g * h_g);
                const double fd_vega  = (P(S, r, sig + h_v, tau) - P(S, r, sig - h_v, tau)) / (2.0 * h_v);
                const double fd_theta = (P(S, r, sig, tau - h_t) - P(S, r, sig, tau + h_t)) / (2.0 * h_t);
                const double fd_rho   = (P(S, r + h_r, sig, tau) - P(S, r - h_r, sig, tau)) / (2.0 * h_r);

                max_fd_delta = std::max(max_fd_delta, std::fabs(g.delta[i] - fd_delta));
                max_fd_gamma = std::max(max_fd_gamma, std::fabs(g.gamma[i] - fd_gamma));
                max_fd_vega  = std::max(max_fd_vega,  std::fabs(g.vega[i]  - fd_vega));
                max_fd_theta = std::max(max_fd_theta, std::fabs(g.theta[i] - fd_theta));
                max_fd_rho   = std::max(max_fd_rho,   std::fabs(g.rho[i]   - fd_rho));
            };
            check_fd_type(OptionType::Call, g_call);
            check_fd_type(OptionType::Put, g_put);
        }
        const double max_fd_err = std::max({max_fd_delta, max_fd_gamma, max_fd_vega, max_fd_theta, max_fd_rho});

        std::printf("  Greeks oracle: max_jet_err=%.2e, max_dual_theta=%.2e, max_fd_err=%.2e "
                    "(D=%.1e G=%.1e V=%.1e T=%.1e R=%.1e)\n",
                    max_jet_err, max_dual_theta_err, max_fd_err,
                    max_fd_delta, max_fd_gamma, max_fd_vega, max_fd_theta, max_fd_rho);
        check::is_true("bs_greeks_vs_jet_lt_1e-12", max_jet_err < 1e-12);
        check::is_true("bs_theta_vs_dual_lt_1e-12", max_dual_theta_err < 1e-12);
        check::is_true("bs_greeks_vs_fd_lt_1e-7", max_fd_err < 1e-7);
    }

    {
        OptionChainSoA exp_chain(4);
        exp_chain.set(0, 120.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        exp_chain.set(1, 100.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        exp_chain.set(2,  80.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        exp_chain.set(3, 110.0, 100.0, 0.05, 0.02, 0.00, 1.0);

        ChainGreeksSoA gc(4), gp(4);
        AlignedBuffer pc(exp_chain.padded_n), pp(exp_chain.padded_n);
        price_chain(OptionType::Call, exp_chain, pc);
        price_chain(OptionType::Put, exp_chain, pp);
        price_and_greeks_chain(OptionType::Call, exp_chain, gc);
        price_and_greeks_chain(OptionType::Put, exp_chain, gp);

        const bool call_exp_ok =
            pc[0] == 20.0 && pc[1] == 0.0 && pc[2] == 0.0 &&
            gc.price[0] == 20.0 && gc.delta[0] == 1.0 && gc.gamma[0] == 0.0 &&
            gc.vega[0] == 0.0 && gc.theta[0] == 0.0 && gc.rho[0] == 0.0 &&
            gc.price[1] == 0.0 && gc.delta[1] == 0.0 &&
            gc.price[2] == 0.0 && gc.delta[2] == 0.0;
        const bool put_exp_ok =
            pp[0] == 0.0 && pp[1] == 0.0 && pp[2] == 20.0 &&
            gp.price[0] == 0.0 && gp.delta[0] == 0.0 &&
            gp.price[1] == 0.0 && gp.delta[1] == 0.0 &&
            gp.price[2] == 20.0 && gp.delta[2] == -1.0 && gp.gamma[2] == 0.0 &&
            gp.vega[2] == 0.0 && gp.theta[2] == 0.0 && gp.rho[2] == 0.0;

        const double disc_intrinsic = std::max(110.0 * std::exp(-0.02) - 100.0 * std::exp(-0.05), 0.0);
        const bool zvol_ok =
            std::fabs(pc[3] - disc_intrinsic) < 1e-12 &&
            std::fabs(gc.price[3] - disc_intrinsic) < 1e-12 &&
            std::fabs(gc.delta[3] - std::exp(-0.02)) < 1e-12 &&
            gc.gamma[3] == 0.0 && gc.vega[3] == 0.0 &&
            pp[3] == 0.0 && gp.price[3] == 0.0 && gp.delta[3] == 0.0;

        const double sc_c = black_scholes_price(OptionType::Call, 120.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        const double sc_p = black_scholes_price(OptionType::Put, 80.0, 100.0, 0.05, 0.02, 0.25, 0.0);
        const auto jet_itm = black_scholes_price_ad<OptionType::Call>(
            Jet<double, 3>::variable<0>(120.0), Jet<double, 3>::constant(100.0),
            Jet<double, 3>::variable<2>(0.05), Jet<double, 3>::constant(0.02),
            Jet<double, 3>::variable<1>(0.25), Jet<double, 3>::constant(0.0));
        const auto jet_otm = black_scholes_price_ad<OptionType::Call>(
            Jet<double, 3>::variable<0>(80.0), Jet<double, 3>::constant(100.0),
            Jet<double, 3>::variable<2>(0.05), Jet<double, 3>::constant(0.02),
            Jet<double, 3>::variable<1>(0.25), Jet<double, 3>::constant(0.0));
        const bool jet_exp_ok =
            sc_c == 20.0 && sc_p == 20.0 &&
            jet_itm.val == 20.0 && jet_itm.d[0] == 1.0 && jet_itm.d[1] == 0.0 && jet_itm.d[2] == 0.0 &&
            jet_otm.val == 0.0 && jet_otm.d[0] == 0.0 && jet_otm.d[1] == 0.0 && jet_otm.d[2] == 0.0;

        check::is_true("bs_tau_zero_call_exact", call_exp_ok);
        check::is_true("bs_tau_zero_put_exact", put_exp_ok);
        check::is_true("bs_sigma_zero_exact", zvol_ok);
        check::is_true("bs_tau_zero_jet_nan_free", jet_exp_ok);

        const double qnan = std::numeric_limits<double>::quiet_NaN();
        OptionChainSoA nan_chain(4);
        nan_chain.set(0, qnan,  100.0, 0.05, 0.01, 0.20, 1.0);
        nan_chain.set(1, 100.0, qnan,  0.05, 0.01, 0.20, 1.0);
        nan_chain.set(2, 100.0, 100.0, 0.05, 0.01, qnan, 1.0);
        nan_chain.set(3, 100.0, 100.0, 0.05, 0.01, 0.20, qnan);

        AlignedBuffer pnc(nan_chain.padded_n), pnp(nan_chain.padded_n);
        ChainGreeksSoA gnc(4), gnp(4);
        price_chain(OptionType::Call, nan_chain, pnc);
        price_chain(OptionType::Put, nan_chain, pnp);
        price_and_greeks_chain(OptionType::Call, nan_chain, gnc);
        price_and_greeks_chain(OptionType::Put, nan_chain, gnp);

        bool bs_nan_ok = true;
        for (std::size_t i = 0; i < 4; ++i) {
            bs_nan_ok = bs_nan_ok && std::isnan(pnc[i]) && std::isnan(pnp[i])
                && std::isnan(gnc.price[i]) && std::isnan(gnc.delta[i]) && std::isnan(gnc.gamma[i])
                && std::isnan(gnc.vega[i])  && std::isnan(gnc.theta[i]) && std::isnan(gnc.rho[i])
                && std::isnan(gnp.price[i]) && std::isnan(gnp.delta[i]) && std::isnan(gnp.gamma[i])
                && std::isnan(gnp.vega[i])  && std::isnan(gnp.theta[i]) && std::isnan(gnp.rho[i]);
        }
        check::is_true("bs_chain_propagates_nan", bs_nan_ok);
    }

    {
        constexpr std::size_t N = 16'384;
        OptionChainSoA chain(N);
        Xoshiro256PlusPlus rng(0x16180339ULL);

        std::size_t filled = 0;
        while (filled < N) {
            const double S = 50.0 + 150.0 * rng.next_uniform_open01();
            const double K = S * std::exp(-0.9 + 1.8 * rng.next_uniform_open01());
            const double r = -0.02 + 0.10 * rng.next_uniform_open01();
            const double q = 0.05 * rng.next_uniform_open01();
            const double sigma = 0.05 + 1.45 * rng.next_uniform_open01();
            const double tau = 0.05 + 3.0 * rng.next_uniform_open01();

            const double sqrt_t = std::sqrt(tau);
            const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_t);
            const double phi_d1 = 0.39894228040143267794 * std::exp(-0.5 * d1 * d1);
            const double vega_over_s = std::exp(-q * tau) * phi_d1 * sqrt_t;
            if (std::fabs(d1) <= 5.0 && vega_over_s >= 1e-6) {
                chain.set(filled, S, K, r, q, sigma, tau);
                ++filled;
            }
        }

        AlignedBuffer call_prices(chain.padded_n), put_prices(chain.padded_n);
        AlignedBuffer call_iv(chain.padded_n), put_iv(chain.padded_n);

        price_chain(OptionType::Call, chain, call_prices);
        price_chain(OptionType::Put, chain, put_prices);
        implied_vol_chain(OptionType::Call, chain, call_prices.data(), call_iv.data());
        implied_vol_chain(OptionType::Put, chain, put_prices.data(), put_iv.data());

        double max_otm_err = 0.0, max_call_iv_err = 0.0, max_put_iv_err = 0.0;
        double max_call_ulp_ratio = 0.0, max_put_ulp_ratio = 0.0;
        bool all_finite = true;
        for (std::size_t i = 0; i < N; ++i) {
            if (!std::isfinite(call_iv[i]) || !std::isfinite(put_iv[i])) {
                all_finite = false;
            }
            const double S = chain.spot[i];
            const double K = chain.strike[i];
            const double r = chain.rate[i];
            const double q = chain.div_yield[i];
            const double sig = chain.vol[i];
            const double tau = chain.tau[i];
            const double sqrt_t = std::sqrt(tau);
            const double d1 = (std::log(S / K) + (r - q + 0.5 * sig * sig) * tau) / (sig * sqrt_t);
            const double vega = S * std::exp(-q * tau) * 0.39894228040143267794 * std::exp(-0.5 * d1 * d1) * sqrt_t;
            const double fwd_s = S * std::exp(-q * tau);
            const double fwd_k = K * std::exp(-r * tau);

            const double ec = std::fabs(call_iv[i] - sig);
            const double ep = std::fabs(put_iv[i] - sig);
            const double ulp_c = std::nextafter(call_prices[i], std::numeric_limits<double>::infinity()) - call_prices[i];
            const double ulp_p = std::nextafter(put_prices[i], std::numeric_limits<double>::infinity()) - put_prices[i];
            if (vega > 0.0) {
                if (ec > 1e-12) max_call_ulp_ratio = std::max(max_call_ulp_ratio, ec / (ulp_c / vega));
                if (ep > 1e-12) max_put_ulp_ratio  = std::max(max_put_ulp_ratio,  ep / (ulp_p / vega));
            }
            if (fwd_s <= fwd_k) {
                max_otm_err = std::max(max_otm_err, ec);
            } else {
                max_otm_err = std::max(max_otm_err, ep);
            }
            if (vega >= 1e-4 * std::max(S, call_prices[i])) {
                max_call_iv_err = std::max(max_call_iv_err, ec);
            }
            if (vega >= 1e-4 * std::max(S, put_prices[i])) {
                max_put_iv_err = std::max(max_put_iv_err, ep);
            }
        }
        std::printf("  IV round-trip (N=16384): OTM(Vega/S>=1e-6)=%.2e, Call(Vega/max(S,P)>=1e-4)=%.2e, "
                    "Put(Vega/max(S,P)>=1e-4)=%.2e, max_ITM_ulps=(%.1f, %.1f)\n",
                    max_otm_err, max_call_iv_err, max_put_iv_err, max_call_ulp_ratio, max_put_ulp_ratio);
        check::is_true("iv_well_cond_finite", all_finite);
        check::is_true("iv_otm_vega_1e-6_lt_1e-11", max_otm_err < 1e-11);
        check::is_true("iv_well_cond_call_lt_1e-11", max_call_iv_err < 1e-11);
        check::is_true("iv_well_cond_put_lt_1e-11", max_put_iv_err < 1e-11);
        check::is_true("iv_itm_near_ieee754_floor", max_call_ulp_ratio <= 12.0 && max_put_ulp_ratio <= 12.0);
    }

    {
        constexpr std::size_t N = 1024;
        OptionChainSoA chain_call(N);
        OptionChainSoA chain_put(N);
        Xoshiro256PlusPlus rng(0xDEEF1234ULL);

        for (std::size_t i = 0; i < N; ++i) {
            const double S = 100.0;
            const double r = -0.01 + 0.08 * rng.next_uniform_open01();
            const double q = 0.03 * rng.next_uniform_open01();
            const double sigma = 0.15 + 0.45 * rng.next_uniform_open01();
            const double tau = 0.25 + 1.50 * rng.next_uniform_open01();
            const double sqrt_t = std::sqrt(tau);
            const double mag_d1 = 5.05 + 2.90 * rng.next_uniform_open01();

            const double log_sk_c = (-mag_d1) * sigma * sqrt_t - (r - q + 0.5 * sigma * sigma) * tau;
            chain_call.set(i, S, S * std::exp(-log_sk_c), r, q, sigma, tau);

            const double log_sk_p = (+mag_d1) * sigma * sqrt_t - (r - q + 0.5 * sigma * sigma) * tau;
            chain_put.set(i, S, S * std::exp(-log_sk_p), r, q, sigma, tau);
        }

        AlignedBuffer pc(chain_call.padded_n), pp(chain_put.padded_n);
        AlignedBuffer ivc(chain_call.padded_n), ivp(chain_put.padded_n);
        price_chain(OptionType::Call, chain_call, pc);
        price_chain(OptionType::Put, chain_put, pp);
        implied_vol_chain(OptionType::Call, chain_call, pc.data(), ivc.data());
        implied_vol_chain(OptionType::Put, chain_put, pp.data(), ivp.data());

        double max_rel_price_err = 0.0;
        bool all_finite = true;
        for (std::size_t i = 0; i < N; ++i) {
            if (!std::isfinite(ivc[i]) || !std::isfinite(ivp[i])) {
                all_finite = false;
                continue;
            }
            const double rc = black_scholes_price(
                OptionType::Call, chain_call.spot[i], chain_call.strike[i],
                chain_call.rate[i], chain_call.div_yield[i], ivc[i], chain_call.tau[i]);
            const double rp = black_scholes_price(
                OptionType::Put, chain_put.spot[i], chain_put.strike[i],
                chain_put.rate[i], chain_put.div_yield[i], ivp[i], chain_put.tau[i]);
            max_rel_price_err = std::max(max_rel_price_err, std::fabs(rc - pc[i]) / chain_call.spot[i]);
            max_rel_price_err = std::max(max_rel_price_err, std::fabs(rp - pp[i]) / chain_put.spot[i]);
        }
        std::printf("  IV deep wings (5<|d1|<=8, N=%zu): max |BS(iv)-P|/S = %.2e\n",
                    N, max_rel_price_err);
        check::is_true("iv_deep_wings_finite", all_finite);
        check::is_true("iv_deep_wings_price_lt_1e-13S", max_rel_price_err < 1e-13);
    }

    {
        OptionChainSoA ext(4);
        ext.set(0, 100.0, 100.0, 0.05, 0.01, 12.5,   0.02);
        ext.set(1, 100.0, 110.0, 0.03, 0.00, 15.0,   0.01);
        ext.set(2, 100.0, 100.0, 0.02, 0.02, 5.0e-4, 1.00);
        ext.set(3, 100.0, 100.0, 0.00, 0.00, 5.0e-7, 1.00);

        AlignedBuffer p_ext(ext.padded_n), iv_ext(ext.padded_n);
        price_chain(OptionType::Call, ext, p_ext);
        implied_vol_chain(OptionType::Call, ext, p_ext.data(), iv_ext.data());
        bool ext_ok = true;
        for (std::size_t k = 0; k < 4; ++k) {
            const double rel_err = std::fabs(iv_ext[k] - ext.vol[k]) / std::max(1.0, ext.vol[k]);
            if (!std::isfinite(iv_ext[k]) || rel_err > 1e-11) {
                ext_ok = false;
            }
        }
        check::is_true("iv_bracket_expansion_hi_lo", ext_ok);

        OptionChainSoA bad(8);
        for (std::size_t i = 0; i < 8; ++i) {
            bad.set(i, 100.0, 95.0, 0.05, 0.01, 0.30, 1.0);
        }
        bad.tau[7] = 0.0;

        const double valid_call_p = black_scholes_price(OptionType::Call, 100.0, 95.0, 0.05, 0.01, 0.30, 1.0);
        const double disc_r = std::exp(-0.05);
        const double disc_q = std::exp(-0.01);
        const double intrinsic_c = 100.0 * disc_q - 95.0 * disc_r;
        const double upper_c = 100.0 * disc_q;
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();

        alignas(64) double mkt_bad[8] = {
            valid_call_p,
            intrinsic_c,
            intrinsic_c - 1.0,
            upper_c,
            upper_c + 1.0,
            qnan,
            valid_call_p,
            pinf,
        };
        alignas(64) double iv_bad[8]{};
        implied_vol_chain(OptionType::Call, bad, mkt_bad, iv_bad);

        const bool oob_ok =
            std::isfinite(iv_bad[0]) && std::fabs(iv_bad[0] - 0.30) < 1e-11 &&
            std::isnan(iv_bad[1]) && std::isnan(iv_bad[2]) && std::isnan(iv_bad[3]) &&
            std::isnan(iv_bad[4]) && std::isnan(iv_bad[5]) &&
            std::isfinite(iv_bad[6]) && std::fabs(iv_bad[6] - 0.30) < 1e-11 &&
            std::isnan(iv_bad[7]);
        check::is_true("iv_no_arb_oob_nan_isolated", oob_ok);

        const double put_lo = std::max(105.0 * disc_r - 100.0 * disc_q, 0.0);
        const double put_hi = 105.0 * disc_r;
        const bool put_oob_ok =
            std::isnan(black_scholes_implied_vol(OptionType::Put, 100.0, 105.0, 0.05, 0.01, 1.0, put_lo)) &&
            std::isnan(black_scholes_implied_vol(OptionType::Put, 100.0, 105.0, 0.05, 0.01, 1.0, put_hi)) &&
            std::isnan(black_scholes_implied_vol(OptionType::Put, 100.0, 105.0, 0.05, 0.01, 1.0, -0.5));
        check::is_true("iv_put_oob_nan", put_oob_ok);
    }
}

// Discrete Kemna-Vorst Geometric Asian closed form (monitored at t_1..t_m).
double kemna_vorst_discrete(OptionType type, double s0, double K, double r, double q,
                            double sigma, double T, std::size_t m) noexcept {
    const double dm = static_cast<double>(m);
    const double sigma_g = sigma * std::sqrt(((dm + 1.0) * (2.0 * dm + 1.0)) / (6.0 * dm * dm));
    const double mu_g = (r - q - 0.5 * sigma * sigma) * ((dm + 1.0) / (2.0 * dm))
                      + 0.5 * sigma_g * sigma_g;
    const double q_g = r - mu_g;
    return black_scholes_price(type, s0, K, r, q_g, sigma_g, T);
}

// Reiner-Rubinstein (1991) continuous Barrier closed form (zero rebate).
double reiner_rubinstein_continuous(OptionType type, BarrierType btype,
                                    double S, double K, double H,
                                    double r, double q, double sigma, double T) noexcept {
    const double b = r - q;
    const double sig_sqrt_t = sigma * std::sqrt(T);
    const double mu = (b - 0.5 * sigma * sigma) / (sigma * sigma);
    const double x1 = std::log(S / K) / sig_sqrt_t + (1.0 + mu) * sig_sqrt_t;
    const double x2 = std::log(S / H) / sig_sqrt_t + (1.0 + mu) * sig_sqrt_t;
    const double y1 = std::log((H * H) / (S * K)) / sig_sqrt_t + (1.0 + mu) * sig_sqrt_t;
    const double y2 = std::log(H / S) / sig_sqrt_t + (1.0 + mu) * sig_sqrt_t;

    const double disc_q = std::exp(-q * T);
    const double disc_r = std::exp(-r * T);
    const double hs_2mu = std::pow(H / S, 2.0 * mu);
    const double hs_2mu2 = hs_2mu * (H / S) * (H / S);

    auto A = [&](double phi) noexcept {
        return phi * S * disc_q * norm_cdf(phi * x1)
             - phi * K * disc_r * norm_cdf(phi * x1 - phi * sig_sqrt_t);
    };
    auto B = [&](double phi) noexcept {
        return phi * S * disc_q * norm_cdf(phi * x2)
             - phi * K * disc_r * norm_cdf(phi * x2 - phi * sig_sqrt_t);
    };
    auto C = [&](double phi, double eta) noexcept {
        return phi * S * disc_q * hs_2mu2 * norm_cdf(eta * y1)
             - phi * K * disc_r * hs_2mu  * norm_cdf(eta * y1 - eta * sig_sqrt_t);
    };
    auto D = [&](double phi, double eta) noexcept {
        return phi * S * disc_q * hs_2mu2 * norm_cdf(eta * y2)
             - phi * K * disc_r * hs_2mu  * norm_cdf(eta * y2 - eta * sig_sqrt_t);
    };

    const bool is_down = (btype == BarrierType::DownIn || btype == BarrierType::DownOut);
    double knock_in = 0.0;
    if (type == OptionType::Call && is_down) {
        knock_in = (K > H) ? C(+1.0, +1.0) : (A(+1.0) - B(+1.0) + D(+1.0, +1.0));
    } else if (type == OptionType::Call && !is_down) {
        knock_in = (K > H) ? A(+1.0) : (B(+1.0) - C(+1.0, -1.0) + D(+1.0, -1.0));
    } else if (type == OptionType::Put && is_down) {
        knock_in = (K > H) ? (B(-1.0) - C(-1.0, +1.0) + D(-1.0, +1.0)) : A(-1.0);
    } else {
        knock_in = (K > H) ? (A(-1.0) - B(-1.0) + D(-1.0, -1.0)) : C(-1.0, -1.0);
    }

    if (btype == BarrierType::UpIn || btype == BarrierType::DownIn) {
        return knock_in;
    }
    return black_scholes_price(type, S, K, r, q, sigma, T) - knock_in;
}

// Broadie-Glasserman-Kou (1997) continuity shift for discrete barriers.
double reiner_rubinstein_bgk(OptionType type, BarrierType btype,
                             double S, double K, double H,
                             double r, double q, double sigma, double T,
                             std::size_t m) noexcept {
    constexpr double kBetaBGK = 0.5825971579390107; // -zeta(1/2) / sqrt(2*pi)
    const double dt = T / static_cast<double>(m);
    const double shift = kBetaBGK * sigma * std::sqrt(dt);
    const double h_adj = (btype == BarrierType::UpOut || btype == BarrierType::UpIn)
        ? (H * std::exp(shift))
        : (H * std::exp(-shift));
    return reiner_rubinstein_continuous(type, btype, S, K, h_adj, r, q, sigma, T);
}

// Goldman-Sosin-Gatto (1979) / Conze-Viswanathan (1991) Lookback closed forms.
double lookback_continuous(OptionType type, LookbackStyle style,
                           double S, double K, double r, double q, double sigma, double T) noexcept {
    const double b = r - q;
    const double sqrt_t = std::sqrt(T);
    const double sig_sqrt_t = sigma * sqrt_t;
    const double disc_r = std::exp(-r * T);
    const double disc_q = std::exp(-q * T);
    const double coef = (sigma * sigma) / (2.0 * b);

    if (style == LookbackStyle::FloatingStrike) {
        const double a1 = (b + 0.5 * sigma * sigma) * T / sig_sqrt_t;
        const double a2 = a1 - sig_sqrt_t;
        const double a3 = a1 - (2.0 * b / sigma) * sqrt_t;
        if (type == OptionType::Call) {
            return S * disc_q * norm_cdf(a1) - S * disc_r * norm_cdf(a2)
                 + S * coef * (disc_r * norm_cdf(-a3) - disc_q * norm_cdf(-a1));
        }
        return S * disc_r * norm_cdf(-a2) - S * disc_q * norm_cdf(-a1)
             + S * coef * (disc_q * norm_cdf(a1) - disc_r * norm_cdf(a3));
    }

    const double d1 = (std::log(S / K) + (b + 0.5 * sigma * sigma) * T) / sig_sqrt_t;
    const double d2 = d1 - sig_sqrt_t;
    const double pow_sk = std::pow(S / K, -2.0 * b / (sigma * sigma));
    if (type == OptionType::Call) {
        return S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
             + S * disc_r * coef * (-pow_sk * norm_cdf(d1 - (2.0 * b / sigma) * sqrt_t)
                                    + std::exp(b * T) * norm_cdf(d1));
    }
    return K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)
         + S * disc_r * coef * (pow_sk * norm_cdf(-d1 + (2.0 * b / sigma) * sqrt_t)
                                - std::exp(b * T) * norm_cdf(-d1));
}

// Broadie-Glasserman-Kou (1999) continuity shift for discrete lookbacks.
double lookback_bgk(OptionType type, LookbackStyle style,
                    double S, double K, double r, double q, double sigma, double T,
                    std::size_t m) noexcept {
    constexpr double kBetaBGK = 0.5825971579390107;
    const double shift = kBetaBGK * sigma * std::sqrt(T / static_cast<double>(m));
    const double disc_q = std::exp(-q * T);
    if (style == LookbackStyle::FloatingStrike && type == OptionType::Call) {
        const double c_cont = lookback_continuous(type, style, S, K, r, q, sigma, T);
        const double ep = std::exp(shift);
        return ep * c_cont - (ep - 1.0) * S * disc_q;
    }
    if (style == LookbackStyle::FloatingStrike && type == OptionType::Put) {
        const double p_cont = lookback_continuous(type, style, S, K, r, q, sigma, T);
        const double em = std::exp(-shift);
        return em * p_cont - (1.0 - em) * S * disc_q;
    }
    if (style == LookbackStyle::FixedStrike && type == OptionType::Call) {
        const double ep = std::exp(shift);
        return std::exp(-shift) * lookback_continuous(type, style, S, K * ep, r, q, sigma, T);
    }
    const double em = std::exp(-shift);
    return std::exp(shift) * lookback_continuous(type, style, S, K * em, r, q, sigma, T);
}

// Fang-Oosterlee (2008) COS Heston pricer with Albrecher et al. (2007) CF.
double heston_cos_price(OptionType type, const HestonParams& p, double K,
                        std::size_t n_cos = 128, double L = 10.0) noexcept {
    using cpx = std::complex<double>;
    const double x = std::log(p.s0 / K);
    const double T = p.T;
    const double k = p.kappa;
    const double th = p.theta;
    const double xi = p.xi;
    const double rho = p.rho;
    const double v0 = p.v0;
    const double ekT = std::exp(-k * T);

    const double c1 = (p.r - p.q) * T
                    + (1.0 - ekT) * (th - v0) / (2.0 * k)
                    - 0.5 * th * T;
    const double c2 = (1.0 / (8.0 * k * k * k)) * (
        xi * T * k * ekT * (v0 - th) * (8.0 * k * rho - 4.0 * xi)
        + k * rho * xi * (1.0 - ekT) * (16.0 * th - 8.0 * v0)
        + 2.0 * th * k * T * (-4.0 * k * rho * xi + xi * xi + 4.0 * k * k)
        + xi * xi * ((th - 2.0 * v0) * ekT * ekT + th * (6.0 * ekT - 7.0) + 2.0 * v0)
        + 8.0 * k * k * (v0 - th) * (1.0 - ekT)
    );

    const double width = L * std::sqrt(std::fabs(c2));
    const double a = x + c1 - width;
    const double b = x + c1 + width;
    const double bma = b - a;

    auto cf_heston = [&](double u) noexcept -> cpx {
        const cpx iu(0.0, u);
        const cpx beta = k - rho * xi * iu;
        const cpx d = std::sqrt(beta * beta + xi * xi * (u * u + iu));
        const cpx g = (beta - d) / (beta + d);
        const cpx exp_mdT = std::exp(-d * T);
        const cpx one_m_ge = cpx(1.0, 0.0) - g * exp_mdT;
        const cpx one_m_g = cpx(1.0, 0.0) - g;
        const cpx C = iu * (p.r - p.q) * T
                    + (k * th / (xi * xi)) * ((beta - d) * T - 2.0 * std::log(one_m_ge / one_m_g));
        const cpx D = ((beta - d) / (xi * xi)) * ((cpx(1.0, 0.0) - exp_mdT) / one_m_ge);
        return std::exp(C + D * v0);
    };

    double sum = 0.0;
    for (std::size_t n = 0; n < n_cos; ++n) {
        const double dn = static_cast<double>(n);
        const double omega = dn * std::numbers::pi / bma;
        const double c_lo = a;
        const double c_hi = 0.0;

        const double cos_hi = std::cos(omega * (c_hi - a));
        const double sin_hi = std::sin(omega * (c_hi - a));
        const double exp_lo = std::exp(c_lo);

        const double chi = (1.0 / (1.0 + omega * omega)) * (
            cos_hi - exp_lo + omega * sin_hi
        );
        const double psi = (n == 0)
            ? (c_hi - c_lo)
            : (sin_hi / omega);
        const double u_put = (2.0 / bma) * (-chi + psi);

        const cpx phi = cf_heston(omega) * std::exp(cpx(0.0, omega * (x - a)));
        const double weight = (n == 0) ? 0.5 : 1.0;
        sum += weight * phi.real() * u_put;
    }

    const double put_price = K * std::exp(-p.r * T) * sum;
    if (type == OptionType::Put) {
        return put_price;
    }
    return put_price + p.s0 * std::exp(-p.q * T) - K * std::exp(-p.r * T);
}

void test_stats_and_european() {
    std::printf("\n== Chunk Stats, Partial-Chunk Tails, European GBM MC & 5-Greek Parity ==\n");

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
        const auto hp = *HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.30, -0.5, 1.0, 0.0);
        const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
        const auto bar = *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 100.0, 125.0, 100.0);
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

        // Explicit non-multiple-of-128 partial-chunk tests across standard & antithetic,
        // GBM (1-step & multi-step) & Heston, price & Greeks.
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
            const auto r_h  = price_heston(hp, euro, cfg_s);
            const auto g_g1 = price_gbm_greeks(mp, euro, cfg_s);
            const auto g_gm = price_gbm_greeks(mp, euro, cfg_sm);
            const auto g_b  = price_barrier_greeks(mp, bar, cfg_s);
            const auto g_h  = price_heston_greeks(hp, euro, cfg_s);

            if (!r_g1.has_value() || r_g1->paths != n || !std::isfinite(r_g1->price) || !std::isfinite(r_g1->std_error)) partial_price_ok = false;
            if (!r_gm.has_value() || r_gm->paths != n || !std::isfinite(r_gm->price) || !std::isfinite(r_gm->std_error)) partial_price_ok = false;
            if (!r_h.has_value()  || r_h->paths  != n || !std::isfinite(r_h->price)  || !std::isfinite(r_h->std_error))  partial_price_ok = false;
            if (!g_g1.has_value() || g_g1->paths != n || !std::isfinite(g_g1->delta.value)) partial_greeks_ok = false;
            if (!g_gm.has_value() || g_gm->paths != n || !std::isfinite(g_gm->gamma.value)) partial_greeks_ok = false;
            if (!g_b.has_value()  || g_b->paths  != n || !std::isfinite(g_b->delta.value))  partial_greeks_ok = false;
            if (!g_h.has_value()  || g_h->paths  != n || !std::isfinite(g_h->d_v0.value))   partial_greeks_ok = false;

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
                const auto ra_h  = price_heston(hp, euro, cfg_a);
                const auto ga_g1 = price_gbm_greeks(mp, euro, cfg_a);
                const auto ga_b  = price_barrier_greeks(mp, bar, cfg_a);
                const auto ga_h  = price_heston_greeks(hp, euro, cfg_a);

                if (!ra_g1.has_value() || ra_g1->paths != expected_anti || !std::isfinite(ra_g1->price)) partial_price_ok = false;
                if (!ra_gm.has_value() || ra_gm->paths != expected_anti || !std::isfinite(ra_gm->price)) partial_price_ok = false;
                if (!ra_h.has_value()  || ra_h->paths  != expected_anti || !std::isfinite(ra_h->price))  partial_price_ok = false;
                if (!ga_g1.has_value() || ga_g1->paths != expected_anti || !std::isfinite(ga_g1->gamma.value)) partial_greeks_ok = false;
                if (!ga_b.has_value()  || ga_b->paths  != expected_anti || !std::isfinite(ga_b->delta.value))  partial_greeks_ok = false;
                if (!ga_h.has_value()  || ga_h->paths  != expected_anti || !std::isfinite(ga_h->d_v0.value))   partial_greeks_ok = false;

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

        SimConfig cfg{.paths = 200'000, .steps = 1, .seed = 2025, .sampling = SamplingMode::Antithetic};
        const auto gc = price_gbm_greeks(mp, *EuropeanSpec::create(OptionType::Call, K), cfg);
        const auto gp = price_gbm_greeks(mp, *EuropeanSpec::create(OptionType::Put,  K), cfg);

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

        bool theta_scan_ok = true;
        const auto call_spec = *EuropeanSpec::create(OptionType::Call, K);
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
}

void test_exotics_and_greeks() {
    std::printf("\n== Exotics (Asian, Barrier, Lookback) & Exotic Greeks ==\n");

#if defined(PRICER_FAST_TESTS)
    constexpr std::size_t kMultiPaths = 50'000;
    constexpr std::size_t kRefinePaths = 50'000;
#else
    constexpr std::size_t kMultiPaths = 120'000;
    constexpr std::size_t kRefinePaths = 150'000;
#endif

    {
        const auto mp = *MarketParams::create(100.0, 0.05, 0.25, 1.0, 0.02);
        const double K = 100.0;
        for (std::size_t m : {std::size_t{12}, std::size_t{252}}) {
            SimConfig cfg{.paths = kMultiPaths, .steps = m, .seed = 400 + m, .sampling = SamplingMode::Antithetic};
            const auto rc = price_gbm(mp, *GeometricAsianSpec::create(OptionType::Call, K), cfg);
            const auto rp = price_gbm(mp, *GeometricAsianSpec::create(OptionType::Put,  K), cfg);
            const double ref_c = kemna_vorst_discrete(OptionType::Call, 100.0, K, 0.05, 0.02, 0.25, 1.0, m);
            const double ref_p = kemna_vorst_discrete(OptionType::Put,  100.0, K, 0.05, 0.02, 0.25, 1.0, m);

            check::within_se(m == 12 ? "geom_asian_call_m12" : "geom_asian_call_m252",
                             rc->price, rc->std_error, ref_c, 4.0);
            check::within_se(m == 12 ? "geom_asian_put_m12" : "geom_asian_put_m252",
                             rp->price, rp->std_error, ref_p, 4.0);
        }
    }

    {
        const auto mp_pos = *MarketParams::create(100.0, 0.05, 0.25, 1.0, 0.0);
        const auto mp_r0  = *MarketParams::create(100.0, 0.00, 0.25, 1.0, 0.0);
        SimConfig cfg{.paths = kMultiPaths, .steps = 64, .seed = 505, .threads = 1,
                      .sampling = SamplingMode::Standard, .force_multi_step = true};

        const double euro_c = black_scholes_price(OptionType::Call, 100.0, 100.0, 0.05, 0.0, 0.25, 1.0);
        const auto rgc = price_gbm(mp_pos, *GeometricAsianSpec::create(OptionType::Call, 100.0), cfg);
        const auto rac = price_gbm(mp_pos, *ArithmeticAsianSpec::create(OptionType::Call, 100.0), cfg);
        check::is_true("asian_call_jensen_bounds",
            rgc->price <= rac->price && rac->price <= euro_c);

        const double euro_p = black_scholes_price(OptionType::Put, 100.0, 100.0, 0.0, 0.0, 0.25, 1.0);
        const auto rgp = price_gbm(mp_r0, *GeometricAsianSpec::create(OptionType::Put, 100.0), cfg);
        const auto rap = price_gbm(mp_r0, *ArithmeticAsianSpec::create(OptionType::Put, 100.0), cfg);
        check::is_true("asian_put_jensen_bounds",
            rap->price <= rgp->price && rap->price <= euro_p);
    }

    {
        check::is_true("barrier_up_rejects_s0_ge_b",
            BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 100.0, 100.0, 100.0).error()
                == ValidationError::InvalidBarrier);
        check::is_true("barrier_down_rejects_s0_le_b",
            BarrierSpec::create(OptionType::Put, BarrierType::DownIn, 100.0, 100.0, 100.0).error()
                == ValidationError::InvalidBarrier);

        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.01);
        SimConfig cfg_bar{.paths = kMultiPaths, .steps = 252, .seed = 601, .threads = 1,
                          .sampling = SamplingMode::Standard, .force_multi_step = true};

        const auto r_euro = price_gbm(mp, *EuropeanSpec::create(OptionType::Call, 100.0), cfg_bar);
        const auto r_uo = price_gbm(mp, *BarrierSpec::create(OptionType::Call, BarrierType::UpOut,   100.0, 125.0, 100.0), cfg_bar);
        const auto r_ui = price_gbm(mp, *BarrierSpec::create(OptionType::Call, BarrierType::UpIn,    100.0, 125.0, 100.0), cfg_bar);
        const auto r_do = price_gbm(mp, *BarrierSpec::create(OptionType::Call, BarrierType::DownOut, 100.0,  80.0, 100.0), cfg_bar);
        const auto r_di = price_gbm(mp, *BarrierSpec::create(OptionType::Call, BarrierType::DownIn,  100.0,  80.0, 100.0), cfg_bar);

        check::close("barrier_crn_up_inout_parity", r_uo->price + r_ui->price, r_euro->price, 1e-12);
        check::close("barrier_crn_dn_inout_parity", r_do->price + r_di->price, r_euro->price, 1e-12);

        const auto uo_far = price_gbm(mp, *BarrierSpec::create(OptionType::Call, BarrierType::UpOut,   100.0, 1e6,  100.0), cfg_bar);
        const auto do_far = price_gbm(mp, *BarrierSpec::create(OptionType::Call, BarrierType::DownOut, 100.0, 1e-6, 100.0), cfg_bar);
        check::close("barrier_up_far_eq_euro", uo_far->price, r_euro->price, 1e-12);
        check::close("barrier_dn_far_eq_euro", do_far->price, r_euro->price, 1e-12);

        SimConfig cfg_bar_a = cfg_bar;
        cfg_bar_a.sampling = SamplingMode::Antithetic;

        auto check_bgk = [&](const char* name, OptionType ot, BarrierType bt, double H) {
            const auto r = price_gbm(mp, *BarrierSpec::create(ot, bt, 100.0, H, 100.0), cfg_bar_a);
            const double ref = reiner_rubinstein_bgk(ot, bt, 100.0, 100.0, H, 0.05, 0.01, 0.20, 1.0, 252);
            const double diff = std::fabs(r->price - ref);
            const bool ok = std::isfinite(r->price) && std::isfinite(r->std_error)
                         && diff <= 4.0 * r->std_error + 0.025;
            std::printf("  %-26s mc=%10.5f  bgk=%10.5f  diff=%+.5f  se=%.5f  %s\n",
                        name, r->price, ref, r->price - ref, r->std_error, ok ? "ok" : "FAIL");
            check::record(ok);
        };
        check_bgk("bar_call_upout_bgk", OptionType::Call, BarrierType::UpOut,   125.0);
        check_bgk("bar_call_upin_bgk",  OptionType::Call, BarrierType::UpIn,    125.0);
        check_bgk("bar_call_dnout_bgk", OptionType::Call, BarrierType::DownOut,  80.0);
        check_bgk("bar_call_dnin_bgk",  OptionType::Call, BarrierType::DownIn,   80.0);
        check_bgk("bar_put_upout_bgk",  OptionType::Put,  BarrierType::UpOut,   125.0);
        check_bgk("bar_put_upin_bgk",   OptionType::Put,  BarrierType::UpIn,    125.0);
        check_bgk("bar_put_dnout_bgk",  OptionType::Put,  BarrierType::DownOut,  80.0);
        check_bgk("bar_put_dnin_bgk",   OptionType::Put,  BarrierType::DownIn,   80.0);

        const double rr_cont = reiner_rubinstein_continuous(
            OptionType::Call, BarrierType::UpOut, 100.0, 100.0, 125.0, 0.05, 0.01, 0.20, 1.0);
        double errs[3] = {0.0, 0.0, 0.0};
        const std::size_t ms[3] = {64, 252, 1000};
        const auto bar_uo_spec = *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 100.0, 125.0, 100.0);
        for (int k = 0; k < 3; ++k) {
            SimConfig cfg_r{.paths = kRefinePaths, .steps = ms[k], .seed = 710 + static_cast<std::uint64_t>(k),
                            .sampling = SamplingMode::Antithetic};
            const auto r = price_gbm(mp, bar_uo_spec, cfg_r);
            const double bgk = reiner_rubinstein_bgk(
                OptionType::Call, BarrierType::UpOut, 100.0, 100.0, 125.0, 0.05, 0.01, 0.20, 1.0, ms[k]);
            errs[k] = std::fabs(r->price - rr_cont);
            std::printf("  Barrier UpOut refinement m=%4zu: mc=%.5f cont=%.5f |mc-cont|=%.5f |mc-bgk|=%.5f (se=%.5f)\n",
                        ms[k], r->price, rr_cont, errs[k], std::fabs(r->price - bgk), r->std_error);
        }
        check::is_true("barrier_monotonic_refinement", errs[0] > errs[1] && errs[1] > errs[2]);
    }

    {
        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.01);
        SimConfig cfg_lb{.paths = kMultiPaths, .steps = 252, .seed = 801, .sampling = SamplingMode::Antithetic};

        auto check_lb_bgk = [&](const char* name, OptionType ot, LookbackStyle st, double K) {
            const auto pf = *LookbackSpec::create(ot, st, K);
            const auto r = price_gbm(mp, pf, cfg_lb);
            const double bgk = lookback_bgk(ot, st, 100.0, K, 0.05, 0.01, 0.20, 1.0, 252);
            const double diff = std::fabs(r->price - bgk);
            const bool ok = std::isfinite(r->price) && std::isfinite(r->std_error)
                         && diff <= 4.0 * r->std_error + 0.05;
            std::printf("  %-26s mc=%10.5f  bgk=%10.5f  diff=%+.5f  se=%.5f  %s\n",
                        name, r->price, bgk, r->price - bgk, r->std_error, ok ? "ok" : "FAIL");
            check::record(ok);
            return *r;
        };

        const auto r_fix_c = check_lb_bgk("lb_fixed_call_bgk", OptionType::Call, LookbackStyle::FixedStrike,    100.0);
        (void)check_lb_bgk("lb_fixed_put_bgk",  OptionType::Put,  LookbackStyle::FixedStrike,    100.0);
        (void)check_lb_bgk("lb_float_call_bgk", OptionType::Call, LookbackStyle::FloatingStrike, 100.0);
        (void)check_lb_bgk("lb_float_put_bgk",  OptionType::Put,  LookbackStyle::FloatingStrike, 100.0);

        const double euro_c = black_scholes_price(OptionType::Call, 100.0, 100.0, 0.05, 0.01, 0.20, 1.0);
        check::is_true("lb_fixed_call_ge_euro", r_fix_c.price >= euro_c);

        const double lb_cont = lookback_continuous(
            OptionType::Call, LookbackStyle::FloatingStrike, 100.0, 100.0, 0.05, 0.01, 0.20, 1.0);
        double lb_errs[3] = {0.0, 0.0, 0.0};
        const std::size_t ms[3] = {64, 252, 1000};
        const auto lb_fl = *LookbackSpec::create_floating(OptionType::Call);
        for (int k = 0; k < 3; ++k) {
            SimConfig cfg_r{.paths = kRefinePaths, .steps = ms[k], .seed = 820 + static_cast<std::uint64_t>(k),
                            .sampling = SamplingMode::Antithetic};
            const auto r = price_gbm(mp, lb_fl, cfg_r);
            const double bgk = lookback_bgk(
                OptionType::Call, LookbackStyle::FloatingStrike, 100.0, 100.0, 0.05, 0.01, 0.20, 1.0, ms[k]);
            lb_errs[k] = std::fabs(r->price - lb_cont);
            std::printf("  Lookback FloatCall refinement m=%4zu: mc=%.5f cont=%.5f |mc-cont|=%.5f |mc-bgk|=%.5f (se=%.5f)\n",
                        ms[k], r->price, lb_cont, lb_errs[k], std::fabs(r->price - bgk), r->std_error);
        }
        check::is_true("lookback_monotonic_refinement", lb_errs[0] > lb_errs[1] && lb_errs[1] > lb_errs[2]);
    }

    {
        const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.02);
        const double K = 100.0;
        const std::size_t m = 64;
        SimConfig cfg_g{.paths = kMultiPaths, .steps = m, .seed = 901, .sampling = SamplingMode::Antithetic};

        {
            const auto g = price_gbm_greeks(mp, *GeometricAsianSpec::create(OptionType::Call, K), cfg_g);

            auto kv = [&](double s_, double r_, double sig_, double t_) {
                return kemna_vorst_discrete(OptionType::Call, s_, K, r_, 0.02, sig_, t_, m);
            };
            const double h_s = 1e-3, h_v = 1e-4, h_r = 1e-4, h_t = 1e-4;
            const double p0 = kv(100.0, 0.05, 0.20, 1.0);
            const double ref_d = (kv(100.0 + h_s, 0.05, 0.20, 1.0) - kv(100.0 - h_s, 0.05, 0.20, 1.0)) / (2.0 * h_s);
            const double ref_g = (kv(100.0 + 1e-2, 0.05, 0.20, 1.0) - 2.0 * p0 + kv(100.0 - 1e-2, 0.05, 0.20, 1.0)) / 1e-4;
            const double ref_v = (kv(100.0, 0.05, 0.20 + h_v, 1.0) - kv(100.0, 0.05, 0.20 - h_v, 1.0)) / (2.0 * h_v);
            const double ref_t = (kv(100.0, 0.05, 0.20, 1.0 - h_t) - kv(100.0, 0.05, 0.20, 1.0 + h_t)) / (2.0 * h_t);
            const double ref_r = (kv(100.0, 0.05 + h_r, 0.20, 1.0) - kv(100.0, 0.05 - h_r, 0.20, 1.0)) / (2.0 * h_r);

            check::within_se("geom_asian_delta", g->delta.value, g->delta.std_error, ref_d, 4.0);
            check::within_se("geom_asian_gamma", g->gamma.value, g->gamma.std_error, ref_g, 4.0);
            check::within_se("geom_asian_vega",  g->vega.value,  g->vega.std_error,  ref_v, 4.0);
            check::within_se("geom_asian_theta", g->theta.value, g->theta.std_error, ref_t, 4.0);
            check::within_se("geom_asian_rho",   g->rho.value,   g->rho.std_error,   ref_r, 4.0);
        }

        {
            const auto g = price_gbm_greeks(mp, *LookbackSpec::create_floating(OptionType::Call), cfg_g);
            check::close("lb_float_homogeneity_delta", g->delta.value, g->price.value / mp.s0, 1e-12);
            check::is_true("lb_float_homogeneity_gamma", g->gamma.value == 0.0 && g->gamma.std_error == 0.0);
        }

        {
            auto check_exotic_fd = [&](const char* tag, const SmoothPayoffSpec& smooth_pf) {
                const PayoffSpec pf = to_payoff_spec(smooth_pf);
                const auto g = price_gbm_greeks(mp, smooth_pf, cfg_g);

                auto price_at = [&](MarketParams p_mod) {
                    return price_gbm(p_mod, pf, cfg_g)->price;
                };
                MarketParams sp = mp, sm = mp;
                sp.s0 += 0.5; sm.s0 -= 0.5;
                const double fd_d = (price_at(sp) - price_at(sm)) / 1.0;

                MarketParams gp_p = mp, gp_m = mp;
                gp_p.s0 = mp.s0 * 1.01; gp_m.s0 = mp.s0 * 0.99;
                const double fd_g = (price_gbm_greeks(gp_p, smooth_pf, cfg_g)->delta.value -
                                     price_gbm_greeks(gp_m, smooth_pf, cfg_g)->delta.value) / (0.02 * mp.s0);

                MarketParams vp = mp, vm = mp;
                vp.sigma += 1e-3; vm.sigma -= 1e-3;
                const double fd_v = (price_at(vp) - price_at(vm)) / 2e-3;

                MarketParams rp = mp, rm = mp;
                rp.r += 1e-4; rm.r -= 1e-4;
                const double fd_r = (price_at(rp) - price_at(rm)) / 2e-4;

                std::printf("  %-14s D=%.4f(fd %.4f) G=%.5f(fd %.5f) V=%.4f(fd %.4f) R=%.4f(fd %.4f)\n",
                            tag, g->delta.value, fd_d, g->gamma.value, fd_g,
                            g->vega.value, fd_v, g->rho.value, fd_r);
                const bool ok =
                    std::isfinite(g->delta.value) && std::fabs((g->delta.value - fd_d) / g->delta.std_error) <= 4.0 &&
                    std::isfinite(g->gamma.value) && std::fabs((g->gamma.value - fd_g) / std::max(g->gamma.std_error, 1e-6)) <= 4.0 &&
                    std::isfinite(g->vega.value)  && std::fabs((g->vega.value  - fd_v) / g->vega.std_error)  <= 4.0 &&
                    std::isfinite(g->rho.value)   && std::fabs((g->rho.value   - fd_r) / g->rho.std_error)   <= 4.0 &&
                    std::isfinite(g->theta.value);
                check::is_true(tag, ok);
            };
            check_exotic_fd("arith_asian_5g", *ArithmeticAsianSpec::create(OptionType::Call, K));
            check_exotic_fd("fixed_lb_5g",    *LookbackSpec::create_fixed(OptionType::Call, 105.0));
        }

        {
            const double H = 85.0;
            const std::size_t m_bar = 128;
            SimConfig cfg_b{.paths = kMultiPaths, .steps = m_bar, .seed = 955, .sampling = SamplingMode::Standard};
            GreeksConfig gcfg{};
            gcfg.eps_s0_rel = 1e-2;

            const auto bar_pf = *BarrierSpec::create(OptionType::Call, BarrierType::DownOut, K, H, mp.s0);
            const auto gb = price_barrier_greeks(mp, bar_pf, cfg_b, gcfg);

            MarketParams mp_p = mp, mp_m = mp;
            mp_p.s0 = mp.s0 * (1.0 + gcfg.eps_s0_rel);
            mp_m.s0 = mp.s0 * (1.0 - gcfg.eps_s0_rel);
            const double two_eps = mp_p.s0 - mp_m.s0;

            SimConfig cfg_p = cfg_b; cfg_p.seed = 956;
            SimConfig cfg_m = cfg_b; cfg_m.seed = 957;
            const auto rp = price_gbm(mp_p, bar_pf, cfg_p);
            const auto rm = price_gbm(mp_m, bar_pf, cfg_m);
            const double indep_delta = (rp->price - rm->price) / two_eps;
            const double indep_se = std::sqrt(rp->std_error * rp->std_error +
                                              rm->std_error * rm->std_error) / two_eps;
            const double crn_var_ratio = (indep_se / gb->delta.std_error) * (indep_se / gb->delta.std_error);

            const double bgk_dp = reiner_rubinstein_bgk(
                OptionType::Call, BarrierType::DownOut, mp_p.s0, K, H, mp.r, mp.q, mp.sigma, mp.T, m_bar);
            const double bgk_dm = reiner_rubinstein_bgk(
                OptionType::Call, BarrierType::DownOut, mp_m.s0, K, H, mp.r, mp.q, mp.sigma, mp.T, m_bar);
            const double bgk_delta = (bgk_dp - bgk_dm) / two_eps;

            std::printf("  Barrier DownOut CRN Delta: %.5f (se=%.5f) vs indep=%.5f (se=%.5f) BGK=%.5f var_ratio=%.1fx\n",
                        gb->delta.value, gb->delta.std_error, indep_delta, indep_se, bgk_delta, crn_var_ratio);
            check::within_se("barrier_crn_delta_vs_indep", gb->delta.value, indep_se, indep_delta, 4.0);
            check::is_true("barrier_crn_delta_vs_bgk",
                std::fabs(gb->delta.value - bgk_delta) <= 4.0 * gb->delta.std_error + 0.02);
            check::is_true("barrier_crn_var_ratio_ge_10", crn_var_ratio >= 10.0);
            check::is_true("barrier_other_greeks_finite",
                std::isfinite(gb->vega.value) && std::isfinite(gb->theta.value) && std::isfinite(gb->rho.value));

            const auto uo_pf = *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, K, 125.0, mp.s0);
            const auto guo = price_barrier_greeks(mp, uo_pf, cfg_b, gcfg);
            const double bgk_uo_d = (
                reiner_rubinstein_bgk(OptionType::Call, BarrierType::UpOut, mp_p.s0, K, 125.0, mp.r, mp.q, mp.sigma, mp.T, m_bar) -
                reiner_rubinstein_bgk(OptionType::Call, BarrierType::UpOut, mp_m.s0, K, 125.0, mp.r, mp.q, mp.sigma, mp.T, m_bar)
            ) / two_eps;
            check::is_true("barrier_upout_crn_delta_bgk",
                std::fabs(guo->delta.value - bgk_uo_d) <= 4.0 * guo->delta.std_error + 0.02);
        }
    }
}

void test_heston() {
    std::printf("\n== Heston Full Truncation Euler, COS Oracle & Sensitivities ==\n");

#if defined(PRICER_FAST_TESTS)
    constexpr std::size_t kHestonPaths = 50'000;
#else
    constexpr std::size_t kHestonPaths = 150'000;
#endif

    {
        const double sigma = 0.22;
        const auto hp = *HestonParams::create(100.0, 0.04, sigma * sigma, 2.0, sigma * sigma,
                                              1e-8, -0.5, 1.0, 0.015);
        SimConfig cfg{.paths = kHestonPaths, .steps = 64, .seed = 1101, .sampling = SamplingMode::Antithetic};

        const double bs_c = black_scholes_price(OptionType::Call, 100.0, 100.0, 0.04, 0.015, sigma, 1.0);
        const double bs_p = black_scholes_price(OptionType::Put,  100.0, 100.0, 0.04, 0.015, sigma, 1.0);
        const auto rc = price_heston(hp, *EuropeanSpec::create(OptionType::Call, 100.0), cfg);
        const auto rp = price_heston(hp, *EuropeanSpec::create(OptionType::Put,  100.0), cfg);
        check::within_se("heston_gbm_limit_call", rc->price, rc->std_error, bs_c, 4.0);
        check::within_se("heston_gbm_limit_put",  rp->price, rp->std_error, bs_p, 4.0);
    }

    // Broadie-Kaya (2006) Case I (Feller-violating); published exact price: 6.8061.
    {
        const auto hp_bk = *HestonParams::create(100.0, 0.0319, 0.010201, 6.21, 0.019,
                                                 0.61, -0.7, 1.0, 0.0);
        const double cos_bk = heston_cos_price(OptionType::Call, hp_bk, 100.0, 128, 10.0);
        check::close("heston_cos_bk_case1", cos_bk, 6.8061, 1e-4);

        const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
        const std::size_t ms[4] = {8, 32, 128, 252};
        double bias[4] = {0.0, 0.0, 0.0, 0.0};
        double ses[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 4; ++k) {
            SimConfig cfg{.paths = kHestonPaths, .steps = ms[k],
                          .seed = 1200 + static_cast<std::uint64_t>(k),
                          .sampling = SamplingMode::Antithetic};
            const auto r = price_heston(hp_bk, euro, cfg);
            bias[k] = std::fabs(r->price - cos_bk);
            ses[k] = r->std_error;
            std::printf("  Heston Case I refinement m=%3zu: mc=%.5f cos=%.5f |bias|=%.5f (se=%.5f)\n",
                        ms[k], r->price, cos_bk, bias[k], r->std_error);
        }
        check::is_true("heston_case1_monotonic_bias",
            bias[0] > bias[1] && bias[1] > bias[2] && bias[1] > bias[3]);
        check::is_true("heston_case1_m252_accurate", bias[3] <= 4.0 * ses[3] + 0.02);
    }

    {
        const auto hp_fel = *HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04,
                                                  0.3, -0.5, 1.0, 0.0);
        const double cos_fel = heston_cos_price(OptionType::Call, hp_fel, 100.0, 128, 10.0);
        const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
        const std::size_t ms[3] = {32, 128, 252};
        double bias[3] = {0.0, 0.0, 0.0};
        double se_252 = 0.0;
        for (int k = 0; k < 3; ++k) {
            SimConfig cfg{.paths = kHestonPaths, .steps = ms[k],
                          .seed = 1300 + static_cast<std::uint64_t>(k),
                          .sampling = SamplingMode::Antithetic};
            const auto r = price_heston(hp_fel, euro, cfg);
            bias[k] = std::fabs(r->price - cos_fel);
            if (k == 2) se_252 = r->std_error;
            std::printf("  Heston Feller refinement m=%3zu: mc=%.5f cos=%.5f |bias|=%.5f (se=%.5f)\n",
                        ms[k], r->price, cos_fel, bias[k], r->std_error);
        }
        check::is_true("heston_feller_m252_close", bias[2] <= 4.0 * se_252 + 0.02);
        check::is_true("heston_feller_m252_le_m32", bias[2] <= bias[0] + 4.0 * se_252);
    }

    {
        const auto hp = *HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.5, 1.0, 0.0);
        SimConfig cfg{.paths = 20'000, .steps = 64, .seed = 1401, .sampling = SamplingMode::Standard};

        const auto r_eu = price_heston(hp, *EuropeanSpec::create(OptionType::Call, 100.0), cfg);
        const auto r_ga = price_heston(hp, *GeometricAsianSpec::create(OptionType::Call, 100.0), cfg);
        const auto r_aa = price_heston(hp, *ArithmeticAsianSpec::create(OptionType::Call, 100.0), cfg);
        const auto r_uo = price_heston(hp, *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 100.0, 125.0, 100.0), cfg);
        const auto r_ui = price_heston(hp, *BarrierSpec::create(OptionType::Call, BarrierType::UpIn,  100.0, 125.0, 100.0), cfg);
        const auto r_lb = price_heston(hp, *LookbackSpec::create_fixed(OptionType::Call, 100.0), cfg);

        check::is_true("heston_asian_jensen",
            std::isfinite(r_ga->price) && std::isfinite(r_aa->price) && r_ga->price <= r_aa->price);
        check::close("heston_barrier_crn_parity", r_uo->price + r_ui->price, r_eu->price, 1e-12);
        check::is_true("heston_lookback_ge_euro",
            std::isfinite(r_lb->price) && r_lb->price >= r_eu->price);
    }

    {
        const auto hp_bk = *HestonParams::create(100.0, 0.0319, 0.010201, 6.21, 0.019,
                                                 0.61, -0.7, 1.0, 0.0);
        const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
        SimConfig cfg{.paths = kHestonPaths, .steps = 128, .seed = 1501, .sampling = SamplingMode::Antithetic};
        const auto g_bk = price_heston_greeks(hp_bk, euro, cfg);

        HestonParams sp = hp_bk, sm = hp_bk;
        sp.s0 += 0.5; sm.s0 -= 0.5;
        const double crn_delta = (price_heston(sp, euro, cfg)->price -
                                  price_heston(sm, euro, cfg)->price) / 1.0;

        check::within_se("heston_case1_pw_delta", g_bk->delta.value, g_bk->delta.std_error, crn_delta, 4.0);
        check::is_true("heston_case1_greeks_finite",
            std::isfinite(g_bk->price.value) && std::isfinite(g_bk->delta.value) &&
            std::isfinite(g_bk->d_v0.value) && std::isfinite(g_bk->d_long_run_var.value) &&
            std::isfinite(g_bk->theta.value) && std::isfinite(g_bk->rho.value));

        const auto hp_fel = *HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04,
                                                  0.3, -0.5, 1.0, 0.0);
        const auto g_fel = price_heston_greeks(hp_fel, euro, cfg);

        auto cos_fd = [&](auto mutator, double h) {
            HestonParams p1 = hp_fel, p2 = hp_fel;
            mutator(p1, +h);
            mutator(p2, -h);
            return (heston_cos_price(OptionType::Call, p1, 100.0) -
                    heston_cos_price(OptionType::Call, p2, 100.0)) / (2.0 * h);
        };
        const double ref_delta = cos_fd([](HestonParams& p, double h) { p.s0 += h; }, 1e-3);
        const double ref_dv0   = cos_fd([](HestonParams& p, double h) { p.v0 += h; }, 1e-5);
        const double ref_dlrv  = cos_fd([](HestonParams& p, double h) { p.theta += h; }, 1e-5);
        const double ref_rho   = cos_fd([](HestonParams& p, double h) { p.r += h; }, 1e-5);
        const double ref_theta = -cos_fd([](HestonParams& p, double h) { p.T += h; }, 1e-4);

        std::printf("  Heston Feller Greeks vs COS FD: D=%.4f(%.4f) dv0=%.2f(%.2f) dlrv=%.2f(%.2f) T=%.4f(%.4f) R=%.3f(%.3f)\n",
                    g_fel->delta.value, ref_delta, g_fel->d_v0.value, ref_dv0,
                    g_fel->d_long_run_var.value, ref_dlrv, g_fel->theta.value, ref_theta,
                    g_fel->rho.value, ref_rho);

        auto close_heston_greek = [](const char* name, GreekEstimate g, double ref, double disc_tol) {
            const bool ok = std::isfinite(g.value) && std::isfinite(g.std_error) && g.std_error > 0.0
                         && std::fabs(g.value - ref) <= 4.0 * g.std_error + disc_tol;
            std::printf("  %-26s mc=%10.5f  ref=%10.5f  diff=%+.5f  se=%.5f  %s\n",
                        name, g.value, ref, g.value - ref, g.std_error, ok ? "ok" : "FAIL");
            check::record(ok);
        };
        close_heston_greek("heston_feller_delta", g_fel->delta, ref_delta, 0.005);
        close_heston_greek("heston_feller_dv0",   g_fel->d_v0,  ref_dv0,   1.5);
        close_heston_greek("heston_feller_dlrv",  g_fel->d_long_run_var, ref_dlrv, 1.5);
        close_heston_greek("heston_feller_theta", g_fel->theta, ref_theta, 0.10);
        close_heston_greek("heston_feller_rho",   g_fel->rho,   ref_rho,   0.15);

        const auto hp_v0z = *HestonParams::create(100.0, 0.05, 0.0, 2.0, 0.04, 0.3, -0.5, 1.0, 0.0);
        SimConfig cfg_z{.paths = 40'000, .steps = 128, .seed = 1555, .sampling = SamplingMode::Antithetic};
        const auto g_z = price_heston_greeks(hp_v0z, euro, cfg_z);

        HestonParams hp_z_eps = hp_v0z;
        hp_z_eps.v0 = 1e-4;
        const double ref_dv0_z = (heston_cos_price(OptionType::Call, hp_z_eps, 100.0) -
                                  heston_cos_price(OptionType::Call, hp_v0z, 100.0)) / 1e-4;
        close_heston_greek("heston_v0_zero_dv0_fwd", g_z->d_v0, ref_dv0_z, 3.0);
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
        const auto hp = *HestonParams::create(100.0, 0.0319, 0.010201, 6.21, 0.019, 0.61, -0.7, 1.0, 0.0);
        const auto euro_c = *EuropeanSpec::create(OptionType::Call, 100.0);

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

            const auto euro_p = *EuropeanSpec::create(OptionType::Put, 100.0);
            const auto bar_uo = *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 100.0, 125.0, 100.0);
            const auto lb_fl  = *LookbackSpec::create_floating(OptionType::Call);

            const auto ref_ms    = price_gbm(mp, euro_p, base_s, &pool, &ws);
            const auto ref_bar_g = price_barrier_greeks(mp, bar_uo, base_s, {}, &pool, &ws);
            const auto ref_lb    = price_gbm(mp, lb_fl, base_a, &pool, &ws);

            bool ms_inv = ref_ms.has_value();
            bool bar_inv = ref_bar_g.has_value();
            bool lb_inv = ref_lb.has_value();

            for (std::size_t thr : thread_counts) {
                SimConfig cs = base_s; cs.threads = thr;
                SimConfig ca = base_a; ca.threads = thr;
                const auto rms = price_gbm(mp, euro_p, cs, &pool, &ws);
                const auto rbg = price_barrier_greeks(mp, bar_uo, cs, {}, &pool, &ws);
                const auto rlb = price_gbm(mp, lb_fl, ca, &pool, &ws);

                ms_inv = ms_inv && rms.has_value()
                    && bits_eq(rms->price, ref_ms->price)
                    && bits_eq(rms->std_error, ref_ms->std_error);
                bar_inv = bar_inv && rbg.has_value()
                    && ge_bits_eq(rbg->price, ref_bar_g->price)
                    && ge_bits_eq(rbg->delta, ref_bar_g->delta)
                    && ge_bits_eq(rbg->vega, ref_bar_g->vega)
                    && ge_bits_eq(rbg->theta, ref_bar_g->theta)
                    && ge_bits_eq(rbg->rho, ref_bar_g->rho);
                lb_inv = lb_inv && rlb.has_value()
                    && bits_eq(rlb->price, ref_lb->price)
                    && bits_eq(rlb->std_error, ref_lb->std_error);
            }
            check::is_true("bitwise_invariance_gbm_multistep_1_2_4_6T", ms_inv);
            check::is_true("bitwise_invariance_barrier_greeks_1_2_4_6T", bar_inv);
            check::is_true("bitwise_invariance_lookback_anti_1_2_4_6T", lb_inv);
        }

        {
            const std::size_t n_paths = 24'580;
            SimConfig base_a{.paths = n_paths, .steps = 24, .seed = 999, .threads = 1,
                             .sampling = SamplingMode::Antithetic};

            const auto ref_null = price_heston(hp, euro_c, base_a, nullptr, nullptr);
            const auto ref_hg   = price_heston_greeks(hp, euro_c, base_a, {}, &pool, &ws);

            bool hest_inv = ref_null.has_value();
            bool hest_g_inv = ref_hg.has_value();
            for (std::size_t thr : thread_counts) {
                SimConfig ca = base_a; ca.threads = thr;
                const auto rh  = price_heston(hp, euro_c, ca, &pool, &ws);
                const auto rhg = price_heston_greeks(hp, euro_c, ca, {}, &pool, &ws);
                hest_inv = hest_inv && rh.has_value()
                    && bits_eq(rh->price, ref_null->price)
                    && bits_eq(rh->std_error, ref_null->std_error);
                hest_g_inv = hest_g_inv && rhg.has_value()
                    && ge_bits_eq(rhg->price, ref_hg->price)
                    && ge_bits_eq(rhg->delta, ref_hg->delta)
                    && ge_bits_eq(rhg->d_v0, ref_hg->d_v0)
                    && ge_bits_eq(rhg->d_long_run_var, ref_hg->d_long_run_var)
                    && ge_bits_eq(rhg->theta, ref_hg->theta)
                    && ge_bits_eq(rhg->rho, ref_hg->rho);
            }
            check::is_true("bitwise_invariance_heston_price_1_2_4_6T", hest_inv);
            check::is_true("bitwise_invariance_heston_greeks_1_2_4_6T", hest_g_inv);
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
    test_black_scholes_chain_and_iv();
    test_stats_and_european();
    test_exotics_and_greeks();
    test_heston();
    test_thread_pool();
    return check::summary();
}

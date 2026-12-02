// Held-out PGO training workload for libpricer.
// Intentionally uses contract parameters, chain sizes, step counts, and RNG seeds
// distinct from bench/bench_pricer.cpp so PGO speedups reflect real generalization
// rather than overfitting to the benchmark inputs.

#include "pricer/pricer.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace pricer;

volatile double g_sink = 0.0;

void consume(double v) noexcept {
    g_sink = g_sink + v;
}

void train_core_math_rng_stats() {
    constexpr std::size_t kN = 1024;
    std::vector<double> xs(kN), ys(kN), zs(kN), ws(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kN - 1);
        xs[i] = -6.0 + 12.0 * t;
    }

    exp_batch(xs.data(), ys.data(), kN);
    log_batch(ys.data(), zs.data(), kN);
    sincos_batch(xs.data(), ys.data(), zs.data(), kN);
    norm_cdf_and_pdf_batch(xs.data(), ys.data(), zs.data(), kN);
    norm_cdf_batch(xs.data(), ws.data(), kN);
    consume(norm_cdf(-1.25) + ys[kN / 2] + zs[kN / 2] + ws[kN - 1]);

    // Tail-region exercises for Cody Region 3 cold branch profiling.
    alignas(64) double tails[kStrip];
    for (std::size_t i = 0; i < kStrip; ++i) {
        tails[i] = -12.0 + 0.35 * static_cast<double>(i);
    }
    norm_cdf_and_pdf_batch(tails, ys.data(), zs.data(), kStrip);
    consume(ys[0] + zs[0]);

    Xoshiro256PlusPlus srng(1001ULL);
    srng.jump();
    srng.long_jump();
    consume(srng.next_uniform_open01());

    ChunkRng crng = ChunkRng::from_chunk(1002ULL, 3ULL);
    alignas(64) std::uint64_t u64s[kStrip];
    alignas(64) double u1[kStrip], u2[kStrip], z0[kStrip], z1[kStrip];
    for (int iter = 0; iter < 64; ++iter) {
        crng.next_u64(u64s);
        ChunkRng::bits_to_open01_batch(u64s, u1, kStrip);
        crng.next_uniform_open01(u2);
        ChunkRng::box_muller_from_uniforms(u1, u2, z0, z1, kStrip);
        crng.next_normals_pair(z0, z1);
    }

    ChunkAccum acc;
    acc.add_full_strip(z0);
    acc.add_partial(z1, 19);
    acc.add_scalar(0.25);
    const WorkerAccum w = acc.finalize();
    const WorkerAccum merged = merge_chan(w, w);
    const PricingResult pr = to_pricing_result(merged);
    const GreekEstimate ge = to_greek_estimate(merged);
    consume(pr.price + ge.value);

    // Touch validation / error strings in types.cpp.
    const auto bad = MarketParams::create(-1.0, 0.03, 0.2, 1.0);
    if (!bad.has_value()) {
        consume(static_cast<double>(to_string(bad.error()).size()));
    }
}

void train_black_scholes() {
    // Held-out chain sizes (distinct from 64 / 1024 / 16384 in bench_pricer),
    // including non-multiple-of-64 tails, calls and puts, and negative/positive rates.
    for (std::size_t n : {std::size_t{250}, std::size_t{4000}}) {
        OptionChainSoA chain(n);
        ChainGreeksSoA greeks(n);
        AlignedBuffer prices(chain.padded_n);
        std::vector<double> raw_prices(n);
        std::vector<double> ivs(n);

        Xoshiro256PlusPlus rng(1003ULL ^ static_cast<std::uint64_t>(n));
        for (std::size_t i = 0; i < n; ++i) {
            const double S = (i % 3 == 0) ? 42.0 : ((i % 3 == 1) ? 85.0 : 250.0);
            const double K = S * (0.65 + 0.75 * rng.next_uniform_open01());
            const double r = (i % 3 == 0) ? -0.015 : ((i % 3 == 1) ? 0.035 : 0.07);
            const double q = (i % 2 == 0) ? 0.015 : 0.03;
            const double sig = 0.12 + 0.55 * rng.next_uniform_open01();
            const double tau = (i % 3 == 0) ? 0.25 : ((i % 3 == 1) ? 0.75 : 2.5);
            chain.set(i, S, K, r, q, sig, tau);
        }

        const int reps = (n <= 250) ? 80 : 12;
        for (int rep = 0; rep < reps; ++rep) {
            for (OptionType ot : {OptionType::Call, OptionType::Put}) {
                price_chain(ot, chain, prices);
                price_chain(ot, chain, raw_prices.data());
                price_and_greeks_chain(ot, chain, greeks);
                implied_vol_chain(ot, chain, prices.data(), ivs.data());
                consume(prices[n - 1] + raw_prices[0] + greeks.theta[n - 1] + ivs[n / 2]);
            }
        }
    }

    const double sp = black_scholes_price(OptionType::Call, 85.0, 90.0, 0.035, 0.015, 0.28, 0.75);
    const GreeksResult sg = black_scholes_greeks(OptionType::Put, 250.0, 240.0, 0.07, 0.03, 0.22, 2.5);
    const double siv = black_scholes_implied_vol(OptionType::Call, 85.0, 90.0, 0.035, 0.015, 0.75, sp);
    consume(sp + sg.gamma + siv);
}

void train_monte_carlo(ThreadPool& pool, std::size_t phys_cores) {
    MCWorkspace ws;
    ws.reserve_for_paths(200'000, SamplingMode::Standard);

    // Held-out market & Heston regimes (distinct from bench_pricer's S0=100, r=0.05, sigma=0.2, T=1).
    const auto mp1 = *MarketParams::create(42.0, -0.015, 0.32, 0.75, 0.015);
    const auto mp2 = *MarketParams::create(85.0,  0.035, 0.26, 0.25, 0.030);
    const auto mp3 = *MarketParams::create(250.0, 0.070, 0.18, 2.50, 0.015);

    const auto hp1 = *HestonParams::create(85.0, 0.035, 0.05, 3.1, 0.045, 0.45, -0.60, 0.75, 0.015);
    const auto hp2 = *HestonParams::create(250.0, 0.070, 0.03, 1.8, 0.035, 0.35, -0.40, 1.50, 0.030);

    const std::size_t thread_modes[2] = {1, phys_cores};

    // 1. Exact 1-step European GBM (plain, antithetic, 5-Greeks; calls & puts; 1T & MT).
    for (std::size_t thr : thread_modes) {
        for (SamplingMode mode : {SamplingMode::Standard, SamplingMode::Antithetic}) {
            for (OptionType ot : {OptionType::Call, OptionType::Put}) {
                const auto euro = *EuropeanSpec::create(ot, ot == OptionType::Call ? 88.0 : 82.0);
                SimConfig cfg{
                    .paths = 65'536,
                    .steps = 1,
                    .seed = 1010ULL + thr,
                    .threads = thr,
                    .sampling = mode,
                    .force_multi_step = false,
                };
                consume(price_gbm(mp2, euro, cfg, &pool, &ws)->price);
                consume(price_gbm_greeks(mp2, euro, cfg, {}, &pool, &ws)->gamma.value);
            }
        }
    }

    // 2. Multi-step GBM (European forced, GeomAsian, ArithAsian, Barrier, Lookback Fixed & Floating).
    for (std::size_t thr : thread_modes) {
        SimConfig cfg_std{
            .paths = 16'384,
            .steps = 126,
            .seed = 1012ULL + thr,
            .threads = thr,
            .sampling = SamplingMode::Standard,
            .force_multi_step = true,
        };
        SimConfig cfg_anti = cfg_std;
        cfg_anti.sampling = SamplingMode::Antithetic;
        cfg_anti.steps = 50;

        for (OptionType ot : {OptionType::Call, OptionType::Put}) {
            const auto euro = *EuropeanSpec::create(ot, 45.0);
            const auto ga   = *GeometricAsianSpec::create(ot, 40.0);
            const auto aa   = *ArithmeticAsianSpec::create(ot, 42.0);
            const auto lbfx = *LookbackSpec::create_fixed(ot, 44.0);
            const auto lbfl = *LookbackSpec::create_floating(ot);

            consume(price_gbm(mp1, euro, cfg_std, &pool, &ws)->price);
            consume(price_gbm(mp1, euro, cfg_anti, &pool, &ws)->price);
            consume(price_gbm(mp1, ga, cfg_std, &pool, &ws)->price);
            consume(price_gbm(mp1, aa, cfg_std, &pool, &ws)->price);
            consume(price_gbm(mp1, lbfx, cfg_std, &pool, &ws)->price);
            consume(price_gbm(mp1, lbfl, cfg_anti, &pool, &ws)->price);

            // Multi-step 5-Greeks across all smooth payoffs (reduced path count to stay fast).
            SimConfig cfg_g = cfg_anti;
            cfg_g.paths = 4'096;
            consume(price_gbm_greeks(mp1, euro, cfg_g, {}, &pool, &ws)->delta.value);
            consume(price_gbm_greeks(mp1, ga, cfg_g, {}, &pool, &ws)->gamma.value);
            consume(price_gbm_greeks(mp1, aa, cfg_g, {}, &pool, &ws)->vega.value);
            consume(price_gbm_greeks(mp1, lbfx, cfg_g, {}, &pool, &ws)->rho.value);
            consume(price_gbm_greeks(mp1, lbfl, cfg_g, {}, &pool, &ws)->theta.value);
        }

        // Barriers (all 4 types) + Barrier Greeks.
        const auto bar_uo = *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 250.0, 310.0, mp3.s0);
        const auto bar_di = *BarrierSpec::create(OptionType::Put, BarrierType::DownIn, 240.0, 195.0, mp3.s0);
        consume(price_gbm(mp3, bar_uo, cfg_std, &pool, &ws)->price);
        consume(price_gbm(mp3, bar_di, cfg_anti, &pool, &ws)->price);

        SimConfig cfg_bg = cfg_std;
        cfg_bg.paths = 4'096;
        cfg_bg.steps = 50;
        consume(price_barrier_greeks(mp3, bar_uo, cfg_bg, {}, &pool, &ws)->delta.value);
        cfg_bg.sampling = SamplingMode::Antithetic;
        consume(price_barrier_greeks(mp3, bar_di, cfg_bg, {}, &pool, &ws)->vega.value);
    }

    // 3. Heston FTE pricing (all payoff types, 1T & MT, Standard & Antithetic) + Heston Greeks.
    for (std::size_t thr : thread_modes) {
        SimConfig cfg_h{
            .paths = 16'384,
            .steps = 126,
            .seed = 1018ULL + thr,
            .threads = thr,
            .sampling = SamplingMode::Standard,
        };
        SimConfig cfg_ha = cfg_h;
        cfg_ha.sampling = SamplingMode::Antithetic;

        const auto euro_c = *EuropeanSpec::create(OptionType::Call, 85.0);
        const auto euro_p = *EuropeanSpec::create(OptionType::Put, 245.0);
        const auto ga_c   = *GeometricAsianSpec::create(OptionType::Call, 85.0);
        const auto aa_p   = *ArithmeticAsianSpec::create(OptionType::Put, 85.0);
        const auto bar_uo = *BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 85.0, 112.0, hp1.s0);
        const auto lb_fl  = *LookbackSpec::create_floating(OptionType::Call);

        consume(price_heston(hp1, euro_c, cfg_h, &pool, &ws)->price);
        consume(price_heston(hp1, euro_c, cfg_ha, &pool, &ws)->price);
        consume(price_heston(hp2, euro_p, cfg_h, &pool, &ws)->price);

        SimConfig cfg_hs = cfg_h;
        cfg_hs.paths = 4'096;
        cfg_hs.steps = 50;
        consume(price_heston(hp1, ga_c, cfg_hs, &pool, &ws)->price);
        consume(price_heston(hp1, aa_p, cfg_hs, &pool, &ws)->price);
        consume(price_heston(hp1, bar_uo, cfg_hs, &pool, &ws)->price);
        consume(price_heston(hp1, lb_fl, cfg_hs, &pool, &ws)->price);

        consume(price_heston_greeks(hp1, euro_c, cfg_hs, {}, &pool, &ws)->d_v0.value);
        cfg_hs.sampling = SamplingMode::Antithetic;
        consume(price_heston_greeks(hp1, ga_c, cfg_hs, {}, &pool, &ws)->delta.value);
    }

    // Exercise stack-buffer path (workspace == nullptr) and non-multiple-of-128 partial tails.
    SimConfig cfg_tail{
        .paths = 4'217,
        .steps = 50,
        .seed = 1020ULL,
        .threads = 1,
        .sampling = SamplingMode::Standard,
    };
    const auto euro_tail = *EuropeanSpec::create(OptionType::Call, 85.0);
    consume(price_gbm(mp2, euro_tail, cfg_tail, nullptr, nullptr)->price);
    consume(price_heston(hp1, euro_tail, cfg_tail, nullptr, nullptr)->price);
}

} // namespace

int main() {
    const std::size_t phys_cores = physical_core_count();
    ThreadPool pool(phys_cores, true);

    train_core_math_rng_stats();
    train_black_scholes();
    train_monte_carlo(pool, phys_cores);

    std::printf("pgo_train complete (cores=%zu, sink=%.6g)\n", phys_cores, g_sink);
    return 0;
}

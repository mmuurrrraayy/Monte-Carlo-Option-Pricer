// Held-out PGO training workload for libpricer (European GBM core).
// Intentionally uses contract parameters, step counts, and RNG seeds distinct from
// bench/bench_pricer.cpp so PGO speedups reflect real generalization rather than
// overfitting to the benchmark inputs.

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
    for (OptionType ot : {OptionType::Call, OptionType::Put}) {
        const double sp = black_scholes_price(ot, 85.0, 90.0, 0.035, 0.015, 0.28, 0.75);
        const GreeksResult sg = black_scholes_greeks(ot, 250.0, 240.0, 0.07, 0.03, 0.22, 2.5);
        const GreeksResult sg_exp = black_scholes_greeks(ot, 85.0, 80.0, 0.03, 0.0, 0.2, 0.0);
        const GreeksResult sg_zv = black_scholes_greeks(ot, 85.0, 80.0, 0.03, 0.0, 0.0, 0.5);
        consume(sp + sg.gamma + sg_exp.price + sg_zv.delta);
    }
}

void train_monte_carlo(ThreadPool& pool, std::size_t phys_cores) {
    MCWorkspace ws;
    ws.reserve_for_paths(200'000, SamplingMode::Standard);

    // Held-out market regimes distinct from bench_pricer's S0=100, r=0.05, sigma=0.2, T=1.
    const auto mp1 = *MarketParams::create(42.0, -0.015, 0.32, 0.75, 0.015);
    const auto mp2 = *MarketParams::create(85.0,  0.035, 0.26, 0.25, 0.030);
    const auto mp3 = *MarketParams::create(250.0, 0.070, 0.18, 2.50, 0.015);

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

    // 2. Multi-step European GBM (plain, antithetic, 5-Greeks; calls & puts; 1T & MT).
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
            const auto euro1 = *EuropeanSpec::create(ot, 45.0);
            const auto euro3 = *EuropeanSpec::create(ot, 240.0);

            consume(price_gbm(mp1, euro1, cfg_std, &pool, &ws)->price);
            consume(price_gbm(mp1, euro1, cfg_anti, &pool, &ws)->price);
            consume(price_gbm(mp3, euro3, cfg_std, &pool, &ws)->price);

            SimConfig cfg_g_std = cfg_std;
            cfg_g_std.paths = 8'192;
            cfg_g_std.steps = 50;
            SimConfig cfg_g_anti = cfg_g_std;
            cfg_g_anti.sampling = SamplingMode::Antithetic;
            consume(price_gbm_greeks(mp1, euro1, cfg_g_std, {}, &pool, &ws)->delta.value);
            consume(price_gbm_greeks(mp1, euro1, cfg_g_anti, {}, &pool, &ws)->gamma.value);
        }
    }

    // Exercise stack-buffer path (workspace == nullptr) and non-multiple-of-128 partial tails.
    SimConfig cfg_tail{
        .paths = 4'217,
        .steps = 50,
        .seed = 1020ULL,
        .threads = 1,
        .sampling = SamplingMode::Standard,
        .force_multi_step = true,
    };
    const auto euro_tail = *EuropeanSpec::create(OptionType::Call, 85.0);
    consume(price_gbm(mp2, euro_tail, cfg_tail, nullptr, nullptr)->price);
    cfg_tail.force_multi_step = false;
    consume(price_gbm_greeks(mp2, euro_tail, cfg_tail, {}, nullptr, nullptr)->rho.value);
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

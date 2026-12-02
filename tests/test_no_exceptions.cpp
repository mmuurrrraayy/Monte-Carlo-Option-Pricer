// Verifies all public headers and the exact shipped libpricer static library
// build and run with C++ exceptions and RTTI disabled.

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
#error "test_no_exceptions must be compiled with C++ exceptions disabled"
#endif

#if defined(__cpp_rtti) || defined(__GXX_RTTI) || defined(_CPPRTTI)
#error "test_no_exceptions must be compiled with RTTI disabled"
#endif

#include "pricer/core/dual.hpp"
#include "pricer/core/math.hpp"
#include "pricer/core/rng.hpp"
#include "pricer/core/stats.hpp"
#include "pricer/core/types.hpp"
#include "pricer/engines/black_scholes.hpp"
#include "pricer/engines/monte_carlo.hpp"
#include "pricer/engines/thread_pool.hpp"
#include "pricer/pricer.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>

int main() {
    using namespace pricer;

    bool ok = true;

    const auto m_ok = MarketParams::create(100.0, -0.01, 0.2, 1.0, 0.02);
    const auto m_bad = MarketParams::create(-5.0, 0.05, 0.2, 1.0);
    const auto h_ok = HestonParams::create(100.0, 0.03, 0.04, 2.0, 0.04, 0.3, -0.5, 1.0, 0.01);
    ok = ok && m_ok.has_value() && !m_bad.has_value()
            && m_bad.error() == ValidationError::NonPositiveSpot
            && h_ok.has_value()
            && !to_string(m_bad.error()).empty();

    alignas(64) double xs[4] = {-2.0, 0.0, 1.0, 2.0};
    alignas(64) double ex[4]{}, lx[4]{}, s[4]{}, c[4]{}, nc[4]{};
    exp_batch(xs, ex, 4);
    log_batch(ex, lx, 4);
    sincos_batch(xs, s, c, 4);
    norm_cdf_batch(xs, nc, 4);
    ok = ok && std::isfinite(lx[0] + lx[3]) && std::isfinite(s[2] + c[2])
            && std::isfinite(nc[0] + nc[3]) && std::isfinite(norm_cdf(0.5));

    ChunkRng rng = ChunkRng::from_chunk(42ULL, 0ULL);
    alignas(64) double z0[kStrip]{}, z1[kStrip]{};
    rng.next_normals_pair(z0, z1);
    ok = ok && std::isfinite(z0[0]) && std::isfinite(z1[kStrip - 1]);

    const auto d = exp(Dual<double>::variable(1.0));
    const auto j = max(Jet<double, 3>::variable<0>(110.0) - 100.0, 0.0);
    ok = ok && std::isfinite(d.d) && std::fabs(j.d[0] - 1.0) < 1e-12;

    OptionChainSoA chain(5);
    ChainGreeksSoA greeks(5);
    AlignedBuffer prices(chain.padded_n);
    AlignedBuffer ivs(chain.padded_n);
    ok = ok && chain.is_allocated() && greeks.is_allocated();
    for (std::size_t i = 0; i < chain.count; ++i) {
        chain.set(i, 100.0, 90.0 + 5.0 * static_cast<double>(i), 0.03, 0.01, 0.25, 1.0);
    }
    price_chain(OptionType::Call, chain, prices.data());
    price_and_greeks_chain(OptionType::Call, chain, greeks);
    implied_vol_chain(OptionType::Call, chain, prices.data(), ivs.data());
    const double scalar_p = black_scholes_price(OptionType::Call, 100.0, 100.0, 0.03, 0.01, 0.25, 1.0);
    const auto jet_p = black_scholes_price_ad<OptionType::Call>(
        Jet<double, 3>::variable<0>(100.0),
        Jet<double, 3>::constant(100.0),
        Jet<double, 3>::variable<2>(0.03),
        Jet<double, 3>::constant(0.01),
        Jet<double, 3>::variable<1>(0.25),
        Jet<double, 3>::constant(1.0));
    ok = ok && std::isfinite(scalar_p)
            && std::fabs(prices[2] - scalar_p) < 1e-12
            && std::fabs(greeks.price[2] - scalar_p) < 1e-12
            && std::fabs(ivs[2] - 0.25) < 1e-11
            && std::isfinite(jet_p.d[0]);

    {
        const auto mp = MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.01);
        const auto hp = HestonParams::create(100.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.5, 1.0, 0.01);
        const auto euro_call = EuropeanSpec::create(OptionType::Call, 100.0);
        const auto geom_asian = GeometricAsianSpec::create(OptionType::Call, 100.0);
        const auto arith_asian = ArithmeticAsianSpec::create(OptionType::Put, 100.0);
        const auto barrier_uo = BarrierSpec::create(OptionType::Call, BarrierType::UpOut, 100.0, 130.0, 100.0);
        const auto lb_float = LookbackSpec::create_floating(OptionType::Call);

        ok = ok && mp.has_value() && hp.has_value() && euro_call.has_value()
                && geom_asian.has_value() && arith_asian.has_value()
                && barrier_uo.has_value() && lb_float.has_value();

        if (ok) {
            MCWorkspace ws;
            SimConfig cfg{};
            cfg.paths = 256;
            cfg.steps = 16;
            cfg.seed = 7;
            cfg.sampling = SamplingMode::Antithetic;

            const auto r_euro = price_gbm(*mp, *euro_call, cfg, nullptr, &ws);
            const auto g_euro = price_gbm_greeks(*mp, *euro_call, cfg, {}, nullptr, &ws);

            SimConfig cfg_std = cfg;
            cfg_std.sampling = SamplingMode::Standard;
            const auto r_gasian = price_gbm(*mp, *geom_asian, cfg_std, nullptr, &ws);
            const auto r_aasian = price_gbm(*mp, *arith_asian, cfg_std, nullptr, &ws);
            const auto g_bar = price_barrier_greeks(*mp, *barrier_uo, cfg_std, {}, nullptr, &ws);
            const auto r_lb = price_gbm(*mp, *lb_float, cfg_std, nullptr, &ws);
            const auto g_hest = price_heston_greeks(*hp, *euro_call, cfg, {}, nullptr, &ws);

            ThreadPool pool(2, true);
            SimConfig cfg_mt{};
            cfg_mt.paths = 16384;
            cfg_mt.steps = 1;
            cfg_mt.seed = 11;
            cfg_mt.threads = 2;
            const auto r_mt = price_gbm(*mp, *euro_call, cfg_mt, &pool, &ws);
            SimConfig cfg_st = cfg_mt;
            cfg_st.threads = 1;
            const auto r_st = price_gbm(*mp, *euro_call, cfg_st, &pool, &ws);

            ok = ok && r_euro.has_value() && std::isfinite(r_euro->price)
                    && g_euro.has_value() && std::isfinite(g_euro->gamma.value)
                    && r_gasian.has_value() && std::isfinite(r_gasian->price)
                    && r_aasian.has_value() && std::isfinite(r_aasian->price)
                    && g_bar.has_value() && std::isfinite(g_bar->delta.value)
                    && r_lb.has_value() && std::isfinite(r_lb->price)
                    && g_hest.has_value() && std::isfinite(g_hest->delta.value)
                    && r_mt.has_value() && r_st.has_value()
                    && r_mt->price == r_st->price
                    && r_mt->std_error == r_st->std_error;
        }
    }

    std::printf("test_no_exceptions: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

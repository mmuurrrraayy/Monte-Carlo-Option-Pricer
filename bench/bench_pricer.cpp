#include "pricer/pricer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(PRICER_USE_GOOGLE_BENCHMARK)
#include <benchmark/benchmark.h>
#endif

namespace {

using namespace pricer;

// Compiler barrier / sink to prevent dead-code elimination without fencing.
template <typename T>
inline void do_not_optimize(const T& value) noexcept {
    asm volatile("" : : "r,m"(value) : "memory");
}

inline void bench_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline std::uint64_t read_tsc_end() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi) : : "rcx");
    return (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
#else
    return static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

double calibrate_ns_per_cycle() {
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t c0 = read_tsc_end();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.025) {
        bench_cpu_relax();
    }
    const std::uint64_t c1 = read_tsc_end();
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return ns / static_cast<double>(c1 - c0);
}

std::string cpu_brand() {
#if defined(__x86_64__)
    unsigned int regs[4] = {0, 0, 0, 0};
    char brand[49] = {0};
    asm volatile("cpuid"
                 : "=a"(regs[0]), "=b"(regs[1]), "=c"(regs[2]), "=d"(regs[3])
                 : "a"(0x80000000u), "c"(0u));
    if (regs[0] < 0x80000004u) return "unknown";
    for (unsigned int i = 0; i < 3; ++i) {
        asm volatile("cpuid"
                     : "=a"(regs[0]), "=b"(regs[1]), "=c"(regs[2]), "=d"(regs[3])
                     : "a"(0x80000002u + i), "c"(0u));
        std::memcpy(brand + i * 16, regs, 16);
    }
    std::string s(brand);
#else
    std::string s("unknown");
#endif
    while (!s.empty() && s.back() == ' ') s.pop_back();
    const auto b = s.find_first_not_of(' ');
    return b == std::string::npos ? s : s.substr(b);
}

struct LatencyStats {
    double min_ns = 0.0;
    double max_ns = 0.0;
    double p50_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double ns_per_item = 0.0;
    double m_items_per_sec = 0.0;
};

double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(idx);
    const auto hi = (std::min)(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

LatencyStats summarize_ns(std::vector<double> samples_ns, std::size_t items_per_call) {
    std::sort(samples_ns.begin(), samples_ns.end());
    LatencyStats st{};
    st.min_ns = samples_ns.front();
    st.max_ns = samples_ns.back();
    st.p50_ns = percentile(samples_ns, 0.50);
    st.p95_ns = percentile(samples_ns, 0.95);
    st.p99_ns = percentile(samples_ns, 0.99);
    st.ns_per_item = st.p50_ns / static_cast<double>(items_per_call);
    st.m_items_per_sec = 1e3 / st.ns_per_item;
    return st;
}

template <typename Fn>
double measure_once_ns(Fn&& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count();
}

void bench_european_gbm(ThreadPool& pool, MCWorkspace& ws, std::size_t phys_cores) {
    std::printf("=== [1] European GBM Monte Carlo (1T vs %zuT Pinned) ===\n", phys_cores);
    std::printf("Params: Call S0=100 K=100 r=0.05 q=0.0 sigma=0.20 T=1.0\n");
    std::printf("Protocol: round-robin warm-up (2 rounds) + measured rounds\n\n");

    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);

    std::printf("%-30s %9s %4s %9s %9s %9s %9s %10s\n",
                "Workload", "Paths", "Thr", "p50 (ms)", "p95 (ms)", "p99 (ms)", "ns/path", "M paths/s");

    auto run_pair_1t_mt = [&](const char* label, std::size_t paths, std::size_t steps,
                              bool force_ms, bool anti, bool greeks, int rounds) {
        const std::size_t thrs[2] = {1, phys_cores};
        std::vector<double> samples[2];
        samples[0].reserve(static_cast<std::size_t>(rounds));
        samples[1].reserve(static_cast<std::size_t>(rounds));
        constexpr int kWarmup = 2;

        for (int r = 0; r < kWarmup + rounds; ++r) {
            for (int ti = 0; ti < 2; ++ti) {
                SimConfig cfg{
                    .paths = paths,
                    .steps = steps,
                    .seed = 42,
                    .threads = thrs[ti],
                    .sampling = anti ? SamplingMode::Antithetic : SamplingMode::Standard,
                    .force_multi_step = force_ms,
                };
                const double ns = measure_once_ns([&]() {
                    if (greeks) {
                        const auto res = price_gbm_greeks(mp, euro, cfg, {}, &pool, &ws);
                        do_not_optimize(res->price.value + res->gamma.value + res->theta.value);
                    } else {
                        const auto res = price_gbm(mp, euro, cfg, &pool, &ws);
                        do_not_optimize(res->price);
                    }
                });
                if (r >= kWarmup) {
                    samples[ti].push_back(ns);
                }
            }
        }

        for (int ti = 0; ti < 2; ++ti) {
            const LatencyStats st = summarize_ns(std::move(samples[ti]), paths);
            std::printf("%-30s %9zu %3zuT %9.3f %9.3f %9.3f %9.2f %10.2f\n",
                        label, paths, thrs[ti],
                        st.p50_ns * 1e-6, st.p95_ns * 1e-6, st.p99_ns * 1e-6,
                        st.ns_per_item, st.m_items_per_sec);
        }
    };

    for (std::size_t N : {std::size_t{100'000}, std::size_t{1'000'000}, std::size_t{10'000'000}}) {
        const int rounds = (N <= 1'000'000) ? 15 : 9;
        run_pair_1t_mt("GBM Euro 1-step Plain", N, 1, false, false, false, rounds);
        run_pair_1t_mt("GBM Euro 1-step Antithetic", N, 1, false, true, false, rounds);
    }
    run_pair_1t_mt("GBM Euro 1-step 5-Greeks", 100'000, 1, false, false, true, 15);
    run_pair_1t_mt("GBM Euro 1-step 5-Greeks", 250'000, 1, false, false, true, 15);
    run_pair_1t_mt("GBM Euro 1-step 5-Greeks", 1'000'000, 1, false, false, true, 9);
    std::printf("\n");

    for (std::size_t N : {std::size_t{100'000}, std::size_t{250'000}, std::size_t{1'000'000}}) {
        const int rounds = (N <= 250'000) ? 9 : 5;
        run_pair_1t_mt("GBM Euro 252-step Plain", N, 252, true, false, false, rounds);
        run_pair_1t_mt("GBM Euro 252-step Antithetic", N, 252, true, true, false, rounds);
    }
    run_pair_1t_mt("GBM Euro 252-step 5-Greeks", 100'000, 252, true, false, true, 5);
    run_pair_1t_mt("GBM Euro 252-step 5-Greeks", 250'000, 252, true, false, true, 5);
    std::printf("\n");
}

void bench_thread_scaling(ThreadPool& pool, MCWorkspace& ws, std::size_t phys_cores) {
    std::printf("=== [2] Multi-Core Scaling Sweep & Bitwise Reproducibility (N = 1,000,000 x 252 steps) ===\n");

    std::vector<std::size_t> thread_counts = {1, 2, 4};
    if (phys_cores > 4) {
        thread_counts.push_back(phys_cores);
    }

    const std::size_t N = 1'000'000;
    const std::size_t steps = 252;
    constexpr int kWarmup = 1;
    constexpr int kRounds = 5;

    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);

    std::printf("\n-- GBM 252-step Plain (N=1,000,000) --\n");
    std::vector<std::vector<double>> times(thread_counts.size());
    std::vector<PricingResult> results(thread_counts.size());

    // Interleave thread counts each round to reduce thermal drift bias.
    for (int r = 0; r < kWarmup + kRounds; ++r) {
        for (std::size_t ti = 0; ti < thread_counts.size(); ++ti) {
            SimConfig cfg{
                .paths = N,
                .steps = steps,
                .seed = 42,
                .threads = thread_counts[ti],
                .sampling = SamplingMode::Standard,
                .force_multi_step = true,
            };
            PricingResult res{};
            const double ns = measure_once_ns([&]() {
                res = *price_gbm(mp, euro, cfg, &pool, &ws);
                do_not_optimize(res.price);
            });
            results[ti] = res;
            if (r >= kWarmup) {
                times[ti].push_back(ns);
            }
        }
    }

    double t1_ms = 0.0;
    std::printf("%7s %10s %9s %10s %10s %16s %10s\n",
                "Threads", "p50 (ms)", "Speedup", "Eff.", "Spread %", "Price", "BitwiseEq");
    for (std::size_t ti = 0; ti < thread_counts.size(); ++ti) {
        const LatencyStats st = summarize_ns(times[ti], N);
        const double med_ms = st.p50_ns * 1e-6;
        if (ti == 0) t1_ms = med_ms;
        const double speedup = t1_ms / med_ms;
        const double eff = speedup / static_cast<double>(thread_counts[ti]);
        const double spread_pct = 100.0 * (st.max_ns - st.min_ns) / st.p50_ns;
        const bool eq = (std::memcmp(&results[ti].price, &results[0].price, sizeof(double)) == 0)
                     && (std::memcmp(&results[ti].std_error, &results[0].std_error, sizeof(double)) == 0);
        std::printf("%7zu %10.3f %8.2fx %10.3f %9.2f%% %16.12f %10s\n",
                    thread_counts[ti], med_ms, speedup, eff, spread_pct,
                    results[ti].price, eq ? "YES" : "NO");
    }
    std::printf("\n");
}

void bench_antithetic_sweep(ThreadPool& pool, MCWorkspace& ws, std::size_t phys_cores) {
    std::printf("=== [3] Equal-Work Antithetic Strike Sweep (250,000 pairs = 500,000 paths, %zuT) ===\n",
                phys_cores);

    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    constexpr std::size_t kPairs = 250'000;
    constexpr std::size_t kPaths = 2 * kPairs;
    constexpr int kWarmup = 2;
    constexpr int kRounds = 7;

    auto run_table = [&](const char* title, bool force_ms) {
        std::printf("\n-- %s --\n", title);
        std::printf("%6s %10s %10s %10s %10s %10s %10s\n",
                    "Strike", "SE plain", "SE anti", "var_ratio", "imp. rho", "time_ratio", "Efficiency");

        for (double K : {60.0, 80.0, 100.0, 120.0, 140.0}) {
            const auto pay = *EuropeanSpec::create(OptionType::Call, K);

            SimConfig cfg_p{
                .paths = kPaths,
                .steps = force_ms ? std::size_t{252} : std::size_t{1},
                .seed = 42,
                .threads = phys_cores,
                .sampling = SamplingMode::Standard,
                .force_multi_step = force_ms,
            };
            SimConfig cfg_a = cfg_p;
            cfg_a.sampling = SamplingMode::Antithetic;

            std::vector<double> tp, ta;
            PricingResult rp{}, ra{};
            for (int r = 0; r < kWarmup + kRounds; ++r) {
                const double ns_p = measure_once_ns([&]() {
                    rp = *price_gbm(mp, pay, cfg_p, &pool, &ws);
                    do_not_optimize(rp.price);
                });
                const double ns_a = measure_once_ns([&]() {
                    ra = *price_gbm(mp, pay, cfg_a, &pool, &ws);
                    do_not_optimize(ra.price);
                });
                if (r >= kWarmup) {
                    tp.push_back(ns_p);
                    ta.push_back(ns_a);
                }
            }

            const double med_p = summarize_ns(std::move(tp), kPaths).p50_ns;
            const double med_a = summarize_ns(std::move(ta), kPaths).p50_ns;
            const double var_ratio = (rp.std_error / ra.std_error) * (rp.std_error / ra.std_error);
            const double implied_rho = (1.0 / var_ratio) - 1.0;
            const double time_ratio = med_a / med_p;
            const double eff = var_ratio * (med_p / med_a);
            std::printf("%6.0f %10.6f %10.6f %10.2f %10.3f %10.2f %9.2fx\n",
                        K, rp.std_error, ra.std_error, var_ratio, implied_rho, time_ratio, eff);
        }
    };

    run_table("Exact 1-step European GBM", false);
    run_table("252-step European GBM", true);
    std::printf("\n");
}

void bench_convergence(ThreadPool& pool, MCWorkspace& ws, std::size_t phys_cores) {
    constexpr int kReps = 64;
    std::printf("=== [4] Convergence & Empirical N^-0.5 SE Scaling (%d independent replications) ===\n", kReps);
    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    const auto pay = *EuropeanSpec::create(OptionType::Call, 100.0);
    const double bs_ref = black_scholes_price(OptionType::Call, 100.0, 100.0, 0.05, 0.0, 0.20, 1.0);
    std::printf("Black-Scholes closed form: %.10f\n", bs_ref);
    std::printf("%10s %14s %14s %14s %14s\n",
                "N", "Mean MC price", "Bias vs BS", "Observed SE", "Engine SE");

    const std::size_t ns[] = {1'000, 10'000, 100'000, 1'000'000};
    std::vector<double> log_n, log_se;

    for (std::size_t N : ns) {
        std::vector<double> prices;
        prices.reserve(kReps);
        double single_se = 0.0;
        for (int rep = 0; rep < kReps; ++rep) {
            SimConfig cfg{
                .paths = N,
                .steps = 1,
                .seed = 1000ULL + static_cast<std::uint64_t>(rep) * 7919ULL + static_cast<std::uint64_t>(N),
                .threads = phys_cores,
                .sampling = SamplingMode::Standard,
            };
            const auto res = *price_gbm(mp, pay, cfg, &pool, &ws);
            prices.push_back(res.price);
            if (rep == 0) single_se = res.std_error;
        }
        double mean = 0.0;
        for (double p : prices) mean += p;
        mean /= static_cast<double>(kReps);
        double m2 = 0.0;
        for (double p : prices) m2 += (p - mean) * (p - mean);
        const double obs_se = std::sqrt(m2 / static_cast<double>(kReps - 1));

        log_n.push_back(std::log(static_cast<double>(N)));
        log_se.push_back(std::log(obs_se));

        std::printf("%10zu %14.7f %+14.7f %14.7f %14.7f\n",
                    N, mean, mean - bs_ref, obs_se, single_se);
    }

    const double k = static_cast<double>(log_n.size());
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < log_n.size(); ++i) {
        mx += log_n[i];
        my += log_se[i];
    }
    mx /= k;
    my /= k;
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (std::size_t i = 0; i < log_n.size(); ++i) {
        const double dx = log_n[i] - mx;
        const double dy = log_se[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    const double slope = sxy / sxx;
    const double r2 = (sxy * sxy) / (sxx * syy);
    std::printf("OLS log(SE) vs log(N): slope = %.4f (theory -0.5000), R^2 = %.6f\n\n", slope, r2);
}

} // namespace

#if defined(PRICER_USE_GOOGLE_BENCHMARK)

static void BM_MC_GBM_Euro1Step(benchmark::State& state) {
    const auto N = static_cast<std::size_t>(state.range(0));
    const auto thr = static_cast<std::size_t>(state.range(1));
    ThreadPool pool(thr, true);
    MCWorkspace ws;
    ws.reserve_for_paths(N);
    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
    SimConfig cfg{.paths = N, .steps = 1, .seed = 42, .threads = thr};
    for (auto _ : state) {
        auto r = price_gbm(mp, euro, cfg, &pool, &ws);
        benchmark::DoNotOptimize(r->price);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(N));
}
BENCHMARK(BM_MC_GBM_Euro1Step)->Args({100000, 1})->Args({1000000, 6});

static void BM_MC_GBM_Euro252(benchmark::State& state) {
    const auto N = static_cast<std::size_t>(state.range(0));
    const auto thr = static_cast<std::size_t>(state.range(1));
    ThreadPool pool(thr, true);
    MCWorkspace ws;
    ws.reserve_for_paths(N);
    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
    SimConfig cfg{.paths = N, .steps = 252, .seed = 42, .threads = thr, .force_multi_step = true};
    for (auto _ : state) {
        auto r = price_gbm(mp, euro, cfg, &pool, &ws);
        benchmark::DoNotOptimize(r->price);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(N));
}
BENCHMARK(BM_MC_GBM_Euro252)->Args({100000, 1})->Args({100000, 6});

static void BM_MC_GBM_EuroGreeks(benchmark::State& state) {
    const auto N = static_cast<std::size_t>(state.range(0));
    const auto thr = static_cast<std::size_t>(state.range(1));
    ThreadPool pool(thr, true);
    MCWorkspace ws;
    ws.reserve_for_paths(N);
    const auto mp = *MarketParams::create(100.0, 0.05, 0.20, 1.0, 0.0);
    const auto euro = *EuropeanSpec::create(OptionType::Call, 100.0);
    SimConfig cfg{.paths = N, .steps = 1, .seed = 42, .threads = thr};
    for (auto _ : state) {
        auto g = price_gbm_greeks(mp, euro, cfg, {}, &pool, &ws);
        benchmark::DoNotOptimize(g->gamma.value);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(N));
}
BENCHMARK(BM_MC_GBM_EuroGreeks)->Args({100000, 1})->Args({1000000, 6});

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}

#else

int main(int argc, char** argv) {
    std::string_view section = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--section" && i + 1 < argc) {
            section = argv[++i];
        } else if (a == "-h" || a == "--help") {
            std::printf("usage: bench_pricer [--section all|euro|scaling|anti|converge]\n");
            return 0;
        }
    }

    const double ns_per_cycle = calibrate_ns_per_cycle();
    const std::size_t phys_cores = physical_core_count();
    const unsigned logical = std::thread::hardware_concurrency();

    std::printf("=== C++23 Strip-Mined Auto-Vectorized `libpricer` Benchmark Harness (European GBM) ===\n");
    std::printf("CPU:            %s\n", cpu_brand().c_str());
    std::printf("Physical cores: %zu (logical: %u)\n", phys_cores, logical);
    std::printf("TSC calibrated: %.4f GHz (%.5f ns/cycle)\n\n",
                1.0 / ns_per_cycle, ns_per_cycle);

    ThreadPool pool(phys_cores, true);
    MCWorkspace ws;
    ws.reserve_for_paths(10'000'000, SamplingMode::Standard);

    if (section == "all" || section == "euro")     bench_european_gbm(pool, ws, phys_cores);
    if (section == "all" || section == "scaling")  bench_thread_scaling(pool, ws, phys_cores);
    if (section == "all" || section == "anti")     bench_antithetic_sweep(pool, ws, phys_cores);
    if (section == "all" || section == "converge") bench_convergence(pool, ws, phys_cores);

    return 0;
}

#endif

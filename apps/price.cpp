#include "pricer/pricer.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

using namespace pricer;

void usage() {
    std::printf(
        "usage: price [options]\n"
        "\n"
        "Market & contract options:\n"
        "  --s0 <f>              spot price                              (default 100)\n"
        "  --k <f>               strike price                            (default 100)\n"
        "  --r <f>               risk-free rate, annualised              (default 0.05)\n"
        "  --q <f>               continuous dividend yield               (default 0.0)\n"
        "  --sigma <f>           volatility, annualised                  (default 0.20)\n"
        "  --T <f>               time to expiry in years                 (default 1.0)\n"
        "  --type <s>            call | put                              (default call)\n"
        "\n"
        "Simulation & Greeks options:\n"
        "  --paths <n>           simulated paths                         (default 1000000)\n"
        "  --steps <n>           time steps per path (multi-step)        (default 252)\n"
        "  --force-multi-step    force multi-step GBM stepping\n"
        "  --threads <n>         worker threads (0 = physical cores)     (default 0)\n"
        "  --seed <n>            RNG seed                                (default 42)\n"
        "  --antithetic          use antithetic variates (paths/2 pairs)\n"
        "  --greeks              compute all 5 Greeks with standard errors\n"
        "  --theta-h <f>         bump for CRN central-difference theta   (default 0.005)\n"
        "  --no-reference        suppress closed-form Black-Scholes comparison\n"
        "  -h, --help            this message\n");
}

bool arg_double(int argc, char** argv, int& i, double& out) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", argv[i]);
        return false;
    }
    char* end = nullptr;
    const double v = std::strtod(argv[i + 1], &end);
    if (end == argv[i + 1] || *end != '\0') {
        std::fprintf(stderr, "error: %s: '%s' is not a number\n", argv[i], argv[i + 1]);
        return false;
    }
    out = v;
    ++i;
    return true;
}

bool arg_u64(int argc, char** argv, int& i, std::uint64_t& out) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", argv[i]);
        return false;
    }
    if (argv[i + 1][0] == '-') {
        std::fprintf(stderr, "error: %s: '%s' must be a non-negative integer\n", argv[i], argv[i + 1]);
        return false;
    }
    char* end = nullptr;
    const unsigned long long v = std::strtoull(argv[i + 1], &end, 10);
    if (end == argv[i + 1] || *end != '\0') {
        std::fprintf(stderr, "error: %s: '%s' is not an integer\n", argv[i], argv[i + 1]);
        return false;
    }
    out = static_cast<std::uint64_t>(v);
    ++i;
    return true;
}

int print_validation_error(ValidationError err) {
    const std::string_view msg = to_string(err);
    std::fprintf(stderr, "error: %.*s\n", static_cast<int>(msg.size()), msg.data());
    return 2;
}

void print_pricing_result(const PricingResult& res) {
    std::printf("\nprice      %.8f\n", res.price);
    std::printf("std_error  %.8f\n", res.std_error);
    std::printf("95%% CI     [%.8f, %.8f]\n", res.ci_low, res.ci_high);
}

void print_price_summary(double price, double std_error) {
    constexpr double kZ95 = 1.959963984540054;
    std::printf("\nprice      %.8f\n", price);
    std::printf("std_error  %.8f\n", std_error);
    std::printf("95%% CI     [%.8f, %.8f]\n", price - kZ95 * std_error, price + kZ95 * std_error);
}

void print_bs_reference(double mc_price, double mc_se, const GreeksResult& bs_ref) {
    std::printf("\nblack_scholes %.8f   diff %+.8f   (%+.2f se)\n",
                bs_ref.price, mc_price - bs_ref.price,
                mc_se > 0.0 ? (mc_price - bs_ref.price) / mc_se : 0.0);
}

void print_gbm_greeks(const MCGreeksResult& g, bool want_ref, const GreeksResult* ref) {
    std::printf("\n%-6s %14s %13s", "greek", "value", "std_error");
    if (want_ref && ref != nullptr) {
        std::printf(" %14s %9s", "black_scholes", "err_se");
    }
    std::printf("\n");

    struct Row { const char* name; GreekEstimate e; double r; };
    const Row rows[] = {
        {"delta", g.delta, ref != nullptr ? ref->delta : 0.0},
        {"gamma", g.gamma, ref != nullptr ? ref->gamma : 0.0},
        {"vega",  g.vega,  ref != nullptr ? ref->vega  : 0.0},
        {"theta", g.theta, ref != nullptr ? ref->theta : 0.0},
        {"rho",   g.rho,   ref != nullptr ? ref->rho   : 0.0},
    };
    for (const auto& row : rows) {
        std::printf("%-6s %14.8f %13.8f", row.name, row.e.value, row.e.std_error);
        if (want_ref && ref != nullptr) {
            std::printf(" %14.8f %9.2f", row.r,
                        row.e.std_error > 0.0 ? (row.e.value - row.r) / row.e.std_error : 0.0);
        }
        std::printf("\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    double s0 = 100.0;
    double K = 100.0;
    double r = 0.05;
    double q = 0.0;
    double sigma = 0.20;
    double T = 1.0;
    double theta_h = 0.005;

    std::uint64_t paths = 1'000'000;
    std::uint64_t steps = 252;
    std::uint64_t seed = 42;
    std::uint64_t threads = 0;

    OptionType type = OptionType::Call;
    bool want_greeks = false;
    bool want_anti = false;
    bool want_ref = true;
    bool force_multi_step = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "--s0")      { if (!arg_double(argc, argv, i, s0)) return 2; }
        else if (a == "--k")       { if (!arg_double(argc, argv, i, K)) return 2; }
        else if (a == "--r")       { if (!arg_double(argc, argv, i, r)) return 2; }
        else if (a == "--q")       { if (!arg_double(argc, argv, i, q)) return 2; }
        else if (a == "--sigma")   { if (!arg_double(argc, argv, i, sigma)) return 2; }
        else if (a == "--T")       { if (!arg_double(argc, argv, i, T)) return 2; }
        else if (a == "--theta-h") { if (!arg_double(argc, argv, i, theta_h)) return 2; }
        else if (a == "--paths")   { if (!arg_u64(argc, argv, i, paths)) return 2; }
        else if (a == "--steps")   { if (!arg_u64(argc, argv, i, steps)) return 2; }
        else if (a == "--seed")    { if (!arg_u64(argc, argv, i, seed)) return 2; }
        else if (a == "--threads") { if (!arg_u64(argc, argv, i, threads)) return 2; }
        else if (a == "--greeks")           want_greeks = true;
        else if (a == "--antithetic")       want_anti = true;
        else if (a == "--no-reference")     want_ref = false;
        else if (a == "--force-multi-step") force_multi_step = true;
        else if (a == "--type") {
            if (i + 1 >= argc) { std::fprintf(stderr, "error: --type needs a value\n"); return 2; }
            const std::string_view v(argv[++i]);
            if (v == "call") type = OptionType::Call;
            else if (v == "put") type = OptionType::Put;
            else { std::fprintf(stderr, "error: --type must be 'call' or 'put'\n"); return 2; }
        }
        else {
            std::fprintf(stderr, "error: unknown option %s\n", argv[i]);
            usage();
            return 2;
        }
    }

    const std::size_t active_threads = (threads == 0)
        ? physical_core_count()
        : static_cast<std::size_t>(threads);

    SimConfig cfg{};
    cfg.paths = static_cast<std::size_t>(paths);
    cfg.steps = static_cast<std::size_t>(steps);
    cfg.seed = seed;
    cfg.threads = active_threads;
    cfg.sampling = want_anti ? SamplingMode::Antithetic : SamplingMode::Standard;
    cfg.force_multi_step = force_multi_step;

    GreeksConfig gcfg{};
    gcfg.theta_h = theta_h;

    const bool exact_1step = !force_multi_step;
    const std::size_t min_paths = want_anti ? 4 : 2;
    if (cfg.paths < min_paths) {
        std::fprintf(stderr, "error: path count must be >= %zu%s\n",
                     min_paths, want_anti ? " for antithetic variates" : "");
        return 2;
    }
    if (!exact_1step && cfg.steps < 1) {
        return print_validation_error(ValidationError::InvalidSteps);
    }
    if (want_greeks && (!std::isfinite(theta_h) || theta_h <= 0.0)) {
        return print_validation_error(ValidationError::InvalidBump);
    }

    const auto mp = MarketParams::create(s0, r, sigma, T, q);
    if (!mp.has_value()) {
        return print_validation_error(mp.error());
    }
    const auto spec = EuropeanSpec::create(type, K);
    if (!spec.has_value()) {
        return print_validation_error(spec.error());
    }

    const std::size_t effective_paths = want_anti ? (cfg.paths / 2) * 2 : cfg.paths;
    const std::size_t reported_steps = exact_1step ? 1 : cfg.steps;

    ThreadPool pool(active_threads, true);

    std::printf("%s  gbm  european  S0 %.6g  K %.6g  r %.6g  q %.6g  sigma %.6g  T %.6g\n",
                type == OptionType::Call ? "call" : "put",
                s0, K, r, q, sigma, T);
    std::printf("paths %zu  steps/path %zu%s  threads %zu  seed %llu%s\n",
                effective_paths, reported_steps,
                exact_1step ? " (exact)" : "",
                active_threads, static_cast<unsigned long long>(seed),
                want_anti ? "  [antithetic]" : "");

    GreeksResult bs_ref{};
    if (want_ref) {
        bs_ref = black_scholes_greeks(type, mp->s0, K, mp->r, mp->q, mp->sigma, mp->T);
    }

    if (!want_greeks) {
        const auto res = price_gbm(*mp, *spec, cfg, &pool);
        if (!res.has_value()) return print_validation_error(res.error());
        print_pricing_result(*res);
        if (want_ref) {
            print_bs_reference(res->price, res->std_error, bs_ref);
        }
        return 0;
    }

    const auto g = price_gbm_greeks(*mp, *spec, cfg, gcfg, &pool);
    if (!g.has_value()) return print_validation_error(g.error());
    print_price_summary(g->price.value, g->price.std_error);
    if (want_ref) {
        print_bs_reference(g->price.value, g->price.std_error, bs_ref);
    }
    print_gbm_greeks(*g, want_ref, want_ref ? &bs_ref : nullptr);
    return 0;
}

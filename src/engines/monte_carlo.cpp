#include "pricer/engines/monte_carlo.hpp"
#include "engines/mc_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <vector>

namespace pricer {

namespace {

[[nodiscard]] std::expected<void, ValidationError>
validate_market_params(const MarketParams& p) noexcept {
    auto ok = MarketParams::create(p.s0, p.r, p.sigma, p.T, p.q);
    if (!ok.has_value()) {
        return std::unexpected(ok.error());
    }
    return {};
}

[[nodiscard]] std::expected<void, ValidationError>
validate_european_spec(const EuropeanSpec& spec) noexcept {
    if (!std::isfinite(spec.strike) || spec.strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    return {};
}

[[nodiscard]] std::expected<void, ValidationError>
validate_sim_config(const SimConfig& cfg, bool needs_steps) noexcept {
    const std::size_t min_paths = (cfg.sampling == SamplingMode::Antithetic) ? 4 : 2;
    if (cfg.paths < min_paths) {
        return std::unexpected(ValidationError::InvalidPaths);
    }
    if (needs_steps && cfg.steps < 1) {
        return std::unexpected(ValidationError::InvalidSteps);
    }
    return {};
}

[[nodiscard]] std::expected<void, ValidationError>
validate_greeks_config(const GreeksConfig& gcfg) noexcept {
    if (!std::isfinite(gcfg.theta_h) || gcfg.theta_h <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    return {};
}

[[nodiscard]] PricingResult reduce_price_slots(const MCWorkspace::PaddedAccum* slots,
                                               std::size_t num_chunks,
                                               std::size_t reported_paths) noexcept {
    WorkerAccum total{};
    for (std::size_t c = 0; c < num_chunks; ++c) {
        total = merge_chan(total, slots[c].value);
    }
    return to_pricing_result(total, reported_paths);
}

[[nodiscard]] std::array<WorkerAccum, 6>
reduce_greeks_slots(const MCWorkspace::PaddedGreeksAccum* slots,
                    std::size_t num_chunks) noexcept {
    std::array<WorkerAccum, 6> totals{};
    for (std::size_t c = 0; c < num_chunks; ++c) {
        for (std::size_t k = 0; k < 6; ++k) {
            totals[k] = merge_chan(totals[k], slots[c].slots[k]);
        }
    }
    return totals;
}

template <typename Fn>
PricingResult run_price_dispatched(std::size_t num_chunks,
                                   std::size_t reported_paths,
                                   std::size_t threads,
                                   ThreadPool* pool,
                                   MCWorkspace* workspace,
                                   Fn&& chunk_fn) {
    if (workspace != nullptr) {
        MCWorkspace::PaddedAccum* slots = workspace->ensure_price_slots(num_chunks);
        mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
            slots[c].value = chunk_fn(c);
        });
        return reduce_price_slots(slots, num_chunks, reported_paths);
    }
    if (num_chunks <= mc::kStackChunkLimit) {
        alignas(64) MCWorkspace::PaddedAccum stack_slots[mc::kStackChunkLimit];
        mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
            stack_slots[c].value = chunk_fn(c);
        });
        return reduce_price_slots(stack_slots, num_chunks, reported_paths);
    }
    std::vector<MCWorkspace::PaddedAccum> heap_slots(num_chunks);
    mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
        heap_slots[c].value = chunk_fn(c);
    });
    return reduce_price_slots(heap_slots.data(), num_chunks, reported_paths);
}

template <typename Fn>
std::array<WorkerAccum, 6> run_greeks_dispatched(std::size_t num_chunks,
                                                 std::size_t threads,
                                                 ThreadPool* pool,
                                                 MCWorkspace* workspace,
                                                 Fn&& chunk_fn) {
    if (workspace != nullptr) {
        MCWorkspace::PaddedGreeksAccum* slots = workspace->ensure_greeks_slots(num_chunks);
        mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
            slots[c].slots = chunk_fn(c);
        });
        return reduce_greeks_slots(slots, num_chunks);
    }
    if (num_chunks <= mc::kStackChunkLimit) {
        alignas(64) MCWorkspace::PaddedGreeksAccum stack_slots[mc::kStackChunkLimit];
        mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
            stack_slots[c].slots = chunk_fn(c);
        });
        return reduce_greeks_slots(stack_slots, num_chunks);
    }
    std::vector<MCWorkspace::PaddedGreeksAccum> heap_slots(num_chunks);
    mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
        heap_slots[c].slots = chunk_fn(c);
    });
    return reduce_greeks_slots(heap_slots.data(), num_chunks);
}

} // namespace

void MCWorkspace::reserve_chunks(std::size_t num_chunks) {
    if (price_slots_.size() < num_chunks) {
        price_slots_.resize(num_chunks);
    }
    if (greeks_slots_.size() < num_chunks) {
        greeks_slots_.resize(num_chunks);
    }
}

void MCWorkspace::reserve_for_paths(std::size_t max_paths, SamplingMode mode) {
    const std::size_t total_obs = mc::total_observations(max_paths, mode);
    const std::size_t obs_per_chunk = mc::chunk_observations(mode);
    const std::size_t num_chunks = (total_obs + obs_per_chunk - 1) / obs_per_chunk;
    reserve_chunks(num_chunks);
}

MCWorkspace::PaddedAccum* MCWorkspace::ensure_price_slots(std::size_t num_chunks) {
    if (price_slots_.size() < num_chunks) {
        price_slots_.resize(num_chunks);
    }
    return price_slots_.data();
}

MCWorkspace::PaddedGreeksAccum* MCWorkspace::ensure_greeks_slots(std::size_t num_chunks) {
    if (greeks_slots_.size() < num_chunks) {
        greeks_slots_.resize(num_chunks);
    }
    return greeks_slots_.data();
}

std::expected<PricingResult, ValidationError>
price_gbm(const MarketParams& params,
          const EuropeanSpec& payoff,
          const SimConfig& cfg,
          ThreadPool* pool,
          MCWorkspace* workspace) {
    if (auto err = validate_market_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_european_spec(payoff); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const bool use_exact_1step = !cfg.force_multi_step;
    if (auto err = validate_sim_config(cfg, !use_exact_1step); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const std::size_t total_obs = mc::total_observations(cfg.paths, cfg.sampling);
    const std::size_t obs_per_chunk = mc::chunk_observations(cfg.sampling);
    const std::size_t num_chunks = (total_obs + obs_per_chunk - 1) / obs_per_chunk;
    const std::size_t reported_paths = (cfg.sampling == SamplingMode::Antithetic)
        ? (2 * total_obs)
        : total_obs;

    if (use_exact_1step) {
        const mc::GbmCoeffs coeffs = mc::GbmCoeffs::make(params, 1);
        return run_price_dispatched(
            num_chunks, reported_paths, cfg.threads, pool, workspace,
            [&](std::size_t c) noexcept {
                const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
                return mc::run_gbm_euro_1step_chunk(
                    coeffs, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
            });
    }

    const mc::GbmCoeffs coeffs = mc::GbmCoeffs::make(params, cfg.steps);
    return run_price_dispatched(
        num_chunks, reported_paths, cfg.threads, pool, workspace,
        [&](std::size_t c) noexcept {
            const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
            return mc::run_gbm_euro_multistep_chunk(
                coeffs, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
        });
}

std::expected<MCGreeksResult, ValidationError>
price_gbm_greeks(const MarketParams& params,
                 const EuropeanSpec& payoff,
                 const SimConfig& cfg,
                 const GreeksConfig& gcfg,
                 ThreadPool* pool,
                 MCWorkspace* workspace) {
    if (auto err = validate_market_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_european_spec(payoff); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const bool use_exact_1step = !cfg.force_multi_step;
    if (auto err = validate_sim_config(cfg, !use_exact_1step); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_greeks_config(gcfg); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const std::size_t total_obs = mc::total_observations(cfg.paths, cfg.sampling);
    const std::size_t obs_per_chunk = mc::chunk_observations(cfg.sampling);
    const std::size_t num_chunks = (total_obs + obs_per_chunk - 1) / obs_per_chunk;
    const std::size_t reported_paths = (cfg.sampling == SamplingMode::Antithetic)
        ? (2 * total_obs)
        : total_obs;

    const double h_theta = (std::min)(gcfg.theta_h, 0.49 * params.T);
    MarketParams p_tm = params;
    MarketParams p_tp = params;
    p_tm.T = params.T - h_theta;
    p_tp.T = params.T + h_theta;

    const std::size_t steps = use_exact_1step ? 1 : cfg.steps;
    const mc::GbmCoeffs c_base = mc::GbmCoeffs::make(params, steps);
    const mc::GbmCoeffs c_tm = mc::GbmCoeffs::make(p_tm, steps);
    const mc::GbmCoeffs c_tp = mc::GbmCoeffs::make(p_tp, steps);

    std::array<WorkerAccum, 6> totals{};
    if (use_exact_1step) {
        totals = run_greeks_dispatched(
            num_chunks, cfg.threads, pool, workspace,
            [&](std::size_t c) noexcept {
                const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
                return mc::run_gbm_euro_1step_greeks_chunk(
                    c_base, c_tm, c_tp, h_theta, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
            });
    } else {
        totals = run_greeks_dispatched(
            num_chunks, cfg.threads, pool, workspace,
            [&](std::size_t c) noexcept {
                const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
                return mc::run_gbm_euro_multistep_greeks_chunk(
                    c_base, c_tm, c_tp, h_theta, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
            });
    }

    MCGreeksResult out{};
    out.price = to_greek_estimate(totals[0]);
    out.delta = to_greek_estimate(totals[1]);
    out.gamma = to_greek_estimate(totals[2]);
    out.vega = to_greek_estimate(totals[3]);
    out.theta = to_greek_estimate(totals[4]);
    out.rho = to_greek_estimate(totals[5]);
    out.paths = reported_paths;
    return out;
}

} // namespace pricer

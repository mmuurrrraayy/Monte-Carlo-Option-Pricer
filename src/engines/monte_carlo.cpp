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
validate_heston_params(const HestonParams& p) noexcept {
    auto ok = HestonParams::create(p.s0, p.r, p.v0, p.kappa, p.theta, p.xi, p.rho, p.T, p.q);
    if (!ok.has_value()) {
        return std::unexpected(ok.error());
    }
    return {};
}

[[nodiscard]] std::expected<void, ValidationError>
validate_payoff_spec(const PayoffSpec& spec, double s0) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    if (const auto* p = std::get_if<BarrierSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        if (!p->is_valid_for_spot(s0)) {
            return std::unexpected(ValidationError::InvalidBarrier);
        }
        return {};
    }
    if (const auto* p = std::get_if<LookbackSpec>(&spec)) {
        if (p->style == LookbackStyle::FixedStrike &&
            (!std::isfinite(p->strike) || p->strike <= 0.0)) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    return std::unexpected(ValidationError::NonPositiveStrike);
}

[[nodiscard]] std::expected<void, ValidationError>
validate_smooth_payoff_spec(const SmoothPayoffSpec& spec) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        if (!std::isfinite(p->strike) || p->strike <= 0.0) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    if (const auto* p = std::get_if<LookbackSpec>(&spec)) {
        if (p->style == LookbackStyle::FixedStrike &&
            (!std::isfinite(p->strike) || p->strike <= 0.0)) {
            return std::unexpected(ValidationError::NonPositiveStrike);
        }
        return {};
    }
    return std::unexpected(ValidationError::NonPositiveStrike);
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
    if (!std::isfinite(gcfg.eps_s0_rel) || gcfg.eps_s0_rel <= 0.0 || gcfg.eps_s0_rel >= 1.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    if (!std::isfinite(gcfg.eps_sigma) || gcfg.eps_sigma <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    if (!std::isfinite(gcfg.eps_r) || gcfg.eps_r <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    if (!std::isfinite(gcfg.theta_h) || gcfg.theta_h <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    return {};
}

[[nodiscard]] std::expected<void, ValidationError>
validate_heston_greeks_config(const HestonGreeksConfig& hcfg) noexcept {
    if (!std::isfinite(hcfg.eps_v0) || hcfg.eps_v0 <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    if (!std::isfinite(hcfg.eps_long_run_var) || hcfg.eps_long_run_var <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    if (!std::isfinite(hcfg.eps_r) || hcfg.eps_r <= 0.0) {
        return std::unexpected(ValidationError::InvalidBump);
    }
    if (!std::isfinite(hcfg.theta_h) || hcfg.theta_h <= 0.0) {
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

template <std::size_t K>
[[nodiscard]] std::array<WorkerAccum, K>
reduce_greeks_slots(const MCWorkspace::PaddedGreeksAccum* slots,
                    std::size_t num_chunks) noexcept {
    std::array<WorkerAccum, K> totals{};
    for (std::size_t c = 0; c < num_chunks; ++c) {
        for (std::size_t k = 0; k < K; ++k) {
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

template <std::size_t K, typename Fn>
std::array<WorkerAccum, K> run_greeks_dispatched(std::size_t num_chunks,
                                                 std::size_t threads,
                                                 ThreadPool* pool,
                                                 MCWorkspace* workspace,
                                                 Fn&& chunk_fn) {
    if (workspace != nullptr) {
        MCWorkspace::PaddedGreeksAccum* slots = workspace->ensure_greeks_slots(num_chunks);
        mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
            const auto res = chunk_fn(c);
            for (std::size_t k = 0; k < K; ++k) {
                slots[c].slots[k] = res[k];
            }
        });
        return reduce_greeks_slots<K>(slots, num_chunks);
    }
    if (num_chunks <= mc::kStackChunkLimit) {
        alignas(64) MCWorkspace::PaddedGreeksAccum stack_slots[mc::kStackChunkLimit];
        mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
            const auto res = chunk_fn(c);
            for (std::size_t k = 0; k < K; ++k) {
                stack_slots[c].slots[k] = res[k];
            }
        });
        return reduce_greeks_slots<K>(stack_slots, num_chunks);
    }
    std::vector<MCWorkspace::PaddedGreeksAccum> heap_slots(num_chunks);
    mc::dispatch_chunks(pool, num_chunks, threads, [&](std::size_t c) noexcept {
        const auto res = chunk_fn(c);
        for (std::size_t k = 0; k < K; ++k) {
            heap_slots[c].slots[k] = res[k];
        }
    });
    return reduce_greeks_slots<K>(heap_slots.data(), num_chunks);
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
          const PayoffSpec& payoff,
          const SimConfig& cfg,
          ThreadPool* pool,
          MCWorkspace* workspace) {
    if (auto err = validate_market_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_payoff_spec(payoff, params.s0); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const auto* euro = std::get_if<EuropeanSpec>(&payoff);
    const bool use_exact_1step = (euro != nullptr) && !cfg.force_multi_step;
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
        const EuropeanSpec spec = *euro;
        return run_price_dispatched(
            num_chunks, reported_paths, cfg.threads, pool, workspace,
            [&](std::size_t c) noexcept {
                const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
                return mc::run_gbm_euro_1step_chunk(
                    coeffs, spec, cfg.sampling, cfg.seed, c, chunk_obs);
            });
    }

    const mc::GbmCoeffs coeffs = mc::GbmCoeffs::make(params, cfg.steps);
    return run_price_dispatched(
        num_chunks, reported_paths, cfg.threads, pool, workspace,
        [&](std::size_t c) noexcept {
            const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
            return mc::run_gbm_multistep_chunk(
                coeffs, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
        });
}

std::expected<PricingResult, ValidationError>
price_heston(const HestonParams& params,
             const PayoffSpec& payoff,
             const SimConfig& cfg,
             ThreadPool* pool,
             MCWorkspace* workspace) {
    if (auto err = validate_heston_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_payoff_spec(payoff, params.s0); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_sim_config(cfg, true); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const std::size_t total_obs = mc::total_observations(cfg.paths, cfg.sampling);
    const std::size_t obs_per_chunk = mc::chunk_observations(cfg.sampling);
    const std::size_t num_chunks = (total_obs + obs_per_chunk - 1) / obs_per_chunk;
    const std::size_t reported_paths = (cfg.sampling == SamplingMode::Antithetic)
        ? (2 * total_obs)
        : total_obs;

    const mc::HestonCoeffs coeffs = mc::HestonCoeffs::make(params, cfg.steps);
    return run_price_dispatched(
        num_chunks, reported_paths, cfg.threads, pool, workspace,
        [&](std::size_t c) noexcept {
            const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
            return mc::run_heston_multistep_chunk(
                coeffs, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
        });
}

std::expected<MCGreeksResult, ValidationError>
price_gbm_greeks(const MarketParams& params,
                 const SmoothPayoffSpec& payoff,
                 const SimConfig& cfg,
                 const GreeksConfig& gcfg,
                 ThreadPool* pool,
                 MCWorkspace* workspace) {
    if (auto err = validate_market_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_smooth_payoff_spec(payoff); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const auto* euro = std::get_if<EuropeanSpec>(&payoff);
    const bool use_exact_1step = (euro != nullptr) && !cfg.force_multi_step;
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
        const EuropeanSpec spec = *euro;
        totals = run_greeks_dispatched<6>(
            num_chunks, cfg.threads, pool, workspace,
            [&](std::size_t c) noexcept {
                const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
                return mc::run_gbm_euro_1step_greeks_chunk(
                    c_base, c_tm, c_tp, h_theta, spec, cfg.sampling, cfg.seed, c, chunk_obs);
            });
    } else {
        totals = run_greeks_dispatched<6>(
            num_chunks, cfg.threads, pool, workspace,
            [&](std::size_t c) noexcept {
                const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
                return mc::run_gbm_multistep_greeks_chunk(
                    c_base, c_tm, c_tp, h_theta, gcfg.eps_s0_rel,
                    payoff, cfg.sampling, cfg.seed, c, chunk_obs);
            });
    }

    const auto* lb = std::get_if<LookbackSpec>(&payoff);
    const bool is_floating_lb = (lb != nullptr && lb->style == LookbackStyle::FloatingStrike);

    MCGreeksResult out{};
    out.price = to_greek_estimate(totals[0]);
    out.delta = to_greek_estimate(totals[1]);
    out.gamma = is_floating_lb ? GreekEstimate{0.0, 0.0} : to_greek_estimate(totals[2]);
    out.vega = to_greek_estimate(totals[3]);
    out.theta = to_greek_estimate(totals[4]);
    out.rho = to_greek_estimate(totals[5]);
    out.paths = reported_paths;
    return out;
}

std::expected<BarrierGreeksResult, ValidationError>
price_barrier_greeks(const MarketParams& params,
                     const BarrierSpec& payoff,
                     const SimConfig& cfg,
                     const GreeksConfig& gcfg,
                     ThreadPool* pool,
                     MCWorkspace* workspace) {
    if (auto err = validate_market_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (!std::isfinite(payoff.strike) || payoff.strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    if (!payoff.is_valid_for_spot(params.s0)) {
        return std::unexpected(ValidationError::InvalidBarrier);
    }
    if (auto err = validate_sim_config(cfg, true); !err.has_value()) {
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

    const mc::GbmCoeffs c_base = mc::GbmCoeffs::make(params, cfg.steps);

    const bool vega_forward = (params.sigma == 0.0);
    const double eps_sig = vega_forward
        ? gcfg.eps_sigma
        : (std::min)(gcfg.eps_sigma, 0.5 * params.sigma);
    MarketParams p_vp = params;
    MarketParams p_vm = params;
    p_vp.sigma = params.sigma + eps_sig;
    p_vm.sigma = vega_forward ? 0.0 : (params.sigma - eps_sig);
    const mc::GbmCoeffs c_vp = mc::GbmCoeffs::make(p_vp, cfg.steps);
    const mc::GbmCoeffs c_vm = mc::GbmCoeffs::make(p_vm, cfg.steps);

    const double eps_r = gcfg.eps_r;
    MarketParams p_rp = params;
    MarketParams p_rm = params;
    p_rp.r = params.r + eps_r;
    p_rm.r = params.r - eps_r;
    const mc::GbmCoeffs c_rp = mc::GbmCoeffs::make(p_rp, cfg.steps);
    const mc::GbmCoeffs c_rm = mc::GbmCoeffs::make(p_rm, cfg.steps);

    const double h_theta = (std::min)(gcfg.theta_h, 0.49 * params.T);
    MarketParams p_tm = params;
    MarketParams p_tp = params;
    p_tm.T = params.T - h_theta;
    p_tp.T = params.T + h_theta;
    const mc::GbmCoeffs c_tm = mc::GbmCoeffs::make(p_tm, cfg.steps);
    const mc::GbmCoeffs c_tp = mc::GbmCoeffs::make(p_tp, cfg.steps);

    const auto totals = run_greeks_dispatched<5>(
        num_chunks, cfg.threads, pool, workspace,
        [&](std::size_t c) noexcept {
            const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
            return mc::run_barrier_greeks_chunk(
                c_base, c_vp, c_vm, vega_forward, eps_sig,
                c_rp, c_rm, eps_r, c_tm, c_tp, h_theta,
                gcfg.eps_s0_rel, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
        });

    BarrierGreeksResult out{};
    out.price = to_greek_estimate(totals[0]);
    out.delta = to_greek_estimate(totals[1]);
    out.vega = to_greek_estimate(totals[2]);
    out.theta = to_greek_estimate(totals[3]);
    out.rho = to_greek_estimate(totals[4]);
    out.paths = reported_paths;
    return out;
}

std::expected<HestonGreeksResult, ValidationError>
price_heston_greeks(const HestonParams& params,
                    const SmoothPayoffSpec& payoff,
                    const SimConfig& cfg,
                    const HestonGreeksConfig& hcfg,
                    ThreadPool* pool,
                    MCWorkspace* workspace) {
    if (auto err = validate_heston_params(params); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_smooth_payoff_spec(payoff); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_sim_config(cfg, true); !err.has_value()) {
        return std::unexpected(err.error());
    }
    if (auto err = validate_heston_greeks_config(hcfg); !err.has_value()) {
        return std::unexpected(err.error());
    }

    const std::size_t total_obs = mc::total_observations(cfg.paths, cfg.sampling);
    const std::size_t obs_per_chunk = mc::chunk_observations(cfg.sampling);
    const std::size_t num_chunks = (total_obs + obs_per_chunk - 1) / obs_per_chunk;
    const std::size_t reported_paths = (cfg.sampling == SamplingMode::Antithetic)
        ? (2 * total_obs)
        : total_obs;

    const mc::HestonCoeffs c_base = mc::HestonCoeffs::make(params, cfg.steps);

    const bool v0_forward = (params.v0 == 0.0);
    const double eps_v0 = v0_forward
        ? hcfg.eps_v0
        : (std::min)(hcfg.eps_v0, 0.25 * params.v0);
    HestonParams p_v0p = params;
    HestonParams p_v0m = params;
    p_v0p.v0 = params.v0 + eps_v0;
    p_v0m.v0 = v0_forward ? 0.0 : (params.v0 - eps_v0);
    const mc::HestonCoeffs c_v0p = mc::HestonCoeffs::make(p_v0p, cfg.steps);
    const mc::HestonCoeffs c_v0m = mc::HestonCoeffs::make(p_v0m, cfg.steps);

    const double eps_lrv = (std::min)(hcfg.eps_long_run_var, 0.25 * params.theta);
    HestonParams p_lrvp = params;
    HestonParams p_lrvm = params;
    p_lrvp.theta = params.theta + eps_lrv;
    p_lrvm.theta = params.theta - eps_lrv;
    const mc::HestonCoeffs c_lrvp = mc::HestonCoeffs::make(p_lrvp, cfg.steps);
    const mc::HestonCoeffs c_lrvm = mc::HestonCoeffs::make(p_lrvm, cfg.steps);

    const double eps_r = hcfg.eps_r;
    HestonParams p_rp = params;
    HestonParams p_rm = params;
    p_rp.r = params.r + eps_r;
    p_rm.r = params.r - eps_r;
    const mc::HestonCoeffs c_rp = mc::HestonCoeffs::make(p_rp, cfg.steps);
    const mc::HestonCoeffs c_rm = mc::HestonCoeffs::make(p_rm, cfg.steps);

    const double h_theta = (std::min)(hcfg.theta_h, 0.49 * params.T);
    HestonParams p_tm = params;
    HestonParams p_tp = params;
    p_tm.T = params.T - h_theta;
    p_tp.T = params.T + h_theta;
    const mc::HestonCoeffs c_tm = mc::HestonCoeffs::make(p_tm, cfg.steps);
    const mc::HestonCoeffs c_tp = mc::HestonCoeffs::make(p_tp, cfg.steps);

    const auto totals = run_greeks_dispatched<6>(
        num_chunks, cfg.threads, pool, workspace,
        [&](std::size_t c) noexcept {
            const std::size_t chunk_obs = mc::chunk_obs_count(c, total_obs, obs_per_chunk);
            return mc::run_heston_greeks_chunk(
                c_base, c_v0p, c_v0m, v0_forward, eps_v0,
                c_lrvp, c_lrvm, eps_lrv, c_rp, c_rm, eps_r,
                c_tm, c_tp, h_theta, payoff, cfg.sampling, cfg.seed, c, chunk_obs);
        });

    HestonGreeksResult out{};
    out.price = to_greek_estimate(totals[0]);
    out.delta = to_greek_estimate(totals[1]);
    out.d_v0 = to_greek_estimate(totals[2]);
    out.d_long_run_var = to_greek_estimate(totals[3]);
    out.theta = to_greek_estimate(totals[4]);
    out.rho = to_greek_estimate(totals[5]);
    out.paths = reported_paths;
    return out;
}

} // namespace pricer

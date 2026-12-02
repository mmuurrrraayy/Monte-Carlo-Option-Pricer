#ifndef PRICER_ENGINES_MONTE_CARLO_HPP
#define PRICER_ENGINES_MONTE_CARLO_HPP

#include "pricer/core/stats.hpp"
#include "pricer/core/types.hpp"
#include "pricer/engines/thread_pool.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

namespace pricer {

struct SimConfig {
    std::size_t paths = 100'000;
    std::size_t steps = 252;          // ignored for 1-step exact European GBM unless force_multi_step
    std::uint64_t seed = 42;
    std::size_t threads = 1;          // 0 = pool default
    SamplingMode sampling = SamplingMode::Standard;
    bool force_multi_step = false;
};

struct GreeksConfig {
    double eps_s0_rel = 1e-2;
    double eps_sigma = 1e-3;
    double eps_r = 1e-4;
    double theta_h = 0.005;
};

struct HestonGreeksConfig {
    double eps_v0 = 1e-4;             // clamped to <= 0.25 * v0 when v0 > 0
    double eps_long_run_var = 1e-4;   // clamped to <= 0.25 * theta
    double eps_r = 1e-4;
    double theta_h = 0.005;
};

// Reusable 64-byte-aligned chunk accumulator scratch space for zero-allocation repeated calls.
// Not thread-safe: do not share a single MCWorkspace across concurrent pricing calls.
class MCWorkspace {
public:
    struct alignas(64) PaddedAccum {
        WorkerAccum value{};
    };

    struct alignas(64) PaddedGreeksAccum {
        std::array<WorkerAccum, 6> slots{};
    };

    MCWorkspace() noexcept = default;

    void reserve_chunks(std::size_t num_chunks);
    void reserve_for_paths(std::size_t max_paths, SamplingMode mode = SamplingMode::Standard);

    [[nodiscard]] PaddedAccum* ensure_price_slots(std::size_t num_chunks);
    [[nodiscard]] PaddedGreeksAccum* ensure_greeks_slots(std::size_t num_chunks);

private:
    std::vector<PaddedAccum> price_slots_;
    std::vector<PaddedGreeksAccum> greeks_slots_;
};

[[nodiscard]] std::expected<PricingResult, ValidationError>
price_gbm(const MarketParams& params,
          const PayoffSpec& payoff,
          const SimConfig& cfg = {},
          ThreadPool* pool = nullptr,
          MCWorkspace* workspace = nullptr);

[[nodiscard]] std::expected<PricingResult, ValidationError>
price_heston(const HestonParams& params,
             const PayoffSpec& payoff,
             const SimConfig& cfg = {},
             ThreadPool* pool = nullptr,
             MCWorkspace* workspace = nullptr);

// Rejects BarrierSpec at compile time via SmoothPayoffSpec.
[[nodiscard]] std::expected<MCGreeksResult, ValidationError>
price_gbm_greeks(const MarketParams& params,
                 const SmoothPayoffSpec& payoff,
                 const SimConfig& cfg = {},
                 const GreeksConfig& gcfg = {},
                 ThreadPool* pool = nullptr,
                 MCWorkspace* workspace = nullptr);

[[nodiscard]] std::expected<BarrierGreeksResult, ValidationError>
price_barrier_greeks(const MarketParams& params,
                     const BarrierSpec& payoff,
                     const SimConfig& cfg = {},
                     const GreeksConfig& gcfg = {},
                     ThreadPool* pool = nullptr,
                     MCWorkspace* workspace = nullptr);

// Rejects BarrierSpec at compile time via SmoothPayoffSpec.
[[nodiscard]] std::expected<HestonGreeksResult, ValidationError>
price_heston_greeks(const HestonParams& params,
                    const SmoothPayoffSpec& payoff,
                    const SimConfig& cfg = {},
                    const HestonGreeksConfig& hcfg = {},
                    ThreadPool* pool = nullptr,
                    MCWorkspace* workspace = nullptr);

} // namespace pricer

#endif // PRICER_ENGINES_MONTE_CARLO_HPP

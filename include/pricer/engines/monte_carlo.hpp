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
    double theta_h = 0.005;           // half-width for CRN central-difference Theta (-dV/dT)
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
          const EuropeanSpec& payoff,
          const SimConfig& cfg = {},
          ThreadPool* pool = nullptr,
          MCWorkspace* workspace = nullptr);

// Pathwise Delta/Vega/Rho, mixed pathwise-LR Gamma, and CRN central-difference Theta.
[[nodiscard]] std::expected<MCGreeksResult, ValidationError>
price_gbm_greeks(const MarketParams& params,
                 const EuropeanSpec& payoff,
                 const SimConfig& cfg = {},
                 const GreeksConfig& gcfg = {},
                 ThreadPool* pool = nullptr,
                 MCWorkspace* workspace = nullptr);

} // namespace pricer

#endif // PRICER_ENGINES_MONTE_CARLO_HPP

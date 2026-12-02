#ifndef PRICER_CORE_TYPES_HPP
#define PRICER_CORE_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>

#if defined(__clang__)
    #define PRICER_RESTRICT __restrict__
#else
    #define PRICER_RESTRICT
#endif

namespace pricer {

inline constexpr std::size_t kStrip = 64;

enum class OptionType : std::uint8_t {
    Call,
    Put,
};

enum class SamplingMode : std::uint8_t {
    Standard,
    Antithetic,
};

enum class ValidationError : std::uint8_t {
    NonPositiveSpot,
    NonPositiveStrike,
    InvalidRate,
    InvalidDividendYield,
    NegativeVolatility,
    NonPositiveMaturity,
    InvalidSteps,
    InvalidPaths,
    InvalidBump,
};

[[nodiscard]] std::string_view to_string(ValidationError err) noexcept;

struct MarketParams {
    double s0 = 0.0;
    double r = 0.0;
    double sigma = 0.0;
    double T = 0.0;
    double q = 0.0;

    [[nodiscard]] static std::expected<MarketParams, ValidationError>
    create(double s0, double r, double sigma, double T, double q = 0.0) noexcept;
};

struct EuropeanSpec {
    OptionType type = OptionType::Call;
    double strike = 0.0;

    [[nodiscard]] static std::expected<EuropeanSpec, ValidationError>
    create(OptionType type, double strike) noexcept;
};

struct PricingResult {
    double price = 0.0;
    double std_error = 0.0;
    double ci_low = 0.0;
    double ci_high = 0.0;
    double variance = 0.0;
    std::size_t paths = 0;
};

struct GreekEstimate {
    double value = 0.0;
    double std_error = 0.0;
};

struct GreeksResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    double vega = 0.0;
    double theta = 0.0;
    double rho = 0.0;
};

struct MCGreeksResult {
    GreekEstimate price{};
    GreekEstimate delta{};
    GreekEstimate gamma{};
    GreekEstimate vega{};
    GreekEstimate theta{};
    GreekEstimate rho{};
    std::size_t paths = 0;
};

} // namespace pricer

#endif // PRICER_CORE_TYPES_HPP

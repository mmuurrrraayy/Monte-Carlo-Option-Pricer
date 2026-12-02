#ifndef PRICER_CORE_TYPES_HPP
#define PRICER_CORE_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <variant>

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

enum class BarrierType : std::uint8_t {
    UpOut,
    DownOut,
    UpIn,
    DownIn,
};

enum class LookbackStyle : std::uint8_t {
    FixedStrike,
    FloatingStrike,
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
    InvalidCorrelation,
    NonPositiveKappaOrTheta,
    NonPositiveVolOfVol,
    InvalidBarrier,
    InvalidInitialVariance,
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

struct HestonParams {
    double s0 = 0.0;
    double r = 0.0;
    double v0 = 0.0;
    double kappa = 0.0;
    double theta = 0.0;
    double xi = 0.0;
    double rho = 0.0;
    double T = 0.0;
    double q = 0.0;

    [[nodiscard]] static std::expected<HestonParams, ValidationError>
    create(double s0, double r, double v0, double kappa, double theta,
           double xi, double rho, double T, double q = 0.0) noexcept;
};

struct EuropeanSpec {
    OptionType type = OptionType::Call;
    double strike = 0.0;

    [[nodiscard]] static std::expected<EuropeanSpec, ValidationError>
    create(OptionType type, double strike) noexcept;
};

struct GeometricAsianSpec {
    OptionType type = OptionType::Call;
    double strike = 0.0;

    [[nodiscard]] static std::expected<GeometricAsianSpec, ValidationError>
    create(OptionType type, double strike) noexcept;
};

struct ArithmeticAsianSpec {
    OptionType type = OptionType::Call;
    double strike = 0.0;

    [[nodiscard]] static std::expected<ArithmeticAsianSpec, ValidationError>
    create(OptionType type, double strike) noexcept;
};

struct BarrierSpec {
    OptionType type = OptionType::Call;
    BarrierType barrier_type = BarrierType::UpOut;
    double strike = 0.0;
    double barrier = 0.0;

    [[nodiscard]] static std::expected<BarrierSpec, ValidationError>
    create(OptionType type, BarrierType barrier_type,
           double strike, double barrier, double s0) noexcept;

    [[nodiscard]] bool is_valid_for_spot(double s0) const noexcept;
};

struct LookbackSpec {
    OptionType type = OptionType::Call;
    LookbackStyle style = LookbackStyle::FixedStrike;
    double strike = 0.0;

    [[nodiscard]] static std::expected<LookbackSpec, ValidationError>
    create_fixed(OptionType type, double strike) noexcept;

    [[nodiscard]] static std::expected<LookbackSpec, ValidationError>
    create_floating(OptionType type) noexcept;

    [[nodiscard]] static std::expected<LookbackSpec, ValidationError>
    create(OptionType type, LookbackStyle style, double strike = 0.0) noexcept;
};

using PayoffSpec = std::variant<
    EuropeanSpec,
    GeometricAsianSpec,
    ArithmeticAsianSpec,
    BarrierSpec,
    LookbackSpec>;

using SmoothPayoffSpec = std::variant<
    EuropeanSpec,
    GeometricAsianSpec,
    ArithmeticAsianSpec,
    LookbackSpec>;

[[nodiscard]] PayoffSpec to_payoff_spec(const SmoothPayoffSpec& spec) noexcept;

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

struct BarrierGreeksResult {
    GreekEstimate price{};
    GreekEstimate delta{};
    GreekEstimate vega{};
    GreekEstimate theta{};
    GreekEstimate rho{};
    std::size_t paths = 0;
};

// d_long_run_var = dV/d(theta_heston); theta = -dV/dT.
struct HestonGreeksResult {
    GreekEstimate price{};
    GreekEstimate delta{};
    GreekEstimate d_v0{};
    GreekEstimate d_long_run_var{};
    GreekEstimate theta{};
    GreekEstimate rho{};
    std::size_t paths = 0;
};

} // namespace pricer

#endif // PRICER_CORE_TYPES_HPP

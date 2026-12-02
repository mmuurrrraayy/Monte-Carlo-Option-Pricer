#include "pricer/core/types.hpp"

#include <cmath>

namespace pricer {

std::string_view to_string(ValidationError err) noexcept {
    switch (err) {
        case ValidationError::NonPositiveSpot:         return "spot price must be finite and > 0";
        case ValidationError::NonPositiveStrike:       return "strike price must be finite and > 0";
        case ValidationError::InvalidRate:             return "interest rate must be finite";
        case ValidationError::InvalidDividendYield:    return "dividend yield must be finite";
        case ValidationError::NegativeVolatility:      return "volatility must be finite and >= 0";
        case ValidationError::NonPositiveMaturity:     return "maturity must be finite and > 0";
        case ValidationError::InvalidSteps:            return "time steps must be >= 1";
        case ValidationError::InvalidPaths:            return "path count must be >= 2 (>= 4 for antithetic)";
        case ValidationError::InvalidCorrelation:      return "correlation must be finite and in [-1, 1]";
        case ValidationError::NonPositiveKappaOrTheta: return "kappa and theta must be finite and > 0";
        case ValidationError::NonPositiveVolOfVol:     return "vol-of-vol (xi) must be finite and > 0";
        case ValidationError::InvalidBarrier:          return "barrier level is invalid for spot/type";
        case ValidationError::InvalidInitialVariance:  return "initial variance (v0) must be finite and >= 0";
        case ValidationError::InvalidBump:             return "bump size must be finite and > 0";
    }
    return "unknown validation error";
}

std::expected<MarketParams, ValidationError>
MarketParams::create(double s0, double r, double sigma, double T, double q) noexcept {
    if (!std::isfinite(s0) || s0 <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveSpot);
    }
    if (!std::isfinite(r)) {
        return std::unexpected(ValidationError::InvalidRate);
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        return std::unexpected(ValidationError::NegativeVolatility);
    }
    if (!std::isfinite(T) || T <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveMaturity);
    }
    if (!std::isfinite(q)) {
        return std::unexpected(ValidationError::InvalidDividendYield);
    }
    return MarketParams{s0, r, sigma, T, q};
}

std::expected<HestonParams, ValidationError>
HestonParams::create(double s0, double r, double v0, double kappa, double theta,
                     double xi, double rho, double T, double q) noexcept {
    if (!std::isfinite(s0) || s0 <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveSpot);
    }
    if (!std::isfinite(r)) {
        return std::unexpected(ValidationError::InvalidRate);
    }
    if (!std::isfinite(v0) || v0 < 0.0) {
        return std::unexpected(ValidationError::InvalidInitialVariance);
    }
    if (!std::isfinite(kappa) || kappa <= 0.0 || !std::isfinite(theta) || theta <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveKappaOrTheta);
    }
    if (!std::isfinite(xi) || xi <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveVolOfVol);
    }
    if (!std::isfinite(rho) || rho < -1.0 || rho > 1.0) {
        return std::unexpected(ValidationError::InvalidCorrelation);
    }
    if (!std::isfinite(T) || T <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveMaturity);
    }
    if (!std::isfinite(q)) {
        return std::unexpected(ValidationError::InvalidDividendYield);
    }
    return HestonParams{s0, r, v0, kappa, theta, xi, rho, T, q};
}

std::expected<EuropeanSpec, ValidationError>
EuropeanSpec::create(OptionType type, double strike) noexcept {
    if (!std::isfinite(strike) || strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    return EuropeanSpec{type, strike};
}

std::expected<GeometricAsianSpec, ValidationError>
GeometricAsianSpec::create(OptionType type, double strike) noexcept {
    if (!std::isfinite(strike) || strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    return GeometricAsianSpec{type, strike};
}

std::expected<ArithmeticAsianSpec, ValidationError>
ArithmeticAsianSpec::create(OptionType type, double strike) noexcept {
    if (!std::isfinite(strike) || strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    return ArithmeticAsianSpec{type, strike};
}

bool BarrierSpec::is_valid_for_spot(double s0) const noexcept {
    if (!std::isfinite(s0) || s0 <= 0.0 || !std::isfinite(barrier) || barrier <= 0.0) {
        return false;
    }
    const bool is_up = (barrier_type == BarrierType::UpOut || barrier_type == BarrierType::UpIn);
    return is_up ? (s0 < barrier) : (s0 > barrier);
}

std::expected<BarrierSpec, ValidationError>
BarrierSpec::create(OptionType type, BarrierType barrier_type,
                    double strike, double barrier, double s0) noexcept {
    if (!std::isfinite(strike) || strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    if (!std::isfinite(s0) || s0 <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveSpot);
    }
    const BarrierSpec spec{type, barrier_type, strike, barrier};
    if (!spec.is_valid_for_spot(s0)) {
        return std::unexpected(ValidationError::InvalidBarrier);
    }
    return spec;
}

std::expected<LookbackSpec, ValidationError>
LookbackSpec::create_fixed(OptionType type, double strike) noexcept {
    if (!std::isfinite(strike) || strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    return LookbackSpec{type, LookbackStyle::FixedStrike, strike};
}

std::expected<LookbackSpec, ValidationError>
LookbackSpec::create_floating(OptionType type) noexcept {
    return LookbackSpec{type, LookbackStyle::FloatingStrike, 0.0};
}

std::expected<LookbackSpec, ValidationError>
LookbackSpec::create(OptionType type, LookbackStyle style, double strike) noexcept {
    if (style == LookbackStyle::FloatingStrike) {
        return create_floating(type);
    }
    return create_fixed(type, strike);
}

PayoffSpec to_payoff_spec(const SmoothPayoffSpec& spec) noexcept {
    if (const auto* p = std::get_if<EuropeanSpec>(&spec)) {
        return *p;
    }
    if (const auto* p = std::get_if<GeometricAsianSpec>(&spec)) {
        return *p;
    }
    if (const auto* p = std::get_if<ArithmeticAsianSpec>(&spec)) {
        return *p;
    }
    if (const auto* p = std::get_if<LookbackSpec>(&spec)) {
        return *p;
    }
    return EuropeanSpec{};
}

} // namespace pricer

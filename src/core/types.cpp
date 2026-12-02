#include "pricer/core/types.hpp"

#include <cmath>

namespace pricer {

std::string_view to_string(ValidationError err) noexcept {
    switch (err) {
        case ValidationError::NonPositiveSpot:      return "spot price must be finite and > 0";
        case ValidationError::NonPositiveStrike:    return "strike price must be finite and > 0";
        case ValidationError::InvalidRate:          return "interest rate must be finite";
        case ValidationError::InvalidDividendYield: return "dividend yield must be finite";
        case ValidationError::NegativeVolatility:   return "volatility must be finite and >= 0";
        case ValidationError::NonPositiveMaturity:  return "maturity must be finite and > 0";
        case ValidationError::InvalidSteps:         return "time steps must be >= 1";
        case ValidationError::InvalidPaths:         return "path count must be >= 2 (>= 4 for antithetic)";
        case ValidationError::InvalidBump:          return "bump size must be finite and > 0";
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

std::expected<EuropeanSpec, ValidationError>
EuropeanSpec::create(OptionType type, double strike) noexcept {
    if (!std::isfinite(strike) || strike <= 0.0) {
        return std::unexpected(ValidationError::NonPositiveStrike);
    }
    return EuropeanSpec{type, strike};
}

} // namespace pricer

#include "pricer/engines/black_scholes.hpp"

#include <cmath>

namespace pricer {

double black_scholes_price(OptionType type, double S, double K, double r,
                           double q, double sigma, double tau) noexcept {
    if (type == OptionType::Call) {
        return black_scholes_price_ad<OptionType::Call>(S, K, r, q, sigma, tau);
    }
    return black_scholes_price_ad<OptionType::Put>(S, K, r, q, sigma, tau);
}

GreeksResult black_scholes_greeks(OptionType type, double S, double K, double r,
                                  double q, double sigma, double tau) noexcept {
    constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;

    if (tau <= 0.0) {
        if (type == OptionType::Call) {
            return GreeksResult{
                .price = S > K ? (S - K) : 0.0,
                .delta = S > K ? 1.0 : 0.0,
                .gamma = 0.0,
                .vega = 0.0,
                .theta = 0.0,
                .rho = 0.0,
            };
        }
        return GreeksResult{
            .price = K > S ? (K - S) : 0.0,
            .delta = K > S ? -1.0 : 0.0,
            .gamma = 0.0,
            .vega = 0.0,
            .theta = 0.0,
            .rho = 0.0,
        };
    }

    const double disc_r = std::exp(-r * tau);
    const double disc_q = std::exp(-q * tau);
    const double s_dq = S * disc_q;
    const double k_dr = K * disc_r;

    if (sigma <= 0.0) {
        if (type == OptionType::Call) {
            const bool itm = s_dq > k_dr;
            return GreeksResult{
                .price = itm ? (s_dq - k_dr) : 0.0,
                .delta = itm ? disc_q : 0.0,
                .gamma = 0.0,
                .vega = 0.0,
                .theta = itm ? (q * s_dq - r * k_dr) : 0.0,
                .rho = itm ? (k_dr * tau) : 0.0,
            };
        }
        const bool itm = k_dr > s_dq;
        return GreeksResult{
            .price = itm ? (k_dr - s_dq) : 0.0,
            .delta = itm ? -disc_q : 0.0,
            .gamma = 0.0,
            .vega = 0.0,
            .theta = itm ? (r * k_dr - q * s_dq) : 0.0,
            .rho = itm ? (-k_dr * tau) : 0.0,
        };
    }

    const double sqrt_t = std::sqrt(tau);
    const double vol_sqrt_t = sigma * sqrt_t;
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / vol_sqrt_t;
    const double d2 = d1 - vol_sqrt_t;
    const double phi_d1 = kInvSqrt2Pi * std::exp(-0.5 * d1 * d1);

    const double gamma = (disc_q * phi_d1) / (S * vol_sqrt_t);
    const double vega = s_dq * phi_d1 * sqrt_t;
    const double theta_diff = -0.5 * (s_dq * phi_d1 * sigma) / sqrt_t;

    if (type == OptionType::Call) {
        const double nd1 = norm_cdf(d1);
        const double nd2 = norm_cdf(d2);
        return GreeksResult{
            .price = s_dq * nd1 - k_dr * nd2,
            .delta = disc_q * nd1,
            .gamma = gamma,
            .vega = vega,
            .theta = theta_diff - r * k_dr * nd2 + q * s_dq * nd1,
            .rho = k_dr * tau * nd2,
        };
    }
    const double n_neg_d1 = norm_cdf(-d1);
    const double n_neg_d2 = norm_cdf(-d2);
    return GreeksResult{
        .price = k_dr * n_neg_d2 - s_dq * n_neg_d1,
        .delta = -disc_q * n_neg_d1,
        .gamma = gamma,
        .vega = vega,
        .theta = theta_diff + r * k_dr * n_neg_d2 - q * s_dq * n_neg_d1,
        .rho = -k_dr * tau * n_neg_d2,
    };
}

} // namespace pricer

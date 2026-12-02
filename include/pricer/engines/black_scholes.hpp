#ifndef PRICER_ENGINES_BLACK_SCHOLES_HPP
#define PRICER_ENGINES_BLACK_SCHOLES_HPP

#include "pricer/core/dual.hpp"
#include "pricer/core/math.hpp"
#include "pricer/core/types.hpp"

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace pricer {

struct AlignedBuffer {
    static constexpr std::size_t kAlignment = 64;

    AlignedBuffer() noexcept = default;
    explicit AlignedBuffer(std::size_t count) noexcept;
    ~AlignedBuffer() noexcept;

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void reset() noexcept;
    void fill(double value) noexcept;

    [[nodiscard]] double* data() noexcept { return ptr_; }
    [[nodiscard]] const double* data() const noexcept { return ptr_; }
    [[nodiscard]] double& operator[](std::size_t i) noexcept { return ptr_[i]; }
    [[nodiscard]] const double& operator[](std::size_t i) const noexcept { return ptr_[i]; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    double* ptr_ = nullptr;
    std::size_t size_ = 0;
};

struct OptionChainSoA {
    AlignedBuffer spot;
    AlignedBuffer strike;
    AlignedBuffer rate;
    AlignedBuffer div_yield;
    AlignedBuffer vol;
    AlignedBuffer tau;
    std::size_t count = 0;
    std::size_t padded_n = 0;

    OptionChainSoA() noexcept = default;
    explicit OptionChainSoA(std::size_t n) noexcept;

    void set(std::size_t i, double s, double k, double r,
             double q, double v, double t) noexcept {
        spot[i] = s;
        strike[i] = k;
        rate[i] = r;
        div_yield[i] = q;
        vol[i] = v;
        tau[i] = t;
    }

    [[nodiscard]] bool is_allocated() const noexcept {
        return count == 0 || (spot && strike && rate && div_yield && vol && tau);
    }
};

struct ChainGreeksSoA {
    AlignedBuffer price;
    AlignedBuffer delta;
    AlignedBuffer gamma;
    AlignedBuffer vega;
    AlignedBuffer theta;
    AlignedBuffer rho;
    std::size_t count = 0;
    std::size_t padded_n = 0;

    ChainGreeksSoA() noexcept = default;
    explicit ChainGreeksSoA(std::size_t n) noexcept;

    [[nodiscard]] bool is_allocated() const noexcept {
        return count == 0 || (price && delta && gamma && vega && theta && rho);
    }
};

[[nodiscard]] double black_scholes_price(OptionType type, double S, double K, double r,
                                         double q, double sigma, double tau) noexcept;

// Theta = -dV / dtau.
[[nodiscard]] GreeksResult black_scholes_greeks(OptionType type, double S, double K, double r,
                                                double q, double sigma, double tau) noexcept;

[[nodiscard]] double black_scholes_implied_vol(OptionType type, double S, double K, double r,
                                               double q, double tau, double market_price) noexcept;

void price_chain(OptionType type, const OptionChainSoA& in,
                 double* PRICER_RESTRICT out_price) noexcept;

void price_chain(OptionType type, const OptionChainSoA& in,
                 AlignedBuffer& out_price) noexcept;

void price_and_greeks_chain(OptionType type, const OptionChainSoA& in,
                            ChainGreeksSoA& out) noexcept;

void implied_vol_chain(OptionType type, const OptionChainSoA& in,
                       const double* PRICER_RESTRICT market_prices,
                       double* PRICER_RESTRICT out_iv) noexcept;

namespace detail {

template <typename T>
struct IsDual : std::false_type {};
template <typename U>
struct IsDual<Dual<U>> : std::true_type {};

template <typename T>
struct IsJet : std::false_type {};
template <typename U, std::size_t N>
struct IsJet<Jet<U, N>> : std::true_type {};

template <typename T>
[[nodiscard]] inline double bs_primal(const T& x) noexcept {
    if constexpr (IsDual<T>::value || IsJet<T>::value) {
        return static_cast<double>(x.val);
    } else {
        return static_cast<double>(x);
    }
}

template <typename T>
[[nodiscard]] inline T bs_select_le_zero(double cond, const T& if_le_zero,
                                         const T& if_gt_zero) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return cond <= 0.0 ? if_le_zero : if_gt_zero;
    } else if constexpr (IsDual<T>::value) {
        return T{
            cond <= 0.0 ? if_le_zero.val : if_gt_zero.val,
            cond <= 0.0 ? if_le_zero.d : if_gt_zero.d,
        };
    } else if constexpr (IsJet<T>::value) {
        T out;
        out.val = cond <= 0.0 ? if_le_zero.val : if_gt_zero.val;
        for (std::size_t i = 0; i < out.d.size(); ++i) {
            out.d[i] = cond <= 0.0 ? if_le_zero.d[i] : if_gt_zero.d[i];
        }
        return out;
    }
}

template <typename T>
[[nodiscard]] inline T bs_const_one() noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return 1.0;
    } else {
        return T::constant(1.0);
    }
}

template <typename T>
[[nodiscard]] inline T bs_safe_pos(const T& x) noexcept {
    return bs_select_le_zero(bs_primal(x), bs_const_one<T>(), x);
}

template <typename T>
[[nodiscard]] inline T bs_max_zero(const T& x) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return x < 0.0 ? 0.0 : x;
    } else {
        return pricer::max(x, 0.0);
    }
}

template <typename T>
[[nodiscard]] inline T bs_sqrt(const T& x) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return std::sqrt(x);
    } else {
        return pricer::sqrt(x);
    }
}

template <typename T>
[[nodiscard]] inline T bs_exp(const T& x) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return std::exp(x);
    } else {
        return pricer::exp(x);
    }
}

template <typename T>
[[nodiscard]] inline T bs_log(const T& x) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return std::log(x);
    } else {
        return pricer::log(x);
    }
}

template <typename T>
[[nodiscard]] inline T bs_norm_cdf(const T& x) noexcept {
    return pricer::norm_cdf(x);
}

} // namespace detail

// Scalar/AD template retained for Dual/Jet automatic differentiation verification.
template <OptionType Type, typename T>
[[nodiscard]] inline T
black_scholes_price_ad(T S, T K, T r, T q, T sigma, T tau) noexcept {
    const T safe_tau = detail::bs_safe_pos(tau);
    const T safe_sigma = detail::bs_safe_pos(sigma);

    const T sqrt_t = detail::bs_sqrt(safe_tau);
    const T vol_sqrt_t = safe_sigma * sqrt_t;

    const T d1 = (detail::bs_log(S / K) + (r - q + 0.5 * safe_sigma * safe_sigma) * safe_tau)
               / vol_sqrt_t;
    const T d2 = d1 - vol_sqrt_t;

    const T disc_r = detail::bs_exp(-r * safe_tau);
    const T disc_q = detail::bs_exp(-q * safe_tau);
    const T s_dq = S * disc_q;
    const T k_dr = K * disc_r;

    T bs_val;
    T zero_vol_val;
    T intrinsic;
    if constexpr (Type == OptionType::Call) {
        bs_val = s_dq * detail::bs_norm_cdf(d1) - k_dr * detail::bs_norm_cdf(d2);
        zero_vol_val = detail::bs_max_zero(s_dq - k_dr);
        intrinsic = detail::bs_max_zero(S - K);
    } else {
        bs_val = k_dr * detail::bs_norm_cdf(-d2) - s_dq * detail::bs_norm_cdf(-d1);
        zero_vol_val = detail::bs_max_zero(k_dr - s_dq);
        intrinsic = detail::bs_max_zero(K - S);
    }

    const T price_pos_tau = detail::bs_select_le_zero(
        detail::bs_primal(sigma), zero_vol_val, bs_val);
    return detail::bs_select_le_zero(
        detail::bs_primal(tau), intrinsic, price_pos_tau);
}

} // namespace pricer

#endif // PRICER_ENGINES_BLACK_SCHOLES_HPP

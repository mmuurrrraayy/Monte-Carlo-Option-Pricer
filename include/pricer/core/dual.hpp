#ifndef PRICER_CORE_DUAL_HPP
#define PRICER_CORE_DUAL_HPP

#include "pricer/core/math.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace pricer {

template <typename T = double>
struct Dual {
    T val{};
    T d{};

    constexpr Dual() noexcept = default;
    constexpr Dual(T v, T deriv) noexcept : val(v), d(deriv) {}
    constexpr explicit Dual(T v) noexcept : val(v), d(T{0}) {}

    [[nodiscard]] static constexpr Dual constant(T v) noexcept {
        return Dual{v, T{0}};
    }

    [[nodiscard]] static constexpr Dual variable(T v) noexcept {
        return Dual{v, T{1}};
    }

    constexpr Dual& operator+=(const Dual& rhs) noexcept {
        val += rhs.val;
        d += rhs.d;
        return *this;
    }

    constexpr Dual& operator-=(const Dual& rhs) noexcept {
        val -= rhs.val;
        d -= rhs.d;
        return *this;
    }

    constexpr Dual& operator*=(const Dual& rhs) noexcept {
        d = d * rhs.val + val * rhs.d;
        val *= rhs.val;
        return *this;
    }

    constexpr Dual& operator/=(const Dual& rhs) noexcept {
        const T inv = T{1} / rhs.val;
        const T q = val * inv;
        d = (d - q * rhs.d) * inv;
        val = q;
        return *this;
    }

    constexpr Dual& operator+=(T s) noexcept {
        val += s;
        return *this;
    }

    constexpr Dual& operator-=(T s) noexcept {
        val -= s;
        return *this;
    }

    constexpr Dual& operator*=(T s) noexcept {
        val *= s;
        d *= s;
        return *this;
    }

    constexpr Dual& operator/=(T s) noexcept {
        const T inv = T{1} / s;
        val *= inv;
        d *= inv;
        return *this;
    }
};

template <typename T>
[[nodiscard]] constexpr Dual<T> operator+(const Dual<T>& x) noexcept {
    return x;
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator-(const Dual<T>& x) noexcept {
    return Dual<T>{-x.val, -x.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator+(const Dual<T>& a, const Dual<T>& b) noexcept {
    return Dual<T>{a.val + b.val, a.d + b.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator-(const Dual<T>& a, const Dual<T>& b) noexcept {
    return Dual<T>{a.val - b.val, a.d - b.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator*(const Dual<T>& a, const Dual<T>& b) noexcept {
    return Dual<T>{a.val * b.val, a.d * b.val + a.val * b.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator/(const Dual<T>& a, const Dual<T>& b) noexcept {
    const T inv = T{1} / b.val;
    const T q = a.val * inv;
    return Dual<T>{q, (a.d - q * b.d) * inv};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator+(const Dual<T>& a, T s) noexcept {
    return Dual<T>{a.val + s, a.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator+(T s, const Dual<T>& b) noexcept {
    return Dual<T>{s + b.val, b.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator-(const Dual<T>& a, T s) noexcept {
    return Dual<T>{a.val - s, a.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator-(T s, const Dual<T>& b) noexcept {
    return Dual<T>{s - b.val, -b.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator*(const Dual<T>& a, T s) noexcept {
    return Dual<T>{a.val * s, a.d * s};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator*(T s, const Dual<T>& b) noexcept {
    return Dual<T>{s * b.val, s * b.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator/(const Dual<T>& a, T s) noexcept {
    const T inv = T{1} / s;
    return Dual<T>{a.val * inv, a.d * inv};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> operator/(T s, const Dual<T>& b) noexcept {
    const T inv = T{1} / b.val;
    const T q = s * inv;
    return Dual<T>{q, -(q * inv) * b.d};
}

template <typename T>
[[nodiscard]] inline Dual<T> sqrt(const Dual<T>& x) noexcept {
    const T s = std::sqrt(x.val);
    const T inv_2s = T{0.5} / s;
    return Dual<T>{s, x.d * inv_2s};
}

template <typename T>
[[nodiscard]] inline Dual<T> exp(const Dual<T>& x) noexcept {
    const T e = std::exp(x.val);
    return Dual<T>{e, e * x.d};
}

template <typename T>
[[nodiscard]] inline Dual<T> log(const Dual<T>& x) noexcept {
    return Dual<T>{std::log(x.val), x.d / x.val};
}

template <typename T>
[[nodiscard]] inline Dual<T> norm_cdf(const Dual<T>& x) noexcept {
    constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;
    const T c = static_cast<T>(pricer::norm_cdf(static_cast<double>(x.val)));
    const T p = static_cast<T>(kInvSqrt2Pi) * std::exp(T{-0.5} * x.val * x.val);
    return Dual<T>{c, p * x.d};
}

template <typename T>
[[nodiscard]] constexpr Dual<T> max(const Dual<T>& x, T k) noexcept {
    return Dual<T>{
        (x.val < k) ? k : x.val,
        (x.val > k) ? x.d : T{0},
    };
}

template <typename T>
[[nodiscard]] constexpr Dual<T> max(T k, const Dual<T>& x) noexcept {
    return max(x, k);
}

template <typename T>
[[nodiscard]] constexpr Dual<T> max(const Dual<T>& a, const Dual<T>& b) noexcept {
    return Dual<T>{
        (a.val < b.val) ? b.val : a.val,
        (a.val > b.val) ? a.d : b.d,
    };
}

template <typename T>
[[nodiscard]] constexpr Dual<T> min(const Dual<T>& a, const Dual<T>& b) noexcept {
    return Dual<T>{
        (b.val < a.val) ? b.val : a.val,
        (b.val > a.val) ? a.d : b.d,
    };
}

template <typename T, std::size_t N>
struct Jet {
    T val{};
    std::array<T, N> d{};

    constexpr Jet() noexcept = default;

    constexpr Jet(T v, const std::array<T, N>& derivs) noexcept
        : val(v), d(derivs) {}

    constexpr explicit Jet(T v) noexcept : val(v) {
        d.fill(T{0});
    }

    [[nodiscard]] static constexpr Jet constant(T v) noexcept {
        return Jet(v);
    }

    template <std::size_t Idx>
    [[nodiscard]] static constexpr Jet variable(T v) noexcept {
        static_assert(Idx < N, "Jet variable index out of bounds");
        Jet j(v);
        j.d[Idx] = T{1};
        return j;
    }

    constexpr Jet& operator+=(const Jet& rhs) noexcept {
        val += rhs.val;
        for (std::size_t i = 0; i < N; ++i) {
            d[i] += rhs.d[i];
        }
        return *this;
    }

    constexpr Jet& operator-=(const Jet& rhs) noexcept {
        val -= rhs.val;
        for (std::size_t i = 0; i < N; ++i) {
            d[i] -= rhs.d[i];
        }
        return *this;
    }

    constexpr Jet& operator*=(const Jet& rhs) noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            d[i] = d[i] * rhs.val + val * rhs.d[i];
        }
        val *= rhs.val;
        return *this;
    }

    constexpr Jet& operator/=(const Jet& rhs) noexcept {
        const T inv = T{1} / rhs.val;
        const T q = val * inv;
        for (std::size_t i = 0; i < N; ++i) {
            d[i] = (d[i] - q * rhs.d[i]) * inv;
        }
        val = q;
        return *this;
    }

    constexpr Jet& operator+=(T s) noexcept {
        val += s;
        return *this;
    }

    constexpr Jet& operator-=(T s) noexcept {
        val -= s;
        return *this;
    }

    constexpr Jet& operator*=(T s) noexcept {
        val *= s;
        for (std::size_t i = 0; i < N; ++i) {
            d[i] *= s;
        }
        return *this;
    }

    constexpr Jet& operator/=(T s) noexcept {
        const T inv = T{1} / s;
        val *= inv;
        for (std::size_t i = 0; i < N; ++i) {
            d[i] *= inv;
        }
        return *this;
    }
};

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator+(const Jet<T, N>& x) noexcept {
    return x;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator-(const Jet<T, N>& x) noexcept {
    Jet<T, N> r;
    r.val = -x.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = -x.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator+(const Jet<T, N>& a, const Jet<T, N>& b) noexcept {
    Jet<T, N> r;
    r.val = a.val + b.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = a.d[i] + b.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator-(const Jet<T, N>& a, const Jet<T, N>& b) noexcept {
    Jet<T, N> r;
    r.val = a.val - b.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = a.d[i] - b.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator*(const Jet<T, N>& a, const Jet<T, N>& b) noexcept {
    Jet<T, N> r;
    r.val = a.val * b.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = a.d[i] * b.val + a.val * b.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator/(const Jet<T, N>& a, const Jet<T, N>& b) noexcept {
    const T inv = T{1} / b.val;
    const T q = a.val * inv;
    Jet<T, N> r;
    r.val = q;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = (a.d[i] - q * b.d[i]) * inv;
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator+(const Jet<T, N>& a, T s) noexcept {
    return Jet<T, N>{a.val + s, a.d};
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator+(T s, const Jet<T, N>& b) noexcept {
    return Jet<T, N>{s + b.val, b.d};
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator-(const Jet<T, N>& a, T s) noexcept {
    return Jet<T, N>{a.val - s, a.d};
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator-(T s, const Jet<T, N>& b) noexcept {
    Jet<T, N> r;
    r.val = s - b.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = -b.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator*(const Jet<T, N>& a, T s) noexcept {
    Jet<T, N> r;
    r.val = a.val * s;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = a.d[i] * s;
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator*(T s, const Jet<T, N>& b) noexcept {
    return b * s;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator/(const Jet<T, N>& a, T s) noexcept {
    const T inv = T{1} / s;
    return a * inv;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> operator/(T s, const Jet<T, N>& b) noexcept {
    const T inv = T{1} / b.val;
    const T q = s * inv;
    const T scale = -(q * inv);
    Jet<T, N> r;
    r.val = q;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = scale * b.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] inline Jet<T, N> sqrt(const Jet<T, N>& x) noexcept {
    const T s = std::sqrt(x.val);
    const T inv_2s = T{0.5} / s;
    Jet<T, N> r;
    r.val = s;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = x.d[i] * inv_2s;
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] inline Jet<T, N> exp(const Jet<T, N>& x) noexcept {
    const T e = std::exp(x.val);
    Jet<T, N> r;
    r.val = e;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = e * x.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] inline Jet<T, N> log(const Jet<T, N>& x) noexcept {
    const T inv = T{1} / x.val;
    Jet<T, N> r;
    r.val = std::log(x.val);
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = x.d[i] * inv;
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] inline Jet<T, N> norm_cdf(const Jet<T, N>& x) noexcept {
    constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;
    const T c = static_cast<T>(pricer::norm_cdf(static_cast<double>(x.val)));
    const T p = static_cast<T>(kInvSqrt2Pi) * std::exp(T{-0.5} * x.val * x.val);
    Jet<T, N> r;
    r.val = c;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = p * x.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> max(const Jet<T, N>& x, T k) noexcept {
    Jet<T, N> r;
    r.val = (x.val < k) ? k : x.val;
    const bool gt = (x.val > k);
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = gt ? x.d[i] : T{0};
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> max(T k, const Jet<T, N>& x) noexcept {
    return max(x, k);
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> max(const Jet<T, N>& a, const Jet<T, N>& b) noexcept {
    Jet<T, N> r;
    r.val = (a.val < b.val) ? b.val : a.val;
    const bool gt = (a.val > b.val);
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = gt ? a.d[i] : b.d[i];
    }
    return r;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr Jet<T, N> min(const Jet<T, N>& a, const Jet<T, N>& b) noexcept {
    Jet<T, N> r;
    r.val = (b.val < a.val) ? b.val : a.val;
    const bool lt = (b.val > a.val);
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = lt ? a.d[i] : b.d[i];
    }
    return r;
}

} // namespace pricer

#endif // PRICER_CORE_DUAL_HPP

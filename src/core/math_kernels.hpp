#ifndef PRICER_SRC_CORE_MATH_KERNELS_HPP
#define PRICER_SRC_CORE_MATH_KERNELS_HPP

#include "pricer/core/types.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace pricer::kernels {

// All strip-level math kernels use pure standard C++23 (<cmath> std::fma,
// <bit> std::bit_cast) with zero double <-> int64_t static_casts and keep
// polynomial bodies directly inside each strip loop so Clang auto-vectorizes
// every kernel cleanly (including under ThinLTO/IPO).

template <std::size_t N>
inline void fast_exp_strip(const double* PRICER_RESTRICT in,
                           double* PRICER_RESTRICT out) noexcept {
    constexpr double kLog2E = 0x1.71547652b82fep+0;   // 1 / ln(2)
    constexpr double kMagic = 6755399441055744.0;     // 1.5 * 2^52
    constexpr double kLn2Hi = 0x1.62e42fefa38p-1;     // 13 trailing zero bits (Cody-Waite)
    constexpr double kLn2Lo = 0x1.ef35793c7673p-45;   // ln(2) - kLn2Hi

    for (std::size_t i = 0; i < N; ++i) {
        const double x = in[i];
        // NaN-preserving clamp keeping k in [-1022, 1023] so 2^k stays normal.
        const double xc = (x < -708.396) ? -708.396 : ((x > 709.08) ? 709.08 : x);

        const double k_magic = std::fma(xc, kLog2E, kMagic);
        const double k = k_magic - kMagic;
        const double r = std::fma(-k, kLn2Lo, std::fma(-k, kLn2Hi, xc));

        // Degree-11 Remez minimax for exp(r) on [-ln(2)/2, ln(2)/2]; c0 = c1 = 1.
        double p = std::fma(0x1.af8d9fe87cef4p-26, r, 0x1.28b4062b9abaep-22);
        p = std::fma(p, r, 0x1.71ddd95f28ec5p-19);
        p = std::fma(p, r, 0x1.a01991abb830fp-16);
        p = std::fma(p, r, 0x1.a01a01bec1a41p-13);
        p = std::fma(p, r, 0x1.6c16c187fc372p-10);
        p = std::fma(p, r, 0x1.111111110c4c4p-7);
        p = std::fma(p, r, 0x1.555555554f0cdp-5);
        p = std::fma(p, r, 0x1.555555555556ap-3);
        p = std::fma(p, r, 0x1.0000000000011p-1);
        p = std::fma(p, r, 1.0);
        p = std::fma(p, r, 1.0);

        const std::uint64_t ki = std::bit_cast<std::uint64_t>(k_magic) + 1023ULL;
        const double pow2k = std::bit_cast<double>(ki << 52);
        out[i] = p * pow2k;
    }
}

template <std::size_t N>
inline void fast_exp_scaled_strip(const double* PRICER_RESTRICT in,
                                  double scale,
                                  double* PRICER_RESTRICT out) noexcept {
    constexpr double kLog2E = 0x1.71547652b82fep+0;
    constexpr double kMagic = 6755399441055744.0;
    constexpr double kLn2Hi = 0x1.62e42fefa38p-1;
    constexpr double kLn2Lo = 0x1.ef35793c7673p-45;

    for (std::size_t i = 0; i < N; ++i) {
        const double x = scale * in[i];
        const double xc = (x < -708.396) ? -708.396 : ((x > 709.08) ? 709.08 : x);

        const double k_magic = std::fma(xc, kLog2E, kMagic);
        const double k = k_magic - kMagic;
        const double r = std::fma(-k, kLn2Lo, std::fma(-k, kLn2Hi, xc));

        double p = std::fma(0x1.af8d9fe87cef4p-26, r, 0x1.28b4062b9abaep-22);
        p = std::fma(p, r, 0x1.71ddd95f28ec5p-19);
        p = std::fma(p, r, 0x1.a01991abb830fp-16);
        p = std::fma(p, r, 0x1.a01a01bec1a41p-13);
        p = std::fma(p, r, 0x1.6c16c187fc372p-10);
        p = std::fma(p, r, 0x1.111111110c4c4p-7);
        p = std::fma(p, r, 0x1.555555554f0cdp-5);
        p = std::fma(p, r, 0x1.555555555556ap-3);
        p = std::fma(p, r, 0x1.0000000000011p-1);
        p = std::fma(p, r, 1.0);
        p = std::fma(p, r, 1.0);

        const std::uint64_t ki = std::bit_cast<std::uint64_t>(k_magic) + 1023ULL;
        const double pow2k = std::bit_cast<double>(ki << 52);
        out[i] = p * pow2k;
    }
}

inline void fast_exp_strip_n(const double* PRICER_RESTRICT in,
                             double* PRICER_RESTRICT out,
                             std::size_t n) noexcept {
    constexpr double kLog2E = 0x1.71547652b82fep+0;
    constexpr double kMagic = 6755399441055744.0;
    constexpr double kLn2Hi = 0x1.62e42fefa38p-1;
    constexpr double kLn2Lo = 0x1.ef35793c7673p-45;

    for (std::size_t i = 0; i < n; ++i) {
        const double x = in[i];
        const double xc = (x < -708.396) ? -708.396 : ((x > 709.08) ? 709.08 : x);

        const double k_magic = std::fma(xc, kLog2E, kMagic);
        const double k = k_magic - kMagic;
        const double r = std::fma(-k, kLn2Lo, std::fma(-k, kLn2Hi, xc));

        double p = std::fma(0x1.af8d9fe87cef4p-26, r, 0x1.28b4062b9abaep-22);
        p = std::fma(p, r, 0x1.71ddd95f28ec5p-19);
        p = std::fma(p, r, 0x1.a01991abb830fp-16);
        p = std::fma(p, r, 0x1.a01a01bec1a41p-13);
        p = std::fma(p, r, 0x1.6c16c187fc372p-10);
        p = std::fma(p, r, 0x1.111111110c4c4p-7);
        p = std::fma(p, r, 0x1.555555554f0cdp-5);
        p = std::fma(p, r, 0x1.555555555556ap-3);
        p = std::fma(p, r, 0x1.0000000000011p-1);
        p = std::fma(p, r, 1.0);
        p = std::fma(p, r, 1.0);

        const std::uint64_t ki = std::bit_cast<std::uint64_t>(k_magic) + 1023ULL;
        const double pow2k = std::bit_cast<double>(ki << 52);
        out[i] = p * pow2k;
    }
}

template <std::size_t N>
inline void fast_log_strip(const double* PRICER_RESTRICT in,
                           double* PRICER_RESTRICT out) noexcept {
    constexpr double kSqrt2 = 0x1.6a09e667f3bcdp+0;
    constexpr double kLn2Hi = 0x1.62e42fefa38p-1;
    constexpr double kLn2Lo = 0x1.ef35793c7673p-45;
    constexpr double kQNaN = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t i = 0; i < N; ++i) {
        const double x = in[i];
        const std::uint64_t bits = std::bit_cast<std::uint64_t>(x);

        const std::uint64_t e_bits = (bits >> 52) & 0x7FFULL;
        const std::uint64_t e_magic_i = e_bits | 0x4330000000000000ULL;
        double e = std::bit_cast<double>(e_magic_i) - 4503599627371519.0;

        const std::uint64_t mant_bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
        double m = std::bit_cast<double>(mant_bits);

        const bool ge_sqrt2 = (m >= kSqrt2);
        m = ge_sqrt2 ? (m * 0.5) : m;
        e = ge_sqrt2 ? (e + 1.0) : e;

        const double f = (m - 1.0) / (m + 1.0);
        const double s = f * f;

        double p = std::fma(0x1.2b5f0a3e7cb11p-4, s, 0x1.39fdc7dff97bp-4);
        p = std::fma(p, s, 0x1.7462b9b7cb0c5p-4);
        p = std::fma(p, s, 0x1.c71c62d1c7546p-4);
        p = std::fma(p, s, 0x1.2492492e02b0fp-3);
        p = std::fma(p, s, 0x1.999999999522ep-3);
        p = std::fma(p, s, 0x1.5555555555558p-2);

        const double two_f = f + f;
        const double ln_m = std::fma(two_f * s, p, two_f);
        const double res = std::fma(e, kLn2Hi, std::fma(e, kLn2Lo, ln_m));

        out[i] = (x > 0.0) ? res : kQNaN;
    }
}

inline void fast_log_strip_n(const double* PRICER_RESTRICT in,
                             double* PRICER_RESTRICT out,
                             std::size_t n) noexcept {
    constexpr double kSqrt2 = 0x1.6a09e667f3bcdp+0;
    constexpr double kLn2Hi = 0x1.62e42fefa38p-1;
    constexpr double kLn2Lo = 0x1.ef35793c7673p-45;
    constexpr double kQNaN = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t i = 0; i < n; ++i) {
        const double x = in[i];
        const std::uint64_t bits = std::bit_cast<std::uint64_t>(x);

        const std::uint64_t e_bits = (bits >> 52) & 0x7FFULL;
        const std::uint64_t e_magic_i = e_bits | 0x4330000000000000ULL;
        double e = std::bit_cast<double>(e_magic_i) - 4503599627371519.0;

        const std::uint64_t mant_bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
        double m = std::bit_cast<double>(mant_bits);

        const bool ge_sqrt2 = (m >= kSqrt2);
        m = ge_sqrt2 ? (m * 0.5) : m;
        e = ge_sqrt2 ? (e + 1.0) : e;

        const double f = (m - 1.0) / (m + 1.0);
        const double s = f * f;

        double p = std::fma(0x1.2b5f0a3e7cb11p-4, s, 0x1.39fdc7dff97bp-4);
        p = std::fma(p, s, 0x1.7462b9b7cb0c5p-4);
        p = std::fma(p, s, 0x1.c71c62d1c7546p-4);
        p = std::fma(p, s, 0x1.2492492e02b0fp-3);
        p = std::fma(p, s, 0x1.999999999522ep-3);
        p = std::fma(p, s, 0x1.5555555555558p-2);

        const double two_f = f + f;
        const double ln_m = std::fma(two_f * s, p, two_f);
        const double res = std::fma(e, kLn2Hi, std::fma(e, kLn2Lo, ln_m));

        out[i] = (x > 0.0) ? res : kQNaN;
    }
}

template <std::size_t N>
inline void fast_sincos_strip(const double* PRICER_RESTRICT in,
                              double* PRICER_RESTRICT out_sin,
                              double* PRICER_RESTRICT out_cos) noexcept {
    constexpr double kInvPiOver2 = 0x1.45f306dc9c883p-1; // 2 / pi
    constexpr double kMagic      = 6755399441055744.0;   // 1.5 * 2^52
    constexpr double kPi2Hi      = 0x1.921fb5444p+0;     // pi/2 high (16 zero bits)
    constexpr double kPi2Lo      = 0x1.68c234c4c6629p-39;

    for (std::size_t i = 0; i < N; ++i) {
        const double x = in[i];
        const double k_magic = std::fma(x, kInvPiOver2, kMagic);
        const double k = k_magic - kMagic;
        const std::uint64_t ki = std::bit_cast<std::uint64_t>(k_magic);

        const double r = std::fma(-k, kPi2Lo, std::fma(-k, kPi2Hi, x));
        const double s = r * r;

        double ps = std::fma(0x1.5e0b2d1aacbc5p-33, s, -0x1.ae600b3db902bp-26);
        ps = std::fma(ps, s,  0x1.71de3796c9c41p-19);
        ps = std::fma(ps, s, -0x1.a01a019e83e3p-13);
        ps = std::fma(ps, s,  0x1.1111111110bb3p-7);
        ps = std::fma(ps, s, -0x1.5555555555555p-3);
        const double sin_r = std::fma(r * s, ps, r);

        double pc = std::fma(-0x1.907db46c8b55p-37, s,  0x1.1eeb69037a64ap-29);
        pc = std::fma(pc, s, -0x1.27e4fa17f65f2p-22);
        pc = std::fma(pc, s,  0x1.a01a019f4ec9p-16);
        pc = std::fma(pc, s, -0x1.6c16c16c16967p-10);
        pc = std::fma(pc, s,  0x1.5555555555555p-5);
        const double cos_r = std::fma(s * s, pc, std::fma(-0.5, s, 1.0));

        const bool swap = ((ki & 1ULL) != 0ULL);
        const double sin_abs = swap ? cos_r : sin_r;
        const double cos_abs = swap ? sin_r : cos_r;

        const std::uint64_t sin_sign = (ki & 2ULL) << 62;
        const std::uint64_t cos_sign = ((ki + 1ULL) & 2ULL) << 62;

        out_sin[i] = std::bit_cast<double>(std::bit_cast<std::uint64_t>(sin_abs) ^ sin_sign);
        out_cos[i] = std::bit_cast<double>(std::bit_cast<std::uint64_t>(cos_abs) ^ cos_sign);
    }
}

inline void fast_sincos_strip_n(const double* PRICER_RESTRICT in,
                                double* PRICER_RESTRICT out_sin,
                                double* PRICER_RESTRICT out_cos,
                                std::size_t n) noexcept {
    constexpr double kInvPiOver2 = 0x1.45f306dc9c883p-1;
    constexpr double kMagic      = 6755399441055744.0;
    constexpr double kPi2Hi      = 0x1.921fb5444p+0;
    constexpr double kPi2Lo      = 0x1.68c234c4c6629p-39;

    for (std::size_t i = 0; i < n; ++i) {
        const double x = in[i];
        const double k_magic = std::fma(x, kInvPiOver2, kMagic);
        const double k = k_magic - kMagic;
        const std::uint64_t ki = std::bit_cast<std::uint64_t>(k_magic);

        const double r = std::fma(-k, kPi2Lo, std::fma(-k, kPi2Hi, x));
        const double s = r * r;

        double ps = std::fma(0x1.5e0b2d1aacbc5p-33, s, -0x1.ae600b3db902bp-26);
        ps = std::fma(ps, s,  0x1.71de3796c9c41p-19);
        ps = std::fma(ps, s, -0x1.a01a019e83e3p-13);
        ps = std::fma(ps, s,  0x1.1111111110bb3p-7);
        ps = std::fma(ps, s, -0x1.5555555555555p-3);
        const double sin_r = std::fma(r * s, ps, r);

        double pc = std::fma(-0x1.907db46c8b55p-37, s,  0x1.1eeb69037a64ap-29);
        pc = std::fma(pc, s, -0x1.27e4fa17f65f2p-22);
        pc = std::fma(pc, s,  0x1.a01a019f4ec9p-16);
        pc = std::fma(pc, s, -0x1.6c16c16c16967p-10);
        pc = std::fma(pc, s,  0x1.5555555555555p-5);
        const double cos_r = std::fma(s * s, pc, std::fma(-0.5, s, 1.0));

        const bool swap = ((ki & 1ULL) != 0ULL);
        const double sin_abs = swap ? cos_r : sin_r;
        const double cos_abs = swap ? sin_r : cos_r;

        const std::uint64_t sin_sign = (ki & 2ULL) << 62;
        const std::uint64_t cos_sign = ((ki + 1ULL) & 2ULL) << 62;

        out_sin[i] = std::bit_cast<double>(std::bit_cast<std::uint64_t>(sin_abs) ^ sin_sign);
        out_cos[i] = std::bit_cast<double>(std::bit_cast<std::uint64_t>(cos_abs) ^ cos_sign);
    }
}

// Cody (1969) 3-region rational erfc for Phi(x) and phi(x) sharing one exp(-x^2/2).
// Pre-computes exp(-0.5 * x2_hi) via strip-level fast_exp_strip so no loop contains a
// per-element math call. Region 3 runs only when any lane has |x|/sqrt(2) > 4.0.
template <std::size_t MaxN, bool FixedN = false>
inline void fast_norm_cdf_and_pdf_strip_impl(const double* PRICER_RESTRICT in,
                                             double* PRICER_RESTRICT out_cdf,
                                             double* PRICER_RESTRICT out_pdf,
                                             std::size_t n) noexcept {
    constexpr double kInvSqrt2   = 0x1.6a09e667f3bcdp-1; // 1 / sqrt(2)
    constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;
    constexpr double kInvSqrtPi  = 0x1.20dd750429b6dp-1; // 1 / sqrt(pi)

    const std::size_t count = FixedN ? MaxN : n;

    alignas(64) double exp_arg[MaxN];
    alignas(64) double x2_lo_buf[MaxN];
    alignas(64) double exp_hi_buf[MaxN];
    alignas(64) double exp_buf[MaxN];

    for (std::size_t i = 0; i < count; ++i) {
        const double abs_x = std::fabs(in[i]);
        // Dekker FMA split x^2 = x2_hi + x2_lo preserves tail accuracy up to |x| = 37.5.
        const double x_tail = (abs_x > 37.5) ? 37.5 : abs_x;
        const double x2_hi = x_tail * x_tail;
        exp_arg[i] = -0.5 * x2_hi;
        x2_lo_buf[i] = std::fma(x_tail, x_tail, -x2_hi);
    }

    if constexpr (FixedN) {
        fast_exp_strip<MaxN>(exp_arg, exp_hi_buf);
    } else {
        fast_exp_strip_n(exp_arg, exp_hi_buf, n);
    }

    unsigned any_tail = 0U;

    for (std::size_t i = 0; i < count; ++i) {
        const double xi = in[i];
        const double abs_x = std::fabs(xi);
        const double z = abs_x * kInvSqrt2;

        // NaN-preserving upper clamps (if z is NaN, > is false so NaN propagates).
        const double z1 = (z > 0.5) ? 0.5 : z;
        const double z2 = (z > 4.0) ? 4.0 : z;

        // Region 1: z <= 0.46875 -> erf(z) = z * P1(z^2) / Q1(z^2)
        const double y1 = z1 * z1;
        double num1 = std::fma(1.85777706184603153e-01, y1, 3.16112374387056560e+00);
        num1 = std::fma(num1, y1, 1.13864154151050156e+02);
        num1 = std::fma(num1, y1, 3.77485237685302021e+02);
        num1 = std::fma(num1, y1, 3.20937758913846947e+03);

        double den1 = y1 + 2.36012909523441209e+01;
        den1 = std::fma(den1, y1, 2.44024637934444173e+02);
        den1 = std::fma(den1, y1, 1.28261652607737228e+03);
        den1 = std::fma(den1, y1, 2.84423683343917062e+03);

        const double erf_z1 = z1 * (num1 / den1);
        const double half_erfc_r1 = std::fma(-0.5, erf_z1, 0.5);

        const double exp_neg_z2 = exp_hi_buf[i] * std::fma(-0.5, x2_lo_buf[i], 1.0);
        exp_buf[i] = exp_neg_z2;

        // Region 2: 0.46875 < z <= 4.0 -> exp(z^2) * erfc(z) = P2(z) / Q2(z)
        double num2 = std::fma(2.15311535474403846e-08, z2, 5.64188496988670089e-01);
        num2 = std::fma(num2, z2, 8.88314979438837594e+00);
        num2 = std::fma(num2, z2, 6.61191906371416295e+01);
        num2 = std::fma(num2, z2, 2.98635138197400131e+02);
        num2 = std::fma(num2, z2, 8.81952221241769090e+02);
        num2 = std::fma(num2, z2, 1.71204761263407058e+03);
        num2 = std::fma(num2, z2, 2.05107837782607147e+03);
        num2 = std::fma(num2, z2, 1.23033935479799725e+03);

        double den2 = z2 + 1.57449261107098347e+01;
        den2 = std::fma(den2, z2, 1.17693950891312499e+02);
        den2 = std::fma(den2, z2, 5.37181101862009858e+02);
        den2 = std::fma(den2, z2, 1.62138957456669019e+03);
        den2 = std::fma(den2, z2, 3.29079923573345963e+03);
        den2 = std::fma(den2, z2, 4.36261909014324716e+03);
        den2 = std::fma(den2, z2, 3.43936767414372164e+03);
        den2 = std::fma(den2, z2, 1.23033935480374942e+03);

        const double half_erfc_r2 = (0.5 * exp_neg_z2) * (num2 / den2);
        const double half_erfc = (z <= 0.46875) ? half_erfc_r1 : half_erfc_r2;

        // Use half_erfc directly for x < 0 to preserve left-tail relative accuracy.
        out_cdf[i] = (xi < 0.0) ? half_erfc : (1.0 - half_erfc);
        out_pdf[i] = kInvSqrt2Pi * exp_neg_z2;

        any_tail |= (z > 4.0) ? 1U : 0U;
    }

    if (any_tail != 0U) [[unlikely]] {
        // Region 3: z > 4.0 -> erfc(z) = (exp(-z^2) / z) * (1/sqrt(pi) - u * P3(u) / Q3(u))
        for (std::size_t i = 0; i < count; ++i) {
            const double xi = in[i];
            const double abs_x = std::fabs(xi);
            const double z = abs_x * kInvSqrt2;
            const double z3 = (z < 4.0) ? 4.0 : z;
            const double u = 1.0 / (z3 * z3);

            double num3 = std::fma(1.63153871373020978e-02, u, 3.05326634961232344e-01);
            num3 = std::fma(num3, u, 3.60344899949804439e-01);
            num3 = std::fma(num3, u, 1.25781726111229246e-01);
            num3 = std::fma(num3, u, 1.60837851487422766e-02);
            num3 = std::fma(num3, u, 6.58749161529837803e-04);

            double den3 = u + 2.56852019228982242e+00;
            den3 = std::fma(den3, u, 1.87295284992346047e+00);
            den3 = std::fma(den3, u, 5.27905102951428412e-01);
            den3 = std::fma(den3, u, 6.05183413124413191e-02);
            den3 = std::fma(den3, u, 2.33520497626869185e-03);

            const double asym = kInvSqrtPi - u * (num3 / den3);
            const double h3_raw = (0.5 * exp_buf[i] / z3) * asym;
            const bool extreme = (abs_x > 37.5);
            const double h3 = extreme ? 0.0 : h3_raw;
            const double cdf3 = (xi < 0.0) ? h3 : (1.0 - h3);

            const bool in_r3 = (z > 4.0);
            out_cdf[i] = in_r3 ? cdf3 : out_cdf[i];
            out_pdf[i] = extreme ? 0.0 : out_pdf[i];
        }
    }
}

template <std::size_t N>
inline void fast_norm_cdf_and_pdf_strip(const double* PRICER_RESTRICT in,
                                        double* PRICER_RESTRICT out_cdf,
                                        double* PRICER_RESTRICT out_pdf) noexcept {
    fast_norm_cdf_and_pdf_strip_impl<N, true>(in, out_cdf, out_pdf, N);
}

template <std::size_t N>
inline void fast_norm_cdf_strip(const double* PRICER_RESTRICT in,
                                double* PRICER_RESTRICT out_cdf) noexcept {
    alignas(64) double dummy_pdf[N];
    fast_norm_cdf_and_pdf_strip_impl<N, true>(in, out_cdf, dummy_pdf, N);
}

} // namespace pricer::kernels

#endif // PRICER_SRC_CORE_MATH_KERNELS_HPP

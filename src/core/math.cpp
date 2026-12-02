#include "pricer/core/math.hpp"
#include "core/math_kernels.hpp"

#include <cmath>
#include <cstddef>

namespace pricer {

double norm_cdf(double x) noexcept {
    constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

void exp_batch(const double* PRICER_RESTRICT in,
               double* PRICER_RESTRICT out,
               std::size_t n) noexcept {
    kernels::fast_exp_strip_n(in, out, n);
}

void log_batch(const double* PRICER_RESTRICT in,
               double* PRICER_RESTRICT out,
               std::size_t n) noexcept {
    kernels::fast_log_strip_n(in, out, n);
}

void sincos_batch(const double* PRICER_RESTRICT in,
                  double* PRICER_RESTRICT out_sin,
                  double* PRICER_RESTRICT out_cos,
                  std::size_t n) noexcept {
    kernels::fast_sincos_strip_n(in, out_sin, out_cos, n);
}

void norm_cdf_and_pdf_batch(const double* PRICER_RESTRICT in,
                            double* PRICER_RESTRICT out_cdf,
                            double* PRICER_RESTRICT out_pdf,
                            std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + kStrip <= n; i += kStrip) {
        kernels::fast_norm_cdf_and_pdf_strip<kStrip>(in + i, out_cdf + i, out_pdf + i);
    }
    if (i < n) {
        kernels::fast_norm_cdf_and_pdf_strip_impl<kStrip, false>(
            in + i, out_cdf + i, out_pdf + i, n - i);
    }
}

void norm_cdf_batch(const double* PRICER_RESTRICT in,
                    double* PRICER_RESTRICT out_cdf,
                    std::size_t n) noexcept {
    alignas(64) double dummy_pdf[kStrip];
    std::size_t i = 0;
    for (; i + kStrip <= n; i += kStrip) {
        kernels::fast_norm_cdf_and_pdf_strip<kStrip>(in + i, out_cdf + i, dummy_pdf);
    }
    if (i < n) {
        kernels::fast_norm_cdf_and_pdf_strip_impl<kStrip, false>(
            in + i, out_cdf + i, dummy_pdf, n - i);
    }
}

} // namespace pricer

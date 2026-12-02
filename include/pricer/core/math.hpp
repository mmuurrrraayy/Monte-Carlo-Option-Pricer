#ifndef PRICER_CORE_MATH_HPP
#define PRICER_CORE_MATH_HPP

#include "pricer/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace pricer {

[[nodiscard]] double norm_cdf(double x) noexcept;

void exp_batch(const double* PRICER_RESTRICT in,
               double* PRICER_RESTRICT out,
               std::size_t n) noexcept;

void log_batch(const double* PRICER_RESTRICT in,
               double* PRICER_RESTRICT out,
               std::size_t n) noexcept;

void sincos_batch(const double* PRICER_RESTRICT in,
                  double* PRICER_RESTRICT out_sin,
                  double* PRICER_RESTRICT out_cos,
                  std::size_t n) noexcept;

void norm_cdf_and_pdf_batch(const double* PRICER_RESTRICT in,
                            double* PRICER_RESTRICT out_cdf,
                            double* PRICER_RESTRICT out_pdf,
                            std::size_t n) noexcept;

void norm_cdf_batch(const double* PRICER_RESTRICT in,
                    double* PRICER_RESTRICT out_cdf,
                    std::size_t n) noexcept;

inline void exp_batch(std::span<const double> in, std::span<double> out) noexcept {
    exp_batch(in.data(), out.data(), (std::min)(in.size(), out.size()));
}

inline void log_batch(std::span<const double> in, std::span<double> out) noexcept {
    log_batch(in.data(), out.data(), (std::min)(in.size(), out.size()));
}

inline void sincos_batch(std::span<const double> in,
                         std::span<double> out_sin,
                         std::span<double> out_cos) noexcept {
    sincos_batch(in.data(), out_sin.data(), out_cos.data(),
                 (std::min)({in.size(), out_sin.size(), out_cos.size()}));
}

inline void norm_cdf_and_pdf_batch(std::span<const double> in,
                                   std::span<double> out_cdf,
                                   std::span<double> out_pdf) noexcept {
    norm_cdf_and_pdf_batch(in.data(), out_cdf.data(), out_pdf.data(),
                           (std::min)({in.size(), out_cdf.size(), out_pdf.size()}));
}

inline void norm_cdf_batch(std::span<const double> in, std::span<double> out_cdf) noexcept {
    norm_cdf_batch(in.data(), out_cdf.data(), (std::min)(in.size(), out_cdf.size()));
}

} // namespace pricer

#endif // PRICER_CORE_MATH_HPP

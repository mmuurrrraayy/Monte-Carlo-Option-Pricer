#ifndef PRICER_SRC_CORE_RNG_KERNELS_HPP
#define PRICER_SRC_CORE_RNG_KERNELS_HPP

#include "core/math_kernels.hpp"
#include "pricer/core/rng.hpp"
#include "pricer/core/types.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pricer::kernels {

inline void xoshiro_seed_arrays(std::uint64_t seed,
                                std::uint64_t chunk_id,
                                std::uint64_t* PRICER_RESTRICT s0,
                                std::uint64_t* PRICER_RESTRICT s1,
                                std::uint64_t* PRICER_RESTRICT s2,
                                std::uint64_t* PRICER_RESTRICT s3,
                                std::size_t width) noexcept {
    const std::uint64_t base = chunk_id * static_cast<std::uint64_t>(width);
    for (std::size_t i = 0; i < width; ++i) {
        const std::uint64_t lane_seed = seed ^ mix64(base + static_cast<std::uint64_t>(i));
        Xoshiro256PlusPlus lane(lane_seed);
        s0[i] = lane.s[0];
        s1[i] = lane.s[1];
        s2[i] = lane.s[2];
        s3[i] = lane.s[3];
    }
}

template <std::size_t Width = kStrip>
inline void xoshiro_next_u64_strip(std::uint64_t* PRICER_RESTRICT s0,
                                   std::uint64_t* PRICER_RESTRICT s1,
                                   std::uint64_t* PRICER_RESTRICT s2,
                                   std::uint64_t* PRICER_RESTRICT s3,
                                   std::uint64_t* PRICER_RESTRICT out) noexcept {
    for (std::size_t i = 0; i < Width; ++i) {
        const std::uint64_t a = s0[i];
        const std::uint64_t b = s1[i];
        const std::uint64_t c = s2[i];
        const std::uint64_t d = s3[i];

        out[i] = std::rotl(a + d, 23) + a;

        const std::uint64_t t = b << 17;
        const std::uint64_t c1 = c ^ a;
        const std::uint64_t d1 = d ^ b;
        const std::uint64_t b1 = b ^ c1;
        const std::uint64_t a1 = a ^ d1;
        const std::uint64_t c2 = c1 ^ t;
        const std::uint64_t d2 = std::rotl(d1, 45);

        s0[i] = a1;
        s1[i] = b1;
        s2[i] = c2;
        s3[i] = d2;
    }
}

template <std::size_t Width = kStrip>
inline void xoshiro_next_uniform_strip(std::uint64_t* PRICER_RESTRICT s0,
                                       std::uint64_t* PRICER_RESTRICT s1,
                                       std::uint64_t* PRICER_RESTRICT s2,
                                       std::uint64_t* PRICER_RESTRICT s3,
                                       double* PRICER_RESTRICT out) noexcept {
    constexpr double kOffset = 1.0 - 0x1.0p-53;
    for (std::size_t i = 0; i < Width; ++i) {
        const std::uint64_t a = s0[i];
        const std::uint64_t b = s1[i];
        const std::uint64_t c = s2[i];
        const std::uint64_t d = s3[i];

        const std::uint64_t res = std::rotl(a + d, 23) + a;

        const std::uint64_t t = b << 17;
        const std::uint64_t c1 = c ^ a;
        const std::uint64_t d1 = d ^ b;
        const std::uint64_t b1 = b ^ c1;
        const std::uint64_t a1 = a ^ d1;
        const std::uint64_t c2 = c1 ^ t;
        const std::uint64_t d2 = std::rotl(d1, 45);

        s0[i] = a1;
        s1[i] = b1;
        s2[i] = c2;
        s3[i] = d2;

        const std::uint64_t mant = (res >> 12) | 0x3FF0000000000000ULL;
        out[i] = std::bit_cast<double>(mant) - kOffset;
    }
}

template <std::size_t Width = kStrip>
inline void box_muller_strip(const double* PRICER_RESTRICT u1,
                             const double* PRICER_RESTRICT u2,
                             double* PRICER_RESTRICT z0,
                             double* PRICER_RESTRICT z1) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    alignas(64) double r[Width];
    alignas(64) double theta[Width];

    fast_log_strip<Width>(u1, z0);
    for (std::size_t i = 0; i < Width; ++i) {
        r[i] = std::sqrt(-2.0 * z0[i]);
        theta[i] = kTwoPi * u2[i];
    }
    fast_sincos_strip<Width>(theta, z1, z0);
    for (std::size_t i = 0; i < Width; ++i) {
        z0[i] *= r[i];
        z1[i] *= r[i];
    }
}

template <std::size_t Width = kStrip>
struct alignas(64) XoshiroStrip {
    alignas(64) std::uint64_t s0[Width]{};
    alignas(64) std::uint64_t s1[Width]{};
    alignas(64) std::uint64_t s2[Width]{};
    alignas(64) std::uint64_t s3[Width]{};

    [[nodiscard]] static XoshiroStrip from_chunk(std::uint64_t seed,
                                                 std::uint64_t chunk_id) noexcept {
        XoshiroStrip rng;
        xoshiro_seed_arrays(seed, chunk_id, rng.s0, rng.s1, rng.s2, rng.s3, Width);
        return rng;
    }

    void next_u64(std::uint64_t* PRICER_RESTRICT out) noexcept {
        xoshiro_next_u64_strip<Width>(s0, s1, s2, s3, out);
    }

    void next_uniform_open01(double* PRICER_RESTRICT out) noexcept {
        xoshiro_next_uniform_strip<Width>(s0, s1, s2, s3, out);
    }

    void next_normals_pair(double* PRICER_RESTRICT z0,
                           double* PRICER_RESTRICT z1) noexcept {
        alignas(64) double u1[Width];
        alignas(64) double u2[Width];
        xoshiro_next_uniform_strip<Width>(s0, s1, s2, s3, u1);
        xoshiro_next_uniform_strip<Width>(s0, s1, s2, s3, u2);
        box_muller_strip<Width>(u1, u2, z0, z1);
    }
};

} // namespace pricer::kernels

#endif // PRICER_SRC_CORE_RNG_KERNELS_HPP

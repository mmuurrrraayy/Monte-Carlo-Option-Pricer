#include "pricer/core/rng.hpp"
#include "core/rng_kernels.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pricer {

namespace {

void jump_impl(Xoshiro256PlusPlus& rng, const std::array<std::uint64_t, 4>& poly) noexcept {
    std::uint64_t s0 = 0;
    std::uint64_t s1 = 0;
    std::uint64_t s2 = 0;
    std::uint64_t s3 = 0;
    for (std::uint64_t word : poly) {
        for (int b = 0; b < 64; ++b) {
            if ((word & (1ULL << b)) != 0ULL) {
                s0 ^= rng.s[0];
                s1 ^= rng.s[1];
                s2 ^= rng.s[2];
                s3 ^= rng.s[3];
            }
            (void)rng.next();
        }
    }
    rng.s[0] = s0;
    rng.s[1] = s1;
    rng.s[2] = s2;
    rng.s[3] = s3;
}

} // namespace

void Xoshiro256PlusPlus::jump() noexcept {
    static constexpr std::array<std::uint64_t, 4> kJump = {
        0x180ec6d33cfd0abaULL,
        0xd5a61266f0c9392cULL,
        0xa9582618e03fc9aaULL,
        0x39abdc4529b1661cULL,
    };
    jump_impl(*this, kJump);
}

void Xoshiro256PlusPlus::long_jump() noexcept {
    static constexpr std::array<std::uint64_t, 4> kLongJump = {
        0x76e15d3efefdcbbfULL,
        0xc5004e441c522fb3ULL,
        0x77710069854ee241ULL,
        0x39109bb02acbe635ULL,
    };
    jump_impl(*this, kLongJump);
}

ChunkRng ChunkRng::from_chunk(std::uint64_t seed, std::uint64_t chunk_id) noexcept {
    ChunkRng rng;
    kernels::xoshiro_seed_arrays(seed, chunk_id, rng.s0_, rng.s1_, rng.s2_, rng.s3_, kLanes);
    return rng;
}

void ChunkRng::next_u64(std::uint64_t* PRICER_RESTRICT out64) noexcept {
    kernels::xoshiro_next_u64_strip<kLanes>(s0_, s1_, s2_, s3_, out64);
}

void ChunkRng::next_uniform_open01(double* PRICER_RESTRICT out64) noexcept {
    kernels::xoshiro_next_uniform_strip<kLanes>(s0_, s1_, s2_, s3_, out64);
}

void ChunkRng::next_normals_pair(double* PRICER_RESTRICT z0_64,
                                 double* PRICER_RESTRICT z1_64) noexcept {
    alignas(64) double u1[kLanes];
    alignas(64) double u2[kLanes];
    kernels::xoshiro_next_uniform_strip<kLanes>(s0_, s1_, s2_, s3_, u1);
    kernels::xoshiro_next_uniform_strip<kLanes>(s0_, s1_, s2_, s3_, u2);
    kernels::box_muller_strip<kLanes>(u1, u2, z0_64, z1_64);
}

void ChunkRng::bits_to_open01_batch(const std::uint64_t* PRICER_RESTRICT bits,
                                    double* PRICER_RESTRICT out,
                                    std::size_t n) noexcept {
    constexpr double kOffset = 1.0 - 0x1.0p-53;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t mant = (bits[i] >> 12) | 0x3FF0000000000000ULL;
        out[i] = std::bit_cast<double>(mant) - kOffset;
    }
}

void ChunkRng::box_muller_from_uniforms(const double* PRICER_RESTRICT u1,
                                        const double* PRICER_RESTRICT u2,
                                        double* PRICER_RESTRICT z0,
                                        double* PRICER_RESTRICT z1,
                                        std::size_t n) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    std::size_t i = 0;
    for (; i + kStrip <= n; i += kStrip) {
        kernels::box_muller_strip<kStrip>(u1 + i, u2 + i, z0 + i, z1 + i);
    }
    if (i < n) {
        const std::size_t rem = n - i;
        alignas(64) double r[kStrip];
        alignas(64) double theta[kStrip];
        kernels::fast_log_strip_n(u1 + i, z0 + i, rem);
        for (std::size_t j = 0; j < rem; ++j) {
            r[j] = std::sqrt(-2.0 * z0[i + j]);
            theta[j] = kTwoPi * u2[i + j];
        }
        kernels::fast_sincos_strip_n(theta, z1 + i, z0 + i, rem);
        for (std::size_t j = 0; j < rem; ++j) {
            z0[i + j] *= r[j];
            z1[i + j] *= r[j];
        }
    }
}

} // namespace pricer

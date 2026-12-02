#ifndef PRICER_CORE_RNG_HPP
#define PRICER_CORE_RNG_HPP

#include "pricer/core/types.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace pricer {

[[nodiscard]] constexpr std::uint64_t mix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct SplitMix64 {
    std::uint64_t state = 0;

    constexpr explicit SplitMix64(std::uint64_t seed) noexcept : state(seed) {}

    [[nodiscard]] constexpr std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

class Xoshiro256PlusPlus {
public:
    std::array<std::uint64_t, 4> s{};

    constexpr Xoshiro256PlusPlus() noexcept : Xoshiro256PlusPlus(42ULL) {}

    constexpr explicit Xoshiro256PlusPlus(std::uint64_t seed) noexcept {
        SplitMix64 sm(seed);
        s[0] = sm.next();
        s[1] = sm.next();
        s[2] = sm.next();
        s[3] = sm.next();
    }

    constexpr explicit Xoshiro256PlusPlus(std::array<std::uint64_t, 4> state) noexcept
        : s(state) {}

    [[nodiscard]] constexpr std::uint64_t next() noexcept {
        const std::uint64_t result = std::rotl(s[0] + s[3], 23) + s[0];
        const std::uint64_t t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];

        s[2] ^= t;
        s[3] = std::rotl(s[3], 45);
        return result;
    }

    // Advances state by 2^128 steps.
    void jump() noexcept;

    // Advances state by 2^192 steps.
    void long_jump() noexcept;

    // Maps 52 top bits to (k + 0.5) * 2^-52 in [2^-53, 1 - 2^-53].
    [[nodiscard]] static constexpr double bits_to_open01(std::uint64_t bits) noexcept {
        const std::uint64_t mant = (bits >> 12) | 0x3FF0000000000000ULL;
        return std::bit_cast<double>(mant) - (1.0 - 0x1.0p-53);
    }

    [[nodiscard]] constexpr double next_uniform_open01() noexcept {
        return bits_to_open01(next());
    }
};

// 64-lane SoA Xoshiro256++ stream + Box-Muller, deterministic per (seed, chunk_id).
class alignas(64) ChunkRng {
public:
    static constexpr std::size_t kLanes = kStrip;

    ChunkRng() noexcept = default;

    [[nodiscard]] static ChunkRng from_chunk(std::uint64_t seed,
                                             std::uint64_t chunk_id) noexcept;

    void next_u64(std::uint64_t* PRICER_RESTRICT out64) noexcept;
    void next_uniform_open01(double* PRICER_RESTRICT out64) noexcept;
    void next_normals_pair(double* PRICER_RESTRICT z0_64,
                           double* PRICER_RESTRICT z1_64) noexcept;

    static void bits_to_open01_batch(const std::uint64_t* PRICER_RESTRICT bits,
                                     double* PRICER_RESTRICT out,
                                     std::size_t n) noexcept;

    static void box_muller_from_uniforms(const double* PRICER_RESTRICT u1,
                                         const double* PRICER_RESTRICT u2,
                                         double* PRICER_RESTRICT z0,
                                         double* PRICER_RESTRICT z1,
                                         std::size_t n) noexcept;

private:
    alignas(64) std::uint64_t s0_[kLanes]{};
    alignas(64) std::uint64_t s1_[kLanes]{};
    alignas(64) std::uint64_t s2_[kLanes]{};
    alignas(64) std::uint64_t s3_[kLanes]{};
};

} // namespace pricer

#endif // PRICER_CORE_RNG_HPP

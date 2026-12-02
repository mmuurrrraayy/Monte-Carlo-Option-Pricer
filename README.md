# Monte Carlo Option Pricer

[![CI](https://github.com/mmuurrrraayy/Monte-Carlo-Option-Pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/mmuurrrraayy/Monte-Carlo-Option-Pricer/actions/workflows/ci.yml)

A compiled C++23 static library (`libpricer`) for **European option pricing and
all five Greeks under geometric Brownian motion (GBM)**, built around
**ISA-agnostic, L1 strip-mined SoA auto-vectorization** (standard ISO C++23,
zero platform-specific SIMD intrinsics), antithetic variance reduction, a
persistent physical-core-pinned thread pool with **exact 0-ULP bitwise
thread-count invariance**, a closed-form Black–Scholes + forward-mode AD
verification oracle, and a fail-loud **Clang ThinLTO + PGO** build pipeline.

Every number in this README is measured on this repository by `bench_pricer` on
an **AMD Ryzen 5 5600X** (6 physical cores / 12 threads, `clang++ 22.1.8` Release
with ThinLTO/IPO + PGO), compared directly against the original C++17 `mcpricer`
baseline (`755f55e`) on the exact same machine. See
[`bench/REPORT.md`](bench/REPORT.md) for full methodology and raw tables.

## Results (Ryzen 5 5600X, `clang++ 22.1.8` ThinLTO + PGO)

Unless stated otherwise: European call, `S0 = K = 100`, `r = 0.05`, `q = 0.0`,
`sigma = 0.20`, `T = 1.0`, closed-form price **10.4505835722**.

### Like-for-like 252-step European GBM: C++17 (`755f55e`) vs. C++23 `libpricer`

Both implementations were measured on the **same AMD Ryzen 5 5600X** (`p50`):

| Workload (252 steps) | Paths | Thr | C++17 Baseline (`755f55e`) | C++23 `libpricer` | Speedup vs. C++17 |
|---|---:|---:|---:|---:|---:|
| GBM Plain | 100,000 | 1T | `3,001.6 ms` | **`45.93 ms`** | **65.4x** |
| GBM Plain | 100,000 | 6T | `632.7 ms` | **`7.98 ms`** | **79.3x** |
| GBM Plain | 250,000 | 1T | `7,693.5 ms` | **`115.41 ms`** | **66.7x** |
| GBM Plain | 250,000 | 6T | `1,495.6 ms` | **`19.53 ms`** | **76.6x** |
| GBM Antithetic | 100,000 | 1T | `1,858.3 ms` | **`23.71 ms`** | **78.4x** |
| GBM Antithetic | 100,000 | 6T | `404.9 ms` | **`4.29 ms`** | **94.3x** |
| GBM Antithetic | 250,000 | 1T | `4,613.4 ms` | **`61.20 ms`** | **75.4x** |
| GBM Antithetic | 250,000 | 6T | `878.1 ms` | **`10.47 ms`** | **83.9x** |
| GBM 5-Greeks + Theta | 100,000 | 1T | `7,227.9 ms` | **`61.60 ms`** | **117.3x** |
| GBM 5-Greeks + Theta | 100,000 | 6T | `1,402.6 ms` | **`10.07 ms`** | **139.2x** |
| GBM 5-Greeks + Theta | 250,000 | 1T | `16,957.7 ms` | **`145.44 ms`** | **116.6x** |
| GBM 5-Greeks + Theta | 250,000 | 6T | `2,937.6 ms` | **`25.23 ms`** | **116.5x** |

Compared to the original C++17 `mcpricer` baseline on this same CPU, `libpricer`
delivers **65–94x** like-for-like 252-step GBM speedups and **116–139x**
252-step 5-Greeks speedups.

### Exact 1-step & 1M-path European GBM (`p50`)

Because European payoffs depend only on terminal `S_T`, `libpricer` defaults to
exact 1-step terminal GBM sampling (`--force-multi-step` selects `M`-step
log-space paths):

| Workload | Paths | 1T `p50` (ms) | 6T `p50` (ms) | 6T Throughput |
|---|---:|---:|---:|---:|
| **1-step** GBM Plain | 1,000,000 | `3.04` | `0.59` | `1,692.1 M paths/s` |
| **1-step** GBM Plain | 10,000,000 | `30.92` | `5.23` | **`1,913.9 M paths/s`** |
| **1-step** GBM Antithetic | 1,000,000 | `1.59` | `0.31` | **`3,257.3 M paths/s`** |
| **1-step** GBM Antithetic | 10,000,000 | `16.32` | `3.32` | `3,012.8 M paths/s` |
| **1-step** GBM 5-Greeks + Theta | 1,000,000 | `12.91` | `2.25` | `444.7 M paths/s` |
| **252-step** GBM Plain | 1,000,000 | `471.84` | `75.11` | `13.31 M paths/s` |
| **252-step** GBM Antithetic | 1,000,000 | `244.17` | `39.01` | `25.64 M paths/s` |

### Multi-core scaling & exact 0-ULP bitwise reproducibility

Round-robin sweep at `N = 1,000,000` paths × `252` steps (1 warm-up + 5 rounds,
pinned 6-core `ThreadPool`):

| Threads | `p50 (ms)` | Speedup `T1/Tp` | Efficiency | Price | Bitwise identical vs. 1T |
|---:|---:|---:|---:|---:|---|
| 1 | `474.33` | `1.00x` | `1.000` | `10.472211882150` | **YES** |
| 2 | `224.20` | `2.12x` | `1.058` | `10.472211882150` | **YES** |
| 4 | `115.70` | `4.10x` | `1.025` | `10.472211882150` | **YES** |
| 6 | `78.51` | **`6.04x`** | `1.007` | `10.472211882150` | **YES** |

Both `price` and `std_error` are **bitwise identical** across 1, 2, 4, and 6
threads (0 ULP difference), and also bitwise identical between No-PGO and
PGO+IPO builds.

### Equal-work antithetic variates (`250,000` pairs = `500,000` paths, 6T)

| Strike | Moneyness | `var_ratio` (1-step) | Implied `rho` | Time ratio (1-step / 252-step) | Efficiency (1-step / 252-step) |
|---|---|---:|---:|---:|---:|
| 60 | deep ITM | `24.13` | `-0.959` | `0.56` / `0.53` | **43.2x** / **45.1x** |
| 80 | ITM | `8.73` | `-0.885` | `0.55` / `0.56` | **15.8x** / **15.5x** |
| 100 | ATM | `2.01` | `-0.503` | `0.56` / `0.48` | **3.61x** / **4.13x** |
| 120 | OTM | `1.17` | `-0.148` | `0.51` / `0.49` | **2.30x** / **2.37x** |
| 140 | deep OTM | `1.06` | `-0.054` | `0.55` / `0.52` | **1.93x** / **2.00x** |

### Convergence & `N^-0.5` empirical standard error

64 independent replications per `N` (1-step exact European GBM, closed-form
**10.4505835722**):

| N | Mean MC price | Bias vs. BS | Observed SE (64 reps) | Engine SE |
|---:|---:|---:|---:|---:|
| 1,000 | `10.4933555` | `+0.0427719` | `0.4958024` | `0.4781687` |
| 10,000 | `10.4419657` | `-0.0086179` | `0.1576602` | `0.1483904` |
| 100,000 | `10.4573982` | `+0.0068146` | `0.0513087` | `0.0466424` |
| 1,000,000 | `10.4505097` | `-0.0000739` | `0.0130068` | `0.0147296` |

OLS fit of `log(SE)` on `log(N)`: slope **-0.5231** (theory `-0.5000`),
`R^2 = 0.9977`.

## Quick start

```bash
cmake --preset release
cmake --build --preset release
./build-release/price --s0 100 --k 100 --r 0.05 --sigma 0.2 --T 1 --paths 1000000 --greeks
```

```text
call  gbm  european  S0 100  K 100  r 0.05  q 0  sigma 0.2  T 1
paths 1000000  steps/path 1 (exact)  threads 6  seed 42

price      10.44986552
std_error  0.01471470
95% CI     [10.42102525, 10.47870580]

black_scholes 10.45058357   diff -0.00071805   (-0.05 se)

greek           value     std_error  black_scholes    err_se
delta      0.63735455    0.00057622     0.63683065      0.91
gamma      0.01874897    0.00003785     0.01876202     -0.34
vega      37.49794347    0.07569891    37.52403469     -0.34
theta     -6.41407421    0.00886370    -6.41402755     -0.01
rho       53.28558941    0.04721578    53.23248155      1.12
```

Other CLI modes:

```bash
# Antithetic variance reduction with all 5 Greeks
./build-release/price --s0 100 --k 100 --r 0.05 --sigma 0.2 --T 1 --paths 1000000 --antithetic --greeks

# Put option with continuous dividend yield
./build-release/price --type put --s0 100 --k 105 --r 0.05 --q 0.02 --sigma 0.25 --T 1 --paths 500000 --antithetic --greeks

# Forced 252-step log-space Euler simulation with 5 Greeks
./build-release/price --s0 100 --k 100 --r 0.05 --sigma 0.2 --T 1 --paths 100000 --steps 252 --force-multi-step --greeks
```

`price --help` lists all options (including `--theta-h`, `--no-reference`,
`--seed`, and `--threads`).

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Public Headers (include/pricer/) — POD Specs, Value Types & Declarations Only          │
│ ┌──────────────────────────────────────┐  ┌──────────────────────────────────────────┐ │
│ │ core/types.hpp                       │  │ engines/monte_carlo.hpp                  │ │
│ │ MarketParams, EuropeanSpec,          │  │ MCWorkspace, SimConfig, GreeksConfig,    │ │
│ │ PricingResult, MCGreeksResult,       │  │ price_gbm, price_gbm_greeks              │ │
│ │ ValidationError -> std::expected     │  └────────────────────┬─────────────────────┘ │
│ └──────────────────┬───────────────────┘                       │                       │
│ ┌──────────────────┴───────────────────┐  ┌────────────────────┴─────────────────────┐ │
│ │ core/{dual,math,rng,stats}.hpp       │  │ engines/{black_scholes,thread_pool}.hpp  │ │
│ │ Scalar Dual/Jet, strip math/RNG API, │  │ Closed-form BS price/5G + AD oracle,     │ │
│ │ WorkerAccum / ChunkAccum             │  │ ThreadPool (zero OS headers exposed)     │ │
│ └──────────────────┬───────────────────┘  └────────────────────┬─────────────────────┘ │
└────────────────────┼───────────────────────────────────────────┼───────────────────────┘
                     v                                           v
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Compiled Static Library: libpricer (src/) — -fno-exceptions -fno-rtti + ThinLTO + PGO  │
│ ┌──────────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────┐ │
│ │ src/engines/monte_carlo.cpp  │ │ src/engines/mc_gbm.cpp    │ │ src/engines/        │ │
│ │ Validation & chunk dispatch  │ │ L1 strip-mined GBM        │ │ black_scholes.cpp   │ │
│ │ (price_gbm / price_gbm_greeks│ │ exact 1-step & multi-step │ │ Closed-form BS      │ │
│ │  -> std::expected)           │ │ PW Delta/Vega/Rho,        │ │ reference oracle    │ │
│ └──────────────┬───────────────┘ │ PW-LR Gamma, CRN Theta    │ └─────────────────────┘ │
│                │                 └─────────────┬─────────────┘                         │
│                v                               v                                       │
│ ┌──────────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────┐ │
│ │ src/engines/thread_pool.cpp  │ │ src/core/math_kernels.hpp │ │ src/core/           │ │
│ │ Win32 / Linux physical-core  │ │ + src/core/math.cpp       │ │ rng_kernels.hpp     │ │
│ │ pinning & CallerAffinityGuard│ │ Strip-level std::fma +    │ │ + src/core/rng.cpp  │ │
│ │                              │ │ std::bit_cast Remez/Cody  │ │ XoshiroStrip<64> +  │ │
│ │ src/core/stats.cpp           │ │ (zero float<->int casts)  │ │ Box-Muller strips   │ │
│ │ 8-lane ChunkAccum & Chan     │ │                           │ │                     │ │
│ └──────────────────────────────┘ └───────────────────────────┘ └─────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Compiled static library (`libpricer`) with zero-exception / zero-RTTI core**:
  Compiled with `-fno-exceptions -fno-rtti` and verified by `test_no_exceptions`
  linking the shipped `libpricer.a`. Public headers contain no OS headers, no
  SIMD headers, and no engine bodies; all parameters are validated once at the
  API boundary via `std::expected<T, ValidationError>`.
- **L1 strip-mined auto-vectorization (`kStrip = 64`, pure ISO C++23)**:
  All transcendental math (`fast_exp_strip`, `fast_exp_scaled_strip`,
  `fast_log_strip`, `fast_sincos_strip`, Cody 3-region
  `fast_norm_cdf_and_pdf_strip`), 64-lane `XoshiroStrip<64>` RNG, and GBM Monte
  Carlo loops are written in pure ISO C++23 (`std::fma`, `std::bit_cast`,
  `std::rotl`) with zero platform-specific SIMD intrinsics, zero
  `double <-> int64_t` casts, and zero per-element math helper calls inside
  loops. Under `-march=native`, Clang auto-vectorizes every hot kernel cleanly
  to packed AVX2+FMA (or AVX-512 / NEON on other hosts) with strict IEEE-754
  `NaN` propagation (`-ffp-contract=off`, no `-ffast-math`).
- **European GBM pricing & all five Greeks with standard errors**:
  - Exact 1-step terminal sampling (default) and optional forced multi-step
    log-space GBM (`--force-multi-step --steps M`), with standard or antithetic
    variates (`SamplingMode::Antithetic`) and continuous dividend yield `q`.
  - Single-pass SoA estimators: **pathwise** `Delta`, `Vega`, and `Rho`;
    **mixed pathwise / likelihood-ratio** `Gamma`; and **common-random-numbers
    central difference** `Theta`, each reported with its own standard error.
  - Scalar closed-form Black–Scholes (`black_scholes_price`,
    `black_scholes_greeks`) cross-checked against forward-mode automatic
    differentiation (`Dual<double>` and `Jet<double, 3>` in `core/dual.hpp`).
- **Persistent `ThreadPool` & exact cross-thread determinism**: pre-spawned
  `std::jthread` workers pinned to distinct physical cores (restoring caller
  affinity via RAII), fixed `4096`-path (`2048`-pair) chunk-keyed seeding
  (`seed ^ mix64(chunk_id * 64 + lane)`), exact partial-chunk tail masking at
  `ChunkAccum` ingestion (`result.paths == requested` for all valid path counts),
  cache-line-isolated chunk slots (`MCWorkspace`), and deterministic chunk-ordered
  Chan merging. Every chunk draws the exact same variates at any thread count.

## Repository layout

```text
include/pricer/
├── pricer.hpp                   Umbrella public header
├── core/
│   ├── types.hpp                MarketParams, EuropeanSpec, PricingResult, MCGreeksResult, ValidationError
│   ├── dual.hpp                 Scalar Dual<T> and Jet<T, N> forward-mode AD
│   ├── math.hpp                 Batch transcendental & norm_cdf declarations
│   ├── rng.hpp                  mix64, SplitMix64, Xoshiro256PlusPlus, ChunkRng
│   └── stats.hpp                WorkerAccum, ChunkAccum, Chan merge & reduction
└── engines/
    ├── black_scholes.hpp        Scalar Black-Scholes price, 5 Greeks & AD oracle
    ├── monte_carlo.hpp          MCWorkspace, SimConfig, GreeksConfig, price_gbm, price_gbm_greeks
    └── thread_pool.hpp          Persistent physical-core-pinned ThreadPool
src/
├── core/                        types.cpp, math_kernels.hpp, math.cpp, rng_kernels.hpp, rng.cpp, stats.cpp
├── engines/                     thread_pool.cpp, black_scholes.cpp, mc_common.hpp, mc_gbm.cpp, monte_carlo.cpp
└── pgo/                         pgo_train.cpp (held-out PGO training workload)
cmake/                           merge_pgo.cmake
apps/                            price.cpp
tests/                           check.h, test_pricer.cpp, test_no_exceptions.cpp
bench/                           bench_pricer.cpp, REPORT.md
CMakeLists.txt                   Clang-only static library, ThinLTO/IPO & fail-loud PGO
CMakePresets.json                release, pgo-generate, pgo-merge, pgo-use, vec-report, debug-asan
```

## Build, PGO, test & CI

Requires CMake >= 3.25, Ninja, and **Clang 19+** with the LLVM toolchain
(`llvm-ar`, `llvm-ranlib`, `llvm-profdata`, `lld`, and `compiler-rt`).

- **MSYS2 MinGW64 (Windows):**
  ```bash
  pacman -S --needed mingw-w64-x86_64-clang mingw-w64-x86_64-llvm mingw-w64-x86_64-lld mingw-w64-x86_64-compiler-rt mingw-w64-x86_64-ninja
  ```
- **Ubuntu / Debian:**
  ```bash
  sudo apt-get install -y clang-19 llvm-19 lld-19 libstdc++-14-dev ninja-build
  ```

### Standard Release & Verification

```bash
# Release build (Clang + -march=native + static-lib ThinLTO/IPO) & tests
cmake --preset release
cmake --build --preset release
ctest --preset release   # pricer_tests, test_no_exceptions, price_smoke

# Auto-vectorization report (-Rpass=loop-vectorize)
cmake --preset vec-report
cmake --build --preset vec-report --target pricer

# Debug + ASan/UBSan
cmake --preset debug-asan
cmake --build --preset debug-asan
ctest --preset debug-asan

# Run benchmark suite (full or targeted section: euro|scaling|anti|converge)
./build-release/bench_pricer
./build-release/bench_pricer --section scaling
```

### 3-Stage Fail-Loud Clang PGO + ThinLTO/IPO Workflow

PGO is scoped to `libpricer` (`PRIVATE` compile flags) and enforced with
`-Werror=profile-instr-unprofiled` in Stage 3 so missing or stale profiles
cannot fail silently:

```bash
# Stage 1: Configure & build instrumented libpricer + pgo_train
cmake --preset pgo-generate
cmake --build --preset pgo-generate

# Stage 2: Collect held-out profile data & merge .profraw -> merged.profdata
./build-pgo-gen/pgo_train
cmake --build --preset pgo-merge

# Stage 3: Configure, build PGO+IPO binaries & test
cmake --preset pgo-use
cmake --build --preset pgo-use
ctest --preset pgo-use
./build-pgo-use/bench_pricer
```

Optional CMake flags: `-DPRICER_PORTABLE=ON` (omit `-march=native`),
`-DPRICER_USE_CXX26=ON`, `-DPRICER_USE_GOOGLE_BENCHMARK=ON`.

CI (`.github/workflows/ci.yml`) runs every push and PR across:
- `ubuntu-clang19-release`: Clang 19 Release + ThinLTO/IPO + `ctest` + vectorization / `llvm-objdump` sanity check (`math.cpp`, `rng.cpp`, `mc_gbm.cpp`)
- `ubuntu-clang19-pgo`: Full 3-stage Clang 19 PGO (`pgo-generate` → `pgo_train` → `pgo_merge` → `pgo-use` with `-Werror=profile-instr-unprofiled` → `ctest`)
- `ubuntu-clang19-asan`: Clang 19 Debug + ASan/UBSan (`PRICER_FAST_TESTS=ON`)

### Testing methodology

Statistical checks in `tests/test_pricer.cpp` (146 checks across 8 suites) use
standard-error-normalized `within_se` assertions (`|mc - ref| <= 4 * se`) with
explicit `NaN` rejection (`tests/check.h`), so tolerances scale cleanly at any
sample size:
- Parameter validation (`std::expected` error codes for invalid spot, strike, vol, maturity, path count, step count, and `NaN`/`Inf` inputs; allows `r < 0`, `q != 0`, `sigma = 0`)
- Strip-mined math kernels (`exp`, `log`, `sincos`, `norm_cdf`/`norm_pdf`) across 100k points against `std::cmath` (`< 1e-15` rel/abs; left-tail `norm_cdf < 1e-13` rel) plus strict `NaN` propagation
- 64-lane `ChunkRng` bit-for-bit scalar `Xoshiro256PlusPlus` parity, `jump()`/`long_jump()` vectors, 4-sigma Box–Muller moments, 20-bin Pearson chi-squared, and extreme tails
- Scalar `Dual<double>` and `Jet<double, 3>` AD verification against 4th-order finite differences and closed-form Black–Scholes put-call, Delta, Gamma, Vega, Theta, and Rho parities (`N = 1,024` randomized contracts with `q > 0` and `r < 0`)
- Exact partial-chunk tail masking (`paths = 2, 7, 13, 131, 4099` standard & antithetic, price & Greeks), Chan parallel variance accuracy, antithetic variance-reduction monotonicity across strikes, 1-step & multi-step 5-Greeks parity against closed-form Black–Scholes, Theta bump-size stability, and empirical `1/sqrt(N)` SE scaling (`slope ≈ -0.50`, `R^2 > 0.98`)
- Persistent `ThreadPool` caller-affinity preservation and exact 0-ULP bitwise thread-count invariance across `1, 2, 4, 6` threads for 1-step & multi-step standard, antithetic, and 5-Greeks runs
- Dedicated `-fno-exceptions -fno-rtti` linkage test (`tests/test_no_exceptions.cpp`) against the shipped `libpricer.a`

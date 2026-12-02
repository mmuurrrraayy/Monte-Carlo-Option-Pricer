# Monte Carlo Option Pricer

[![CI](https://github.com/mmuurrrraayy/Monte-Carlo-Option-Pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/mmuurrrraayy/Monte-Carlo-Option-Pricer/actions/workflows/ci.yml)

A compiled C++23 static library (`libpricer`) for Monte Carlo and Black–Scholes
option pricing built around **ISA-agnostic, L1 strip-mined SoA auto-vectorization**
(zero hand-written SIMD intrinsics, zero `PRICER_FORCE_INLINE`), a capability-typed
free-function API, path-dependent exotics, Heston stochastic volatility, forward-mode
automatic differentiation, a batched Black–Scholes / Implied Volatility solver,
a persistent physical-core-pinned thread pool with exact 0-ULP bitwise thread-count
invariance, and a fail-loud **Clang ThinLTO + PGO** build pipeline.

Every number in this README is measured on this repository by `bench_pricer` on
an **AMD Ryzen 5 5600X** (6 physical cores / 12 threads, `clang++ 22.1.8` Release
with ThinLTO/IPO + held-out PGO), compared directly against both the prior
hand-written AVX2 header-only baseline (`g++ 16.2.0`) and the retired C++17
`mcpricer` baseline (`755f55e`) on the exact same machine. See
[`bench/REPORT.md`](bench/REPORT.md) for the full methodology and raw tables.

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
# Heston stochastic volatility (Broadie-Kaya Case I) with antithetic variates & sensitivities
./build-release/price --model heston --s0 100 --k 100 --r 0.0319 --v0 0.010201 --kappa 6.21 \
                      --heston-theta 0.019 --xi 0.61 --rho -0.7 --T 1 --paths 100000 --steps 252 \
                      --antithetic --greeks

# Path-dependent exotics (Geometric/Arithmetic Asian, Barrier, Fixed/Floating Lookback)
./build-release/price --payoff barrier --barrier 130 --paths 100000 --steps 252 --greeks
./build-release/price --payoff asian-arith --paths 100000 --steps 252 --antithetic
./build-release/price --payoff lookback --lookback-style floating --paths 100000 --steps 252

# Batched SoA Black-Scholes chain + Implied Volatility solver
./build-release/price --chain 1024 --greeks --iv
./build-release/price --iv 10.450583572185565
```

`price --help` lists all options (including continuous dividend yield `--q`,
`--force-multi-step`, `--no-reference`, `--seed`, and `--threads`).

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Public Headers (include/pricer/) — POD Specs, Value Types & Declarations Only          │
│ ┌──────────────────────────────────────┐  ┌──────────────────────────────────────────┐ │
│ │ core/types.hpp                       │  │ engines/monte_carlo.hpp                  │ │
│ │ MarketParams, HestonParams,          │  │ MCWorkspace, SimConfig, GreeksConfig,    │ │
│ │ PayoffSpec, SmoothPayoffSpec,        │  │ price_gbm, price_heston,                 │ │
│ │ Result structs -> std::expected      │  │ price_gbm_greeks, price_barrier_greeks,  │ │
│ └──────────────────┬───────────────────┘  │ price_heston_greeks                      │ │
│                    │                      └────────────────────┬─────────────────────┘ │
│ ┌──────────────────┴───────────────────┐  ┌────────────────────┴─────────────────────┐ │
│ │ core/{dual,math,rng,stats}.hpp       │  │ engines/{black_scholes,thread_pool}.hpp  │ │
│ │ Scalar Dual/Jet, strip math/RNG API, │  │ OptionChainSoA, BS/5G/IV, ThreadPool     │ │
│ │ WorkerAccum / ChunkAccum             │  │ (zero OS headers in public headers)      │ │
│ └──────────────────┬───────────────────┘  └────────────────────┬─────────────────────┘ │
└────────────────────┼───────────────────────────────────────────┼───────────────────────┘
                     v                                           v
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Compiled Static Library: libpricer (src/) — -fno-exceptions -fno-rtti + ThinLTO + PGO  │
│ ┌──────────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────┐ │
│ │ src/engines/monte_carlo.cpp  │ │ src/engines/mc_gbm.cpp    │ │ src/engines/        │ │
│ │ Validation + single dispatch │ │ L1 strip-mined GBM        │ │ mc_heston.cpp       │ │
│ │ (no std::bad_variant_access) │ │ (exact 1-step, multi-step │ │ Full Truncation     │ │
│ └──────────────┬───────────────┘ │  SoA AD, LR, CRN Barrier) │ │ Euler + CRN Greeks  │ │
│                │                 └─────────────┬─────────────┘ └──────────┬──────────┘ │
│                v                               v                          v            │
│ ┌──────────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────┐ │
│ │ src/engines/thread_pool.cpp  │ │ src/core/math_kernels.hpp │ │ src/core/           │ │
│ │ Win32 / Linux core pinning   │ │ + src/core/math.cpp       │ │ rng_kernels.hpp     │ │
│ │ CallerAffinityGuard          │ │ Strip-level std::fma +    │ │ + src/core/rng.cpp  │ │
│ │                              │ │ std::bit_cast Remez/Cody  │ │ XoshiroStrip<64> +  │ │
│ │ src/engines/black_scholes.cpp│ │ (zero float<->int casts)  │ │ Box-Muller strips   │ │
│ │ 64-padded SoA, 8-wide IV     │ │                           │ │                     │ │
│ └──────────────────────────────┘ └───────────────────────────┘ └─────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Compiled static library (`libpricer`) with zero-exception / zero-RTTI core**:
  Compiled with `-fno-exceptions -fno-rtti` and verified by `test_no_exceptions`
  linking the exact shipped `libpricer.a`. Public headers contain no OS headers,
  no SIMD headers, and no template-heavy engine bodies; all inputs are validated
  once at the API boundary via `std::expected<T, ValidationError>`.
- **Capability-typed free functions ("Typed Design C")**:
  - `price_gbm(MarketParams, PayoffSpec, ...)` -> `PricingResult`
  - `price_heston(HestonParams, PayoffSpec, ...)` -> `PricingResult`
  - `price_gbm_greeks(MarketParams, SmoothPayoffSpec, ...)` -> `MCGreeksResult` (rejects `BarrierSpec` at compile time)
  - `price_barrier_greeks(MarketParams, BarrierSpec, ...)` -> `BarrierGreeksResult`
  - `price_heston_greeks(HestonParams, SmoothPayoffSpec, ...)` -> `HestonGreeksResult` (rejects `BarrierSpec` at compile time)
- **Zero hand-written SIMD intrinsics (`kStrip = 64` L1 strip-mining)**:
  All transcendental math (`fast_exp_strip`, `fast_log_strip`, `fast_sincos_strip`,
  Cody 3-region `fast_norm_cdf_and_pdf_strip`), 64-lane `XoshiroStrip<64>` RNG,
  Black–Scholes, and Monte Carlo loops are written in pure ISO C++23 (`std::fma`,
  `std::bit_cast`, `std::rotl`) with zero `double <-> int64_t` casts and zero
  per-element math helper calls inside loops. Under `-march=native`, Clang
  auto-vectorizes every hot kernel cleanly to packed AVX2+FMA (or AVX-512 / NEON
  on other hosts) with strict IEEE-754 `NaN` propagation (`-ffp-contract=off`,
  no `-ffast-math`).
- **Models, payoffs & Greeks**:
  - GBM (exact 1-step terminal sampling for European, or multi-step log-space)
    and Heston (branchless Full Truncation Euler).
  - `EuropeanSpec`, `GeometricAsianSpec`, `ArithmeticAsianSpec`, `BarrierSpec`
    (`UpOut`/`DownOut`/`UpIn`/`DownIn` in log-space, bit-packed 9-bump knock flags),
    and `LookbackSpec` (`FixedStrike`/`FloatingStrike` in log-space).
  - Single-pass SoA pathwise `Delta`/`Vega`/`Rho`, mixed pathwise-LR `Gamma`
    (European & Geometric Asian), exact homogeneity (`Gamma = 0`, Floating
    Lookback), CRN `Theta`, and safe CRN sensitivities for Barriers and Heston
    (`d_v0`, `d_long_run_var`, `rho`, `theta`), plus scalar `Dual<double>` /
    `Jet<double, N>` in `core/dual.hpp`.
- **Batched Black–Scholes & IV**: 64-padded, 64-byte-aligned `OptionChainSoA`
  with closed-form 5-Greek strip kernels and an 8-wide OTM-reduced
  Manaster–Koehler safeguarded-Halley IV solver converging to `1e-12`.
- **Persistent `ThreadPool` & exact cross-thread determinism**: pre-spawned
  `std::jthread` workers pinned to distinct physical cores (restoring caller
  affinity via RAII), fixed `4096`-path chunk-keyed seeding
  (`seed ^ mix64(chunk_id * 64 + lane)`), exact partial-chunk tail masking at
  `ChunkAccum` ingestion (`result.paths == requested` for all valid path counts),
  cache-line-isolated chunk slots (`MCWorkspace`), and deterministic chunk-ordered
  Chan merging. The pool accepts **one caller at a time**; use one pool per
  concurrent caller.

## Evidence (Ryzen 5 5600X, `clang++ 22.1.8` ThinLTO + Held-Out PGO)

Unless stated otherwise: European call, `S0 = K = 100`, `r = 0.05`, `q = 0.0`,
`sigma = 0.20`, `T = 1.0`, closed-form price **10.4505835722**.

### Three-way comparison: Hand-Written AVX2 vs. Strip-Mined Auto-Vec (No PGO) vs. Auto-Vec + PGO + IPO

All columns were measured on the **same AMD Ryzen 5 5600X**. PGO profiles were
collected strictly on the held-out `pgo_train` workload (distinct contracts,
steps, chain sizes, and seeds from `bench_pricer`):

| Workload | Hand-Written AVX2 Baseline (`g++ 16.2`) | Strip-Mined Auto-Vec + IPO (No PGO) | Strip-Mined Auto-Vec + PGO + IPO | PGO+IPO vs. Hand-Written AVX2 |
|---|---:|---:|---:|---:|
| Black–Scholes price-only (`N = 16,384`) | `10.49 ns/opt` (`95.3 M/s`) | `10.27 ns/opt` | **`10.22 ns/opt`** (`97.9 M/s`) | **1.03x faster** |
| Black–Scholes price + 5 Greeks (`N = 16,384`) | `12.39 ns/opt` (`80.7 M/s`) | `11.39 ns/opt` | **`11.30 ns/opt`** (`88.5 M/s`) | **1.10x faster** |
| Black–Scholes IV Halley (`N = 16,384`) | `77.28 ns/opt` (`12.9 M/s`) | `149.01 ns/opt` | **`77.24 ns/opt`** (`13.0 M/s`) | **1.00x (1.93x PGO gain)** |
| **1-step** GBM Plain (10M, 1T) | `40.49 ms` (`247 M/s`) | `31.35 ms` | **`30.71 ms`** (`326 M/s`) | **1.32x faster** |
| **1-step** GBM Plain (10M, 6T) | `6.75 ms` (`1,481 M/s`) | `5.12 ms` | **`4.87 ms`** (`2,052 M/s`) | **1.39x faster** |
| **1-step** GBM Antithetic (10M, 6T) | `4.52 ms` (`2,215 M/s`) | `2.81 ms` | **`2.74 ms`** (`3,647 M/s`) | **1.65x faster** |
| **1-step** GBM 5-Greeks+Theta (1M, 6T) | `1.59 ms` (`629 M/s`) | `2.32 ms` | `2.28 ms` (`439 M/s`) | 0.70x |
| **252-step** GBM Plain (1M, 1T) | `468.13 ms` | `466.83 ms` | **`465.42 ms`** (`2.15 M/s`) | **1.01x faster** |
| **252-step** GBM Plain (1M, 6T) | `76.10 ms` | `73.66 ms` | **`75.28 ms`** (`13.28 M/s`) | **1.01x faster** |
| **252-step** GBM Antithetic (1M, 6T) | — | `43.01 ms` | **`38.09 ms`** (`26.25 M/s`) | — (**1.13x PGO gain**) |
| **252-step** GBM 5-Greeks+Theta (100k, 1T) | `53.64 ms` | `59.15 ms` | **`50.99 ms`** | **1.05x faster (1.16x PGO gain)** |
| **252-step** GBM 5-Greeks+Theta (250k, 1T) | `133.79 ms` | `147.82 ms` | **`129.89 ms`** | **1.03x faster (1.14x PGO gain)** |
| Arithmetic Asian Call (100k × 252, 6T) | `13.81 ms` (`7.24 M/s`) | `12.67 ms` | **`12.54 ms`** (`7.98 M/s`) | **1.10x faster** |
| Heston FTE Plain (1M × 252, 6T) | `161.68 ms` (`6.19 M/s`) | `226.70 ms` | `177.99 ms` (`5.62 M/s`) | 0.91x (**1.27x PGO gain**) |

Compared to the retired C++17 `mcpricer` baseline on this same CPU, `libpricer`
delivers **63–88x** like-for-like 252-step GBM speedups, **120–149x** 252-step
5-Greeks speedups, and **48.6x** Black–Scholes 5-Greeks speedups — with zero
hand-written SIMD intrinsics and zero `PRICER_FORCE_INLINE`.

### Multi-core scaling & exact 0-ULP bitwise reproducibility

Round-robin sweep at `N = 1,000,000` paths × `252` steps (1 warm-up + 5 rounds,
pinned 6-core `ThreadPool`, Clang Auto-Vec + PGO + IPO):

| Model (252 steps, 1M paths) | 1T p50 (ms) | 2T p50 (ms) | 4T p50 (ms) | 6T p50 (ms) | 6T Speedup | Bitwise identical (1/2/4/6T) |
|---|---:|---:|---:|---:|---:|---|
| GBM Plain | `466.20` | `222.55` (`2.09x`) | `111.55` (`4.18x`) | `75.71` | **6.16x** | **YES** (`10.472211882150`) |
| Heston FTE Plain (BK Case I) | `1,022.91` | `496.57` (`2.06x`) | `247.59` (`4.13x`) | `172.78` | **5.92x** | **YES** (`6.808723343031`) |

Both `price` and `std_error` are **bitwise identical** across 1, 2, 4, and 6
threads (0 ULP difference), and also bitwise identical between No-PGO and
PGO+IPO builds.

### Exotics & Heston throughput (`100,000` paths × `252` steps, Auto-Vec + PGO + IPO)

| Instrument | 1T p50 (ms) | 6T p50 (ms) | 6T Throughput | 6T Speedup |
|---|---:|---:|---:|---:|
| Geometric Asian Call (GBM) | `52.01` | `9.88` | `10.12 M paths/s` | `5.26x` |
| Arithmetic Asian Call (GBM) | `74.50` | `12.54` | `7.98 M paths/s` | `5.94x` |
| Barrier Up-and-Out Call (`B = 130`, GBM) | `48.98` | `8.63` | `11.58 M paths/s` | `5.67x` |
| Lookback Fixed-Strike Call (GBM) | `56.60` | `10.32` | `9.69 M paths/s` | `5.48x` |
| Lookback Floating-Strike Call (GBM) | `56.95` | `10.01` | `9.99 M paths/s` | `5.69x` |
| Heston FTE Plain (BK Case I) | `103.07` | `18.08` | `5.53 M paths/s` | `5.70x` |
| Heston FTE Antithetic (BK Case I) | `57.58` | `10.13` | `9.87 M paths/s` | `5.68x` |

### Equal-work antithetic variates (`250,000` pairs = `500,000` paths, 6T)

| Strike | Moneyness | `var_ratio` (1-step) | Implied `rho` | Time ratio (1-step / 252-step) | Efficiency (1-step / 252-step) |
|---|---|---:|---:|---:|---:|
| 60 | deep ITM | `24.13` | `-0.959` | `0.55` / `0.57` | **43.9x** / **42.5x** |
| 80 | ITM | `8.73` | `-0.885` | `0.56` / `0.52` | **15.7x** / **16.8x** |
| 100 | ATM | `2.01` | `-0.503` | `0.56` / `0.51` | **3.61x** / **3.89x** |
| 120 | OTM | `1.17` | `-0.148` | `0.56` / `0.50` | **2.10x** / **2.36x** |
| 140 | deep OTM | `1.06` | `-0.054` | `0.52` / `0.52` | **2.04x** / **2.01x** |

### Convergence & `N^-0.5` empirical standard error

24 independent replications per `N` (1-step exact European GBM, closed-form
**10.4505835722**):

| N | Mean MC price | Bias vs. BS | Observed SE (24 reps) | Engine SE |
|---:|---:|---:|---:|---:|
| 1,000 | `10.4474942` | `-0.0030894` | `0.4187929` | `0.4781687` |
| 10,000 | `10.4332591` | `-0.0173245` | `0.1547591` | `0.1483904` |
| 100,000 | `10.4500503` | `-0.0005333` | `0.0545695` | `0.0466424` |
| 1,000,000 | `10.4487376` | `-0.0018460` | `0.0144135` | `0.0147296` |

OLS fit of `log(SE)` on `log(N)`: slope **-0.4842** (theory `-0.5000`),
`R^2 = 0.9950`.

## Repository layout

```text
include/pricer/
├── pricer.hpp                   Umbrella public header
├── core/
│   ├── types.hpp                POD specs (PayoffSpec, SmoothPayoffSpec), results, errors
│   ├── dual.hpp                 Scalar Dual<T> and Jet<T, N>
│   ├── math.hpp                 Batch transcendental & norm_cdf declarations
│   ├── rng.hpp                  mix64, SplitMix64, Xoshiro256PlusPlus, ChunkRng
│   └── stats.hpp                WorkerAccum, ChunkAccum, Chan merge & reduction
└── engines/
    ├── black_scholes.hpp        AlignedBuffer, OptionChainSoA, BS/5G/IV declarations
    ├── monte_carlo.hpp          MCWorkspace, SimConfig, typed free pricing functions
    └── thread_pool.hpp          Persistent physical-core-pinned ThreadPool
src/
├── core/                        types.cpp, math_kernels.hpp, math.cpp, rng_kernels.hpp, rng.cpp, stats.cpp
├── engines/                     thread_pool.cpp, black_scholes.cpp, mc_common.hpp, mc_gbm.cpp, mc_heston.cpp, monte_carlo.cpp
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

# Run benchmark suite (full or targeted section)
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
- `ubuntu-clang19-release`: Clang 19 Release + ThinLTO/IPO + `ctest` + vectorization / `llvm-objdump` sanity check
- `ubuntu-clang19-pgo`: Full 3-stage Clang 19 PGO (`pgo-generate` → `pgo_train` → `pgo_merge` → `pgo-use` with `-Werror=profile-instr-unprofiled` → `ctest`)
- `ubuntu-clang19-asan`: Clang 19 Debug + ASan/UBSan (`PRICER_FAST_TESTS=ON`)

### Testing methodology

Statistical checks in `tests/test_pricer.cpp` use standard-error-normalized
`within_se` assertions (`|mc - ref| <= 4 * se`) with explicit `NaN` rejection
(`tests/check.h`). Verification covers:
- Compile-time API capability guards (`static_assert` rejecting `BarrierSpec` on `price_gbm_greeks` / `price_heston_greeks`)
- Strip-mined math kernels (`exp`, `log`, `sincos`, `norm_cdf`/`norm_pdf`) across 100k points against `std::cmath` (`< 1e-15` rel/abs; left-tail `norm_cdf < 1e-13` rel) plus strict `NaN` propagation
- 64-lane `ChunkRng` bit-for-bit scalar `Xoshiro256PlusPlus` parity, `jump()`/`long_jump()` vectors, 4-sigma Box–Muller moments, 20-bin Pearson chi-squared, and extreme tails
- Black–Scholes put-call/Delta/Gamma/Vega parity (`q > 0`, `r < 0`), `Jet<double, 3>` AD oracle, and 8-wide Halley IV round-trip across 16,384 contracts
- Partial-chunk / non-multiple-of-128 path-count accuracy (`paths = 2, 7, 13, 131, 4099`, standard & antithetic, GBM & Heston, price & Greeks) verifying exact `result.paths`
- Exact discrete Kemna–Vorst Geometric Asian, Jensen inequalities, Reiner–Rubinstein + Broadie–Glasserman–Kou continuity-shifted Barriers/Lookbacks with multi-step refinement (`m = 64, 252, 1000`), and CRN In-Out parity (`<= 1.8e-15`)
- Self-contained Fang–Oosterlee COS Heston oracle (`Broadie-Kaya Case I` & Feller-satisfying benchmarks) + Heston sensitivities (including `v0 = 0`)
- Persistent `ThreadPool` caller-affinity preservation and exact 0-ULP bitwise thread-count invariance across `1, 2, 4, 6` threads

## Future extensions

- Sobol / Halton quasi-Monte Carlo sequences via `SamplingMode`
- Control variates (e.g. Geometric Asian control for Arithmetic Asian, or BS control for Heston)
- American / Bermudan exercise via Longstaff–Schwartz regression

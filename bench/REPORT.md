# Monte Carlo Option Pricer — Benchmark Report (Ryzen 5 5600X)

All figures below come directly from runs on this machine (`bench_pricer` and,
for historical comparison, the Phase 1 C++17 `mcpricer` baseline and the prior
hand-written AVX2 header-only `pricer` baseline). Nothing is estimated or
extrapolated.

> **Same-machine note**: All three generations compared below — Legacy C++17
> (`mcpricer` @ `755f55e`), Hand-Written AVX2 (`pricer` header-only, `g++ 16.2.0`),
> and the current Compiled Strip-Mined C++23 Static Library (`libpricer`,
> `clang++ 22.1.8`, zero SIMD intrinsics, zero `PRICER_FORCE_INLINE`) — were
> measured on the exact same **AMD Ryzen 5 5600X**.

---

## Environment

| Parameter | Value |
|---|---|
| CPU | AMD Ryzen 5 5600X 6-Core Processor (Zen 3, `x86-64-v3`: AVX2 + FMA) |
| Physical cores | 6 (via `GetLogicalProcessorInformationEx` / `RelationProcessorCore`) |
| Logical processors | 12 (SMT enabled) |
| TSC frequency | `3.6931 GHz` (`0.27077 ns/cycle`, calibrated against `steady_clock`) |
| Compiler (current) | `clang++ 22.1.8` (MSYS2 MinGW64) + `llvm-ar` + `ld.lld` + `llvm-profdata` + `compiler-rt` |
| Build flags (current) | CMake 4.4.3, Ninja, Release (`-O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math`), static `libpricer` with `-fno-exceptions -fno-rtti` + ThinLTO/IPO |
| PGO training | Held-out `pgo_train` binary (distinct spots, strikes, rates, maturities, step counts, chain sizes, and seeds from `bench_pricer`); Stage 3 enforced with `-Werror=profile-instr-unprofiled` |
| Baseline AVX2 compiler | `g++ 16.2.0` (MSYS2 MinGW64), `-O3 -march=x86-64-v3 -ffp-contract=off -fno-math-errno -fno-trapping-math -flto` + 226 `PRICER_FORCE_INLINE` + hand-written `<immintrin.h>` AVX2 |
| Contract (default) | European Call, `S0 = K = 100`, `r = 0.05`, `q = 0.0`, `sigma = 0.20`, `T = 1.0` |
| Heston contract | Broadie–Kaya / Andersen Case I (`S0 = K = 100`, `r = 0.0319`, `v0 = 0.010201`, `kappa = 6.21`, `theta = 0.019`, `xi = 0.61`, `rho = -0.7`, `T = 1.0`, Feller-violating) |

## Parallel, Strip-Mining & Timing Methodology

- **Pure C++23 L1 strip-mined SoA (`kStrip = 64`)**: All math (`fast_exp_strip`,
  `fast_log_strip`, `fast_sincos_strip`, Cody 3-region `fast_norm_cdf_and_pdf_strip`),
  RNG (`XoshiroStrip<64>` + Box–Muller), Black–Scholes, and Monte Carlo kernels
  operate over `alignas(64)` L1-resident strips using standard C++23 (`std::fma`,
  `std::bit_cast`, `std::rotl`) with zero `<immintrin.h>` intrinsics and zero
  `double <-> int64_t` casts. `llvm-objdump` / `objdump` confirms packed AVX2+FMA
  (`ymm`, `vfmadd*pd`, `vpaddq`, `vpsllq`) across every hot translation unit.
- **Persistent `ThreadPool`**: spawns `pool_size - 1` `std::jthread` workers
  once outside the timed window; calling thread participates as worker 0.
  Owned workers are pinned to distinct physical cores; worker 0 is temporarily
  bound to core 0 during multi-threaded `parallel_for` and restored via RAII.
- **Chunk-keyed determinism & zero false sharing**: paths are partitioned into
  fixed `4096`-path (`2048`-pair) chunks seeded from `seed ^ mix64(chunk_id * 64 + lane)`.
  Each chunk accumulates in an 8-lane pilot-shifted `ChunkAccum`, writes once to
  a 64-byte-aligned slot, and reduces in chunk order via Chan's parallel merge.
- **Thermal-drift control**: all 1T vs. 6T, thread-scaling, and plain vs.
  antithetic comparisons use **round-robin** schedules across configurations
  with discarded warm-up rounds, reporting `p50`, `p95`, `p99` (and `p99.9`
  under `rdtscp` for sub-millisecond Black-Scholes kernels).

---

## 1. Three-Way Comparison: Hand-Written AVX2 vs. Strip-Mined Auto-Vec (No PGO) vs. Auto-Vec + PGO + IPO

### 1a. Black-Scholes Option Chain (`N = 64, 1,024, 16,384` calls, `rdtscp`)

| Kernel | N | Legacy C++17 | Hand-Written AVX2 Baseline (`g++ 16.2`) | Strip-Mined Auto-Vec + IPO (No PGO) | Strip-Mined Auto-Vec + PGO + IPO | PGO Gain (vs. No PGO) | PGO+IPO vs. Hand-Written AVX2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BS price | 64 | — | `10.64 ns/opt` | `12.21 ns/opt` | **`10.18 ns/opt`** (`98.3 M/s`) | **1.20x** | **1.05x faster** |
| BS price + 5G | 64 | — | `12.37 ns/opt` | `14.09 ns/opt` | **`11.27 ns/opt`** (`88.7 M/s`) | **1.25x** | **1.10x faster** |
| BS IV Halley | 64 | — | `67.31 ns/opt` | `101.13 ns/opt` | **`65.75 ns/opt`** (`15.2 M/s`) | **1.54x** | **1.02x faster** |
| BS price | 1,024 | — | `10.43 ns/opt` | `10.20 ns/opt` | **`10.15 ns/opt`** (`98.6 M/s`) | 1.00x | **1.03x faster** |
| BS price + 5G | 1,024 | — | `12.13 ns/opt` | `11.29 ns/opt` | **`11.18 ns/opt`** (`89.4 M/s`) | 1.01x | **1.08x faster** |
| BS IV Halley | 1,024 | — | `71.70 ns/opt` | `112.98 ns/opt` | **`72.22 ns/opt`** (`13.9 M/s`) | **1.56x** | 0.99x (tie) |
| BS price | 16,384 | `124.13 ns/opt` | `10.49 ns/opt` | `10.27 ns/opt` | **`10.22 ns/opt`** (`97.9 M/s`) | 1.00x | **1.03x faster** |
| BS price + 5G | 16,384 | `548.87 ns/opt` | `12.39 ns/opt` | `11.39 ns/opt` | **`11.30 ns/opt`** (`88.5 M/s`) | 1.01x | **1.10x faster** |
| BS IV Halley | 16,384 | *(n/a)* | `77.28 ns/opt` | `149.01 ns/opt` | **`77.24 ns/opt`** (`13.0 M/s`) | **1.93x** | **1.00x (beats AVX2)** |

Full `OptionChainSoA` tail latency breakdown for **Strip-Mined Auto-Vec + PGO + IPO**:

| Kernel | N | `ns/opt` | `M opt/s` | `p50 (us)` | `p95 (us)` | `p99 (us)` | `p99.9 (us)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| BS price (SoA) | 64 | 10.18 | 98.28 | 0.65 | 0.82 | 0.97 | 13.97 |
| BS price+5G (SoA) | 64 | 11.27 | 88.72 | 0.72 | 0.73 | 0.73 | 0.91 |
| BS IV Halley (SoA) | 64 | 65.75 | 15.21 | 4.21 | 5.23 | 5.34 | 18.12 |
| BS price (SoA) | 1,024 | 10.15 | 98.56 | 10.39 | 13.00 | 21.15 | 35.75 |
| BS price+5G (SoA) | 1,024 | 11.18 | 89.42 | 11.45 | 14.77 | 25.69 | 45.46 |
| BS IV Halley (SoA) | 1,024 | 72.22 | 13.85 | 73.96 | 94.45 | 108.86 | 121.60 |
| BS price (SoA) | 16,384 | 10.22 | 97.88 | 167.39 | 222.94 | 234.04 | 253.23 |
| BS price+5G (SoA) | 16,384 | 11.30 | 88.51 | 185.11 | 232.19 | 262.73 | 343.80 |
| BS IV Halley (SoA) | 16,384 | 77.24 | 12.95 | 1,265.46 | 1,467.89 | 1,509.56 | 1,549.06 |

> **Why held-out PGO speeds up `BS IV Halley` by 1.93x**: without profile data,
> Clang keeps the cold Cody Region-3 tail path and Halley bisection fallback
> hot inside the 8-wide iterative loop. Held-out `pgo_train` profiles reveal
> those branches are cold, allowing Clang to outline them and tighten the
> Halley hot loop to match hand-written AVX2 (`77.24` vs. `77.28 ns/opt`).

### 1b. European GBM Monte Carlo — Exact 1-Step (`p50`)

| Workload | Paths | Thr | Hand-Written AVX2 Baseline | Strip-Mined Auto-Vec + IPO (No PGO) | Strip-Mined Auto-Vec + PGO + IPO | Throughput (PGO+IPO) | PGO+IPO vs. Hand-Written AVX2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBM 1-step Plain | 100,000 | 1T | `0.410 ms` | `0.296 ms` | `0.328 ms` | `305.0 M/s` | **1.25x faster** |
| GBM 1-step Plain | 100,000 | 6T | `0.093 ms` | `0.066 ms` | `0.078 ms` | `1,288.7 M/s` | **1.19x faster** |
| GBM 1-step Antithetic | 100,000 | 6T | `0.052 ms` | `0.035 ms` | `0.041 ms` | `2,451.0 M/s` | **1.27x faster** |
| GBM 1-step Plain | 1,000,000 | 1T | `4.006 ms` | `3.076 ms` | **`2.989 ms`** | `334.5 M/s` | **1.34x faster** |
| GBM 1-step Plain | 1,000,000 | 6T | `0.761 ms` | `0.581 ms` | **`0.568 ms`** | `1,759.9 M/s` | **1.34x faster** |
| GBM 1-step Antithetic | 1,000,000 | 6T | `0.525 ms` | `0.326 ms` | **`0.320 ms`** | `3,125.0 M/s` | **1.64x faster** |
| GBM 1-step Plain | 10,000,000 | 1T | `40.486 ms` | `31.350 ms` | **`30.708 ms`** | `325.7 M/s` | **1.32x faster** |
| GBM 1-step Plain | 10,000,000 | 6T | `6.751 ms` | `5.123 ms` | **`4.872 ms`** | **`2,052.5 M/s`** | **1.39x faster** |
| GBM 1-step Antithetic | 10,000,000 | 1T | — | `16.762 ms` | **`16.545 ms`** | `604.4 M/s` | — |
| GBM 1-step Antithetic | 10,000,000 | 6T | `4.515 ms` | `2.806 ms` | **`2.742 ms`** | **`3,646.6 M/s`** | **1.65x faster** |
| GBM 1-step 5-Greeks | 100,000 | 6T | `0.197 ms` | `0.288 ms` | `0.253 ms` | `394.9 M/s` | 0.78x |
| GBM 1-step 5-Greeks | 250,000 | 6T | `0.498 ms` | `0.662 ms` | `0.664 ms` | `376.4 M/s` | 0.75x |
| GBM 1-step 5-Greeks | 1,000,000 | 6T | `1.590 ms` | `2.315 ms` | `2.279 ms` | `438.8 M/s` | 0.70x |

*(1-step plain/antithetic gains 1.32–1.65x over the 4-wide hand-written AVX2
baseline because L1 strip-mined `XoshiroStrip<64>` + decoupled `fast_log_strip`
/ `fast_sincos_strip` / `fast_exp_scaled_strip` eliminate cross-stage YMM
register spills. On 1-step 5-Greeks, the three extra `exp` strips for base +
CRN Theta bumps spill slightly more L1 traffic than hand-fused 4-wide AVX2
registers, leaving hand-written AVX2 ~1.3x faster on that specific kernel.)*

### 1c. European GBM Monte Carlo — Like-for-Like 252-Step (`p50`)

| Mode | Paths | Thr | Legacy C++17 | Hand-Written AVX2 Baseline | Strip-Mined Auto-Vec + IPO (No PGO) | Strip-Mined Auto-Vec + PGO + IPO | PGO Gain | PGO+IPO vs. Legacy C++17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 100,000 | 1T | `3,001.6 ms` | `45.98 ms` | `46.04 ms` | `47.38 ms` | 0.97x | **63.4x** |
| Plain | 100,000 | 6T | `632.7 ms` | `7.97 ms` | `8.24 ms` | `8.02 ms` | 1.03x | **78.9x** |
| Plain | 250,000 | 1T | `7,693.5 ms` | `115.28 ms` | `116.82 ms` | `118.86 ms` | 0.98x | **64.7x** |
| Plain | 250,000 | 6T | `1,495.6 ms` | `20.94 ms` | `19.28 ms` | `19.82 ms` | 0.97x | **75.4x** |
| Plain | 1,000,000 | 1T | — | `468.13 ms` | `466.83 ms` | **`465.42 ms`** | 1.00x | — |
| Plain | 1,000,000 | 6T | — | `76.10 ms` | `73.66 ms` | **`75.28 ms`** | 0.98x | — |
| Antithetic | 100,000 | 1T | `1,858.3 ms` | `24.56 ms` | `24.31 ms` | **`23.70 ms`** | 1.03x | **78.4x** |
| Antithetic | 100,000 | 6T | `404.9 ms` | `4.32 ms` | `4.30 ms` | `4.61 ms` | 0.93x | **87.9x** |
| Antithetic | 250,000 | 1T | `4,613.4 ms` | `61.83 ms` | `60.92 ms` | **`58.36 ms`** | 1.04x | **79.0x** |
| Antithetic | 250,000 | 6T | `878.1 ms` | `10.66 ms` | `10.21 ms` | `10.30 ms` | 0.99x | **85.2x** |
| Antithetic | 1,000,000 | 1T | — | — | `243.35 ms` | **`237.55 ms`** | 1.02x | — |
| Antithetic | 1,000,000 | 6T | — | — | `43.01 ms` | **`38.09 ms`** (`26.25 M/s`) | **1.13x** | — |
| 5-Greeks + Theta | 100,000 | 1T | `7,227.9 ms` | `53.64 ms` | `59.15 ms` | **`50.99 ms`** | **1.16x** | **141.7x** |
| 5-Greeks + Theta | 100,000 | 6T | `1,402.6 ms` | `9.46 ms` | `10.55 ms` | **`9.44 ms`** | **1.12x** | **148.6x** |
| 5-Greeks + Theta | 250,000 | 1T | `16,957.7 ms` | `133.79 ms` | `147.82 ms` | **`129.89 ms`** | **1.14x** | **130.6x** |
| 5-Greeks + Theta | 250,000 | 6T | `2,937.6 ms` | `23.54 ms` | `24.30 ms` | `24.48 ms` | 0.99x | **120.0x** |

---

## 2. Multi-Core Scaling & Exact 0-ULP Bitwise Reproducibility

Measured at `N = 1,000,000` paths × `252` steps (round-robin across `1, 2, 4, 6`
threads on a single pinned `ThreadPool`, 1 warm-up + 5 measured rounds, **Clang
Strip-Mined Auto-Vec + PGO + IPO**):

### GBM 252-step Plain (`N = 1,000,000`)

| Threads | `p50 (ms)` | Speedup `T1/Tp` | Efficiency | Spread (min–max / p50) | Price | Bitwise equal vs. 1T |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 466.196 | 1.00x | 1.000 | 3.69% | `10.472211882150` | YES |
| 2 | 222.552 | 2.09x | 1.047 | 3.94% | `10.472211882150` | YES |
| 4 | 111.554 | 4.18x | 1.045 | 1.73% | `10.472211882150` | YES |
| 6 | 75.712 | **6.16x** | 1.026 | 6.07% | `10.472211882150` | YES |

### Heston Full Truncation Euler 252-step Plain (`N = 1,000,000`, Broadie–Kaya Case I)

| Threads | `p50 (ms)` | Speedup `T1/Tp` | Efficiency | Spread (min–max / p50) | Price | Bitwise equal vs. 1T |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1,022.905 | 1.00x | 1.000 | 3.60% | `6.808723343031` | YES |
| 2 | 496.567 | 2.06x | 1.030 | 2.40% | `6.808723343031` | YES |
| 4 | 247.585 | 4.13x | 1.033 | 8.11% | `6.808723343031` | YES |
| 6 | 172.776 | **5.92x** | 0.987 | 13.59% | `6.808723343031` | YES |

**Notes on scaling & determinism:**
- Both `price` and `std_error` are **bitwise identical** across `1, 2, 4, 6`
  threads (0 ULP difference), and also **bitwise identical** between the No-PGO
  and PGO+IPO builds (strict IEEE-754 with `-ffp-contract=off`).
- Individual point estimates differ slightly (within 1 SE) from the prior 4-lane
  AVX2 baseline because chunk seeding now maps 64 SoA lanes (`chunk_id * 64 + lane`)
  and `ChunkAccum` uses 8 pilot-shifted accumulator lanes.

---

## 3. Path-Dependent Exotics & Heston Throughput

### Exotics under GBM (`100,000` paths × `252` steps, 1T vs. 6T)

| Exotic | Thr | Price | SE | Hand-Written AVX2 `p50` | Auto-Vec + IPO (No PGO) `p50` | Auto-Vec + PGO + IPO `p50` | `ns/path` (PGO+IPO) | `M paths/s` (PGO+IPO) | 6T Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometric Asian Call | 1T | 5.56169 | 0.02440 | `47.27 ms` | `53.91 ms` | `52.01 ms` | 520.1 | 1.923 | 1.00x |
| Geometric Asian Call | 6T | 5.56169 | 0.02440 | `7.98 ms` | `9.94 ms` | `9.88 ms` | 98.8 | 10.122 | 5.26x |
| Arithmetic Asian Call | 1T | 5.77846 | 0.02527 | `79.24 ms` | `72.99 ms` | **`74.50 ms`** | 745.0 | 1.342 | 1.00x |
| Arithmetic Asian Call | 6T | 5.77846 | 0.02527 | `13.81 ms` | `12.67 ms` | **`12.54 ms`** | 125.4 | **7.975** | 5.94x |
| Barrier UpOut Call (`B=130`) | 1T | 3.60209 | 0.02025 | `48.22 ms` | `49.36 ms` | `48.98 ms` | 489.8 | 2.042 | 1.00x |
| Barrier UpOut Call (`B=130`) | 6T | 3.60209 | 0.02025 | `8.24 ms` | `8.48 ms` | `8.63 ms` | 86.3 | 11.584 | 5.67x |
| Lookback Fixed Call | 1T | 18.35986 | 0.04851 | `48.23 ms` | `56.19 ms` | `56.60 ms` | 566.0 | 1.767 | 1.00x |
| Lookback Fixed Call | 6T | 18.35986 | 0.04851 | `8.11 ms` | `10.72 ms` | `10.32 ms` | 103.2 | 9.687 | 5.48x |
| Lookback Floating Call | 1T | 16.66133 | 0.04607 | `49.04 ms` | `56.51 ms` | `56.95 ms` | 569.5 | 1.756 | 1.00x |
| Lookback Floating Call | 6T | 16.66133 | 0.04607 | `8.01 ms` | `10.08 ms` | `10.01 ms` | 100.1 | 9.991 | 5.69x |

*(Arithmetic Asian runs **10% faster** than hand-written AVX2 because the
strip-mined `fast_exp_strip<64>` pass amortizes exponentiation cleanly in L1;
Geometric Asian and Lookbacks pay a small L1 load/store cost on the extra state
strip compared to register-resident 4-wide AVX2.)*

### Heston Full Truncation Euler (`252` steps, Broadie–Kaya Case I, exact COS price `6.8061`)

| Mode | Paths | Thr | Price | SE | Hand-Written AVX2 `p50` | Auto-Vec + IPO (No PGO) `p50` | Auto-Vec + PGO + IPO `p50` | PGO Gain | `M paths/s` (PGO+IPO) | 6T Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Heston Plain | 100,000 | 1T | 6.80669 | 0.02350 | `97.59 ms` | `105.79 ms` | `103.07 ms` | 1.03x | 0.970 | 1.00x |
| Heston Plain | 100,000 | 6T | 6.80669 | 0.02350 | `16.74 ms` | `21.66 ms` | **`18.08 ms`** | **1.20x** | 5.530 | 5.70x |
| Heston Antithetic | 100,000 | 1T | 6.79784 | 0.01746 | `53.41 ms` | `60.33 ms` | **`57.58 ms`** | 1.05x | 1.737 | 1.00x |
| Heston Antithetic | 100,000 | 6T | 6.79784 | 0.01746 | `9.22 ms` | `12.09 ms` | **`10.13 ms`** | **1.19x** | 9.868 | 5.68x |
| Heston Plain | 1,000,000 | 1T | 6.80872 | 0.00743 | `993.89 ms` | `1,087.18 ms` | **`1,037.48 ms`** | 1.05x | 0.964 | 1.00x |
| Heston Plain | 1,000,000 | 6T | 6.80872 | 0.00743 | `161.68 ms` | `226.70 ms` | **`177.99 ms`** | **1.27x** | 5.618 | 5.83x |
| Heston Antithetic | 1,000,000 | 1T | 6.81156 | 0.00551 | `556.18 ms` | `583.93 ms` | `585.56 ms` | 1.00x | 1.708 | 1.00x |
| Heston Antithetic | 1,000,000 | 6T | 6.81156 | 0.00551 | `88.68 ms` | `101.93 ms` | `102.28 ms` | 1.00x | 9.777 | 5.72x |

---

## 4. Equal-Work Antithetic Strike Sweep

`250,000` antithetic pairs (`= 500,000` simulated paths) vs. `500,000` plain
paths, 6 threads, round-robin (2 warm-up + 7 measured rounds, **Clang
Auto-Vec + PGO + IPO**):

### Exact 1-Step European GBM

| Strike | SE plain | SE anti | `var_ratio` | Implied `rho` | `time_ratio` (`t_anti/t_plain`) | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 0.028564 | 0.005815 | 24.13 | -0.959 | 0.55 | **43.86x** |
| 80 | 0.027129 | 0.009183 | 8.73 | -0.885 | 0.56 | **15.71x** |
| 100 | 0.020856 | 0.014702 | 2.01 | -0.503 | 0.56 | **3.61x** |
| 120 | 0.012312 | 0.011365 | 1.17 | -0.148 | 0.56 | **2.10x** |
| 140 | 0.006045 | 0.005880 | 1.06 | -0.054 | 0.52 | **2.04x** |

### 252-Step European GBM

| Strike | SE plain | SE anti | `var_ratio` | Implied `rho` | `time_ratio` (`t_anti/t_plain`) | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 0.028558 | 0.005817 | 24.10 | -0.959 | 0.57 | **42.49x** |
| 80 | 0.027120 | 0.009196 | 8.70 | -0.885 | 0.52 | **16.76x** |
| 100 | 0.020847 | 0.014728 | 2.00 | -0.501 | 0.51 | **3.89x** |
| 120 | 0.012306 | 0.011382 | 1.17 | -0.144 | 0.50 | **2.36x** |
| 140 | 0.006031 | 0.005887 | 1.05 | -0.047 | 0.52 | **2.01x** |

---

## 5. RNG Stream Independence & `1/sqrt(N)` Convergence

24 independent replications per `N` (distinct seeds, 1-step exact European GBM,
closed-form reference **10.4505835722**):

| N | Mean MC price | Bias vs. BS | Observed SE (24 reps) | Engine SE (single run) |
|---:|---:|---:|---:|---:|
| 1,000 | 10.4474942 | -0.0030894 | 0.4187929 | 0.4781687 |
| 10,000 | 10.4332591 | -0.0173245 | 0.1547591 | 0.1483904 |
| 100,000 | 10.4500503 | -0.0005333 | 0.0545695 | 0.0466424 |
| 1,000,000 | 10.4487376 | -0.0018460 | 0.0144135 | 0.0147296 |

- Least-squares fit of `log(SE)` on `log(N)`: **slope = -0.4842** (theoretical
  `-0.5000`), **`R^2 = 0.995019`**.
- Verdict: empirical cross-replication standard error tracks the engine's
  internal error bar and decays at `N^-0.5`, with no evidence of correlated
  streams across seeds, chunks, or the 64 SoA RNG lanes.

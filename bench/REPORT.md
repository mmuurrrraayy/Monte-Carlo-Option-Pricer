# Monte Carlo Option Pricer — Benchmark Report (Ryzen 5 5600X)

All figures below come directly from runs on this machine (`bench_pricer` on
branch `gbm-european-core` and, for historical comparison, the Phase 1 C++17
`mcpricer` baseline and the prior hand-written AVX2 header-only baseline).
Nothing is estimated or extrapolated.

> **Same-machine note**: All three generations compared below — Legacy C++17
> (`mcpricer` @ `755f55e`), Hand-Written AVX2 (header-only `g++ 16.2.0`), and
> the current Compiled Strip-Mined C++23 Static Library (`libpricer`,
> `clang++ 22.1.8`, zero SIMD intrinsics, zero `PRICER_FORCE_INLINE`) — were
> measured on the exact same **AMD Ryzen 5 5600X**.

---

## Environment

| Parameter | Value |
|---|---|
| CPU | AMD Ryzen 5 5600X 6-Core Processor (Zen 3, `x86-64-v3`: AVX2 + FMA) |
| Physical cores | 6 (via `GetLogicalProcessorInformationEx` / `RelationProcessorCore`) |
| Logical processors | 12 (SMT enabled) |
| TSC frequency | `3.6931 GHz` (`0.27078 ns/cycle`, calibrated against `steady_clock`) |
| Compiler (current) | `clang++ 22.1.8` (MSYS2 MinGW64) + `llvm-ar` + `ld.lld` + `llvm-profdata` + `compiler-rt` |
| Build flags (current) | CMake 4.4.3, Ninja, Release (`-O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math`), static `libpricer` with `-fno-exceptions -fno-rtti` + ThinLTO/IPO |
| PGO training | Held-out `pgo_train` binary (distinct spots, strikes, rates, maturities, step counts, and seeds from `bench_pricer`); Stage 3 enforced with `-Werror=profile-instr-unprofiled` |
| Baseline AVX2 compiler | `g++ 16.2.0` (MSYS2 MinGW64), `-O3 -march=x86-64-v3 -ffp-contract=off -fno-math-errno -fno-trapping-math -flto` + hand-written `<immintrin.h>` AVX2 |
| Contract (default) | European Call under GBM, `S0 = K = 100`, `r = 0.05`, `q = 0.0`, `sigma = 0.20`, `T = 1.0` |

## Parallel, Strip-Mining & Timing Methodology

- **Pure C++23 L1 strip-mined SoA (`kStrip = 64`)**: All transcendental math
  (`fast_exp_strip`, `fast_exp_scaled_strip`, `fast_log_strip`,
  `fast_sincos_strip`, Cody 3-region `fast_norm_cdf_and_pdf_strip`), RNG
  (`XoshiroStrip<64>` + Box–Muller), and European GBM Monte Carlo kernels
  operate over `alignas(64)` L1-resident strips using standard C++23 (`std::fma`,
  `std::bit_cast`, `std::rotl`) with zero `<immintrin.h>` intrinsics and zero
  `double <-> int64_t` casts. Disassembly (`objdump` / `llvm-objdump`) confirms
  packed AVX2+FMA (`ymm`, `vfmadd*pd`, `vpaddq`, `vpsllq`) across every hot
  translation unit (`math.cpp`, `rng.cpp`, `mc_gbm.cpp`) with zero scalar
  float/int conversions (`vcvtsi2sd` / `vcvttsd2si`).
- **Persistent `ThreadPool`**: spawns `pool_size - 1` `std::jthread` workers
  once outside the timed window; calling thread participates as worker 0.
  Owned workers are pinned to distinct physical cores; worker 0 is temporarily
  bound to core 0 during multi-threaded `parallel_for` and restored via RAII.
- **Chunk-keyed determinism & zero false sharing**: paths are partitioned into
  fixed `4096`-path (`2048`-pair) chunks seeded from
  `seed ^ mix64(chunk_id * 64 + lane)`. Each chunk accumulates in an 8-lane
  pilot-shifted `ChunkAccum`, writes once to a 64-byte-aligned slot, and
  reduces in chunk order via Chan's parallel merge.
- **Thermal-drift control**: all 1T vs. 6T, thread-scaling, and plain vs.
  antithetic comparisons use **round-robin** schedules across configurations
  with discarded warm-up rounds, reporting `p50`, `p95`, and `p99`.

---

## 1. European GBM Monte Carlo — Hand-Written AVX2 vs. Auto-Vec (No PGO) vs. Auto-Vec + PGO + IPO

### 1a. Exact 1-Step European GBM (`p50`)

| Workload | Paths | Thr | Hand-Written AVX2 Baseline (`g++ 16.2`) | Strip-Mined Auto-Vec + IPO (No PGO) | Strip-Mined Auto-Vec + PGO + IPO | Throughput (PGO+IPO) | PGO+IPO vs. Hand-Written AVX2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBM 1-step Plain | 100,000 | 1T | `0.410 ms` | `0.306 ms` | **`0.286 ms`** | `349.5 M/s` | **1.43x faster** |
| GBM 1-step Plain | 100,000 | 6T | `0.093 ms` | `0.067 ms` | **`0.069 ms`** | `1,443.0 M/s` | **1.35x faster** |
| GBM 1-step Antithetic | 100,000 | 1T | — | `0.157 ms` | **`0.153 ms`** | `653.6 M/s` | — |
| GBM 1-step Antithetic | 100,000 | 6T | `0.052 ms` | `0.035 ms` | **`0.037 ms`** | `2,717.4 M/s` | **1.41x faster** |
| GBM 1-step Plain | 1,000,000 | 1T | `4.006 ms` | `3.198 ms` | **`3.043 ms`** | `328.7 M/s` | **1.32x faster** |
| GBM 1-step Plain | 1,000,000 | 6T | `0.761 ms` | `0.568 ms` | **`0.591 ms`** | `1,692.1 M/s` | **1.29x faster** |
| GBM 1-step Antithetic | 1,000,000 | 1T | — | `1.637 ms` | **`1.589 ms`** | `629.4 M/s` | — |
| GBM 1-step Antithetic | 1,000,000 | 6T | `0.525 ms` | `0.330 ms` | **`0.307 ms`** | **`3,257.3 M/s`** | **1.71x faster** |
| GBM 1-step Plain | 10,000,000 | 1T | `40.486 ms` | `31.224 ms` | **`30.918 ms`** | `323.4 M/s` | **1.31x faster** |
| GBM 1-step Plain | 10,000,000 | 6T | `6.751 ms` | `5.148 ms` | **`5.225 ms`** | **`1,913.9 M/s`** | **1.29x faster** |
| GBM 1-step Antithetic | 10,000,000 | 1T | — | `16.616 ms` | **`16.315 ms`** | `612.9 M/s` | — |
| GBM 1-step Antithetic | 10,000,000 | 6T | `4.515 ms` | `2.760 ms` | **`3.319 ms`** | `3,012.8 M/s` | **1.36x faster** |
| GBM 1-step 5-Greeks | 100,000 | 1T | — | `1.247 ms` | `1.251 ms` | `79.9 M/s` | — |
| GBM 1-step 5-Greeks | 100,000 | 6T | `0.197 ms` | `0.229 ms` | `0.285 ms` | `351.3 M/s` | 0.69x |
| GBM 1-step 5-Greeks | 250,000 | 1T | — | `3.262 ms` | `3.255 ms` | `76.8 M/s` | — |
| GBM 1-step 5-Greeks | 250,000 | 6T | `0.498 ms` | `0.646 ms` | `0.638 ms` | `391.7 M/s` | 0.78x |
| GBM 1-step 5-Greeks | 1,000,000 | 1T | — | `13.525 ms` | `12.905 ms` | `77.5 M/s` | — |
| GBM 1-step 5-Greeks | 1,000,000 | 6T | `1.590 ms` | `2.353 ms` | `2.248 ms` | `444.7 M/s` | 0.71x |

*(1-step plain and antithetic pricing gains **1.29–1.71x** over the 4-wide
hand-written AVX2 baseline because L1 strip-mined `XoshiroStrip<64>` plus
decoupled `fast_log_strip` / `fast_sincos_strip` / `fast_exp_scaled_strip`
eliminates cross-stage YMM register spills. On 1-step 5-Greeks, the extra
`exp` strips for base + CRN Theta bumps move slightly more L1 traffic than
register-fused 4-wide AVX2, leaving hand-written AVX2 ~1.3x faster on that
specific kernel.)*

### 1b. Like-for-Like 252-Step European GBM (`p50`)

| Mode | Paths | Thr | Legacy C++17 | Hand-Written AVX2 Baseline (`g++ 16.2`) | Strip-Mined Auto-Vec + IPO (No PGO) | Strip-Mined Auto-Vec + PGO + IPO | PGO Gain | PGO+IPO vs. Legacy C++17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 100,000 | 1T | `3,001.6 ms` | `45.98 ms` | `46.159 ms` | **`45.931 ms`** | 1.00x | **65.4x** |
| Plain | 100,000 | 6T | `632.7 ms` | `7.97 ms` | `8.326 ms` | **`7.983 ms`** | 1.04x | **79.3x** |
| Plain | 250,000 | 1T | `7,693.5 ms` | `115.28 ms` | `117.301 ms` | **`115.407 ms`** | 1.02x | **66.7x** |
| Plain | 250,000 | 6T | `1,495.6 ms` | `20.94 ms` | `20.717 ms` | **`19.529 ms`** | 1.06x | **76.6x** |
| Plain | 1,000,000 | 1T | — | `468.13 ms` | `478.395 ms` | **`471.841 ms`** | 1.01x | — |
| Plain | 1,000,000 | 6T | — | `76.10 ms` | `76.988 ms` | **`75.106 ms`** (`13.31 M/s`) | 1.03x | — |
| Antithetic | 100,000 | 1T | `1,858.3 ms` | `24.56 ms` | `24.193 ms` | **`23.707 ms`** | 1.02x | **78.4x** |
| Antithetic | 100,000 | 6T | `404.9 ms` | `4.32 ms` | `4.865 ms` | **`4.292 ms`** | 1.13x | **94.3x** |
| Antithetic | 250,000 | 1T | `4,613.4 ms` | `61.83 ms` | `61.191 ms` | `61.196 ms` | 1.00x | **75.4x** |
| Antithetic | 250,000 | 6T | `878.1 ms` | `10.66 ms` | `10.615 ms` | **`10.468 ms`** | 1.01x | **83.9x** |
| Antithetic | 1,000,000 | 1T | — | — | `248.500 ms` | **`244.166 ms`** | 1.02x | — |
| Antithetic | 1,000,000 | 6T | — | — | `40.241 ms` | **`39.006 ms`** (`25.64 M/s`) | 1.03x | — |
| 5-Greeks + Theta | 100,000 | 1T | `7,227.9 ms` | `53.64 ms` | `59.922 ms` | `61.601 ms` | 0.97x | **117.3x** |
| 5-Greeks + Theta | 100,000 | 6T | `1,402.6 ms` | `9.46 ms` | `10.100 ms` | **`10.073 ms`** | 1.00x | **139.2x** |
| 5-Greeks + Theta | 250,000 | 1T | `16,957.7 ms` | `133.79 ms` | `148.910 ms` | **`145.437 ms`** | 1.02x | **116.6x** |
| 5-Greeks + Theta | 250,000 | 6T | `2,937.6 ms` | `23.54 ms` | `24.599 ms` | `25.226 ms` | 0.98x | **116.5x** |

> **PGO vs. No-PGO note**: Because the European GBM kernels are already
> branchless, fixed-trip-count (`kStrip = 64`) loops compiled under Clang
> ThinLTO/IPO, static auto-vectorization already captures nearly all available
> throughput. Held-out PGO adds a modest **+1% to +6%** improvement on most
> multi-step and 1M-path workloads (with `-Werror=profile-instr-unprofiled`
> guaranteeing profile coverage) while keeping 0-ULP bitwise parity with
> No-PGO builds.

---

## 2. Multi-Core Scaling & Exact 0-ULP Bitwise Reproducibility

Measured at `N = 1,000,000` paths × `252` steps (round-robin across `1, 2, 4, 6`
threads on a single pinned `ThreadPool`, 1 warm-up + 5 measured rounds, **Clang
Strip-Mined Auto-Vec + PGO + IPO**):

### GBM 252-step Plain (`N = 1,000,000`)

| Threads | `p50 (ms)` | Speedup `T1/Tp` | Efficiency | Spread (min–max / p50) | Price | Bitwise equal vs. 1T |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 474.328 | 1.00x | 1.000 | 2.89% | `10.472211882150` | YES |
| 2 | 224.195 | 2.12x | 1.058 | 8.22% | `10.472211882150` | YES |
| 4 | 115.698 | 4.10x | 1.025 | 15.51% | `10.472211882150` | YES |
| 6 | 78.507 | **6.04x** | 1.007 | 21.72% | `10.472211882150` | YES |

*(No-PGO + IPO scaling on the same run: `1T 479.537 ms -> 2T 228.843 ms (2.10x) -> 4T 121.092 ms (3.96x) -> 6T 82.240 ms (5.83x)`, identical `10.472211882150`.)*

**Notes on scaling & determinism:**
- Both `price` and `std_error` are **bitwise identical** across `1, 2, 4, 6`
  threads (0 ULP difference), and also **bitwise identical** between the No-PGO
  and PGO+IPO builds (strict IEEE-754 with `-ffp-contract=off`).
- Slight super-linear efficiency (`1.01–1.06`) at 2–6 threads reflects Ryzen 5
  5600X boost and cache distribution across physical cores during round-robin
  execution.

---

## 3. Equal-Work Antithetic Strike Sweep

`250,000` antithetic pairs (`= 500,000` simulated paths) vs. `500,000` plain
paths, 6 threads, round-robin (2 warm-up + 7 measured rounds, **Clang
Auto-Vec + PGO + IPO**):

### Exact 1-Step European GBM

| Strike | SE plain | SE anti | `var_ratio` | Implied `rho` | `time_ratio` (`t_anti/t_plain`) | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 0.028564 | 0.005815 | 24.13 | -0.959 | 0.56 | **43.21x** |
| 80 | 0.027129 | 0.009183 | 8.73 | -0.885 | 0.55 | **15.78x** |
| 100 | 0.020856 | 0.014702 | 2.01 | -0.503 | 0.56 | **3.61x** |
| 120 | 0.012312 | 0.011365 | 1.17 | -0.148 | 0.51 | **2.30x** |
| 140 | 0.006045 | 0.005880 | 1.06 | -0.054 | 0.55 | **1.93x** |

### 252-Step European GBM

| Strike | SE plain | SE anti | `var_ratio` | Implied `rho` | `time_ratio` (`t_anti/t_plain`) | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 0.028558 | 0.005817 | 24.10 | -0.959 | 0.53 | **45.11x** |
| 80 | 0.027120 | 0.009196 | 8.70 | -0.885 | 0.56 | **15.52x** |
| 100 | 0.020847 | 0.014728 | 2.00 | -0.501 | 0.48 | **4.13x** |
| 120 | 0.012306 | 0.011382 | 1.17 | -0.144 | 0.49 | **2.37x** |
| 140 | 0.006031 | 0.005887 | 1.05 | -0.047 | 0.52 | **2.00x** |

---

## 4. RNG Stream Independence & `1/sqrt(N)` Convergence

64 independent replications per `N` (distinct seeds, 1-step exact European GBM,
closed-form reference **10.4505835722**):

| N | Mean MC price | Bias vs. BS | Observed SE (64 reps) | Engine SE (single run) |
|---:|---:|---:|---:|---:|
| 1,000 | 10.4933555 | +0.0427719 | 0.4958024 | 0.4781687 |
| 10,000 | 10.4419657 | -0.0086179 | 0.1576602 | 0.1483904 |
| 100,000 | 10.4573982 | +0.0068146 | 0.0513087 | 0.0466424 |
| 1,000,000 | 10.4505097 | -0.0000739 | 0.0130068 | 0.0147296 |

- Least-squares fit of `log(SE)` on `log(N)`: **slope = -0.5231** (theoretical
  `-0.5000`), **`R^2 = 0.997721`**.
- Verdict: empirical cross-replication standard error tracks the engine's
  internal error bar and decays at `N^-0.5`, with no evidence of correlated
  streams across seeds, chunks, or the 64 SoA RNG lanes.

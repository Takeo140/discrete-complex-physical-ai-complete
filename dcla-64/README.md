# DCLA-AI-64 v1.1 (64-bit Discrete Complex Linear Algebra AI — Python + C99)

Zero-dependency (Python 3.9+ standard library only) plus single-header pure C99
implementation targeting `uint64_t` / `int64_t` CPUs and 64-bit FPGA/ASIC datapaths.

## 64-bit Word Format & Arithmetic Semantics
- **Complex state / input / output / weight (`uint64_t`)**:
  - bits `[63:32]`: `re` (`int32_t`, signed Q16.16 fixed-point)
  - bits `[31:0]` : `im` (`int32_t`, signed Q16.16 fixed-point)
- **Accumulator (`int64_t`)**: **saturating signed 64-bit fixed-point MAC** (no wraparound).
  Individual `int32 * int32` products fit in 64 bits; intermediate complex products
  (`re*re - im*im`, `re*im + im*re`) and running sums saturate to `[INT64_MIN, INT64_MAX]`.
- **Binary frame**: `[b"D6" (2B)][n_state (uint16 BE)][payload (8*n_state B)][IEEE CRC32 (4B)]`

## Files
- `dcla_ai_64bit.py`: Python 3.9+ engine & CLI (`demo`, `fit-csv`, `predict-csv`, `verify`).
- `dcla_ai_64bit.h`: Single-header pure C99 reference engine (bit-exact with Python).
- `bench_dcla64.c`: C99 reference vector test & 1,000,000-tick benchmark.
- `test_dcla_ai_64bit.py`: Python unit tests (`unittest`).

## Quick Start
```bash
# Python tests & demo
python3 -m unittest test_dcla_ai_64bit -v
python3 dcla_ai_64bit.py demo

# C99 build, parity vectors & speed benchmark
gcc -O2 -Wall -Wextra -std=c99 bench_dcla64.c -o bench_dcla64 && ./bench_dcla64
```

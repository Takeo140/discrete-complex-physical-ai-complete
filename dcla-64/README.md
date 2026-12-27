# DCLA-AI-64 v2.0 (64-bit Discrete Complex Linear Algebra AI — Python + C99)

Zero-dependency Python 3.9+ standard library plus single-header pure C99 engine.

## What's in v2.0
- **Uniform `uint64_t` Q16.16 complex words**: `[re: int32 (63..32)] | [im: int32 (31..0)]`.
- **Saturating signed 64-bit fixed-point MAC** (no wraparound).
- **Optional pure-integer nonlinearity (`nonlinear_mode=1`)**: odd-symmetric piecewise-linear
  soft saturation (`pw_tanh_q16`, zero `exp`/`tanh`/`sqrt`), bit-exact between Python and C99.
- **Stability enforcement**: spectral radius audit via power iteration and optional scaling
  (`enforce_max_radius=0.99`).
- **Noisy autonomous rollout audit** inside `verify()` + IEEE CRC32 binary frame (`D6`).
- **Automated parity test**: `test_c99_bit_exact_parity` compiles and verifies C99 against Python
  across both linear (`mode=0`) and nonlinear (`mode=1`) modes.

## Quick Start
```bash
# Python + C99 bit-exact parity test suite
python3 -m unittest test_dcla_ai_64bit -v

# Python demo (linear vs nonlinear)
python3 dcla_ai_64bit.py demo

# C99 benchmark (2x2 linear, 2x2 nonlinear, 8x8 sparse)
make bench
```

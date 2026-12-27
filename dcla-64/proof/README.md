# DCLA-AI-64 core proof

Lean 4 (core only, no Mathlib) proofs for the integer core of
DCLA-AI-64 v2.0: saturation bounds and idempotence, odd symmetry,
boundedness and identity region of `pw_tanh_q16`, uint64 Q16.16
complex word pack/unpack round-trip, and int64 MAC step bounds.

Scope: arithmetic core as defined in `DCLA64Proof.lean`. Training,
accuracy, and the Python/C99 implementations are outside the proof;
Python/C99 bit-exactness is checked by the parity test in `../`.

Build: `lake build`

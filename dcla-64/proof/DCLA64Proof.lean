/-!
# DCLA-AI-64 v2.0 — core proof (Lean 4, core only, no Mathlib)

Proofs about the integer core of `dcla_ai_64bit.py` / `dcla_ai_64bit.h`:
saturation bounds, the odd-symmetric piecewise-linear nonlinearity
`pw_tanh_q16`, and the uint64 Q16.16 complex word packing.

Scope: these theorems cover the arithmetic core as defined here.
Training, accuracy, and the C99/Python implementations themselves are
outside the proof; Python/C99 bit-exactness is checked by the parity test.
-/

namespace DCLA64

/-- Saturate `x` to `[lo, hi]` (mirrors `sat_int32` / `sat_int64`). -/
def sat (lo hi x : Int) : Int :=
  if x < lo then lo else if hi < x then hi else x

theorem sat_le_hi (hlo : lo ≤ hi) : sat lo hi x ≤ hi := by
  unfold sat
  split
  · exact hlo
  · split
    · omega
    · omega

theorem lo_le_sat (hlo : lo ≤ hi) : lo ≤ sat lo hi x := by
  unfold sat
  split
  · omega
  · split
    · exact hlo
    · omega

theorem sat_of_mem (h1 : lo ≤ x) (h2 : x ≤ hi) : sat lo hi x = x := by
  unfold sat
  rw [if_neg (by omega), if_neg (by omega)]

theorem sat_idempotent (hlo : lo ≤ hi) :
    sat lo hi (sat lo hi x) = sat lo hi x :=
  sat_of_mem (lo_le_sat hlo) (sat_le_hi hlo)

/-- Q16.16 unit. -/
def ONE : Int := 65536

/-- Piecewise-linear soft saturation on nonnegative input
(mirrors the `ax` branch of `pw_tanh_q16`). -/
def pwTanhPos (ax : Int) : Int :=
  if ax ≤ ONE then ax
  else if ax ≤ 2 * ONE then ONE + (ax - ONE) / 2
  else min (2 * ONE) (ONE + ONE / 2 + (ax - 2 * ONE) / 8)

/-- Odd-symmetric extension (mirrors `pw_tanh_q16`). -/
def pwTanh (x : Int) : Int :=
  if x < 0 then -pwTanhPos (-x) else pwTanhPos x

theorem pwTanh_odd : pwTanh (-x) = -pwTanh x := by
  unfold pwTanh
  by_cases hx : x < 0
  · rw [if_neg (by omega), if_pos hx]; simp
  · by_cases hx0 : x = 0
    · subst hx0; simp [pwTanhPos, ONE]
    · rw [if_pos (by omega), if_neg hx]; simp

theorem pwTanhPos_nonneg (h : 0 ≤ ax) : 0 ≤ pwTanhPos ax := by
  unfold pwTanhPos ONE
  split
  · exact h
  · split
    · omega
    · omega

theorem pwTanhPos_le (h : 0 ≤ ax) : pwTanhPos ax ≤ 2 * ONE := by
  unfold pwTanhPos ONE
  split
  · omega
  · split
    · omega
    · exact Int.min_le_left _ _

theorem pwTanh_abs_le : Int.natAbs (pwTanh x) ≤ 131072 := by
  unfold pwTanh
  split
  · have h1 := pwTanhPos_nonneg (show (0:Int) ≤ -x by omega)
    have h2 := pwTanhPos_le (show (0:Int) ≤ -x by omega)
    unfold ONE at h2
    omega
  · have h1 := pwTanhPos_nonneg (show (0:Int) ≤ x by omega)
    have h2 := pwTanhPos_le (show (0:Int) ≤ x by omega)
    unfold ONE at h2
    omega

theorem pwTanh_identity (h1 : -ONE ≤ x) (h2 : x ≤ ONE) :
    pwTanh x = x := by
  unfold pwTanh pwTanhPos ONE at *
  by_cases hx : x < 0
  · rw [if_pos hx, if_pos (by omega : -x ≤ 65536)]; omega
  · rw [if_neg hx, if_pos (by omega : x ≤ 65536)]

/-- Encode a signed 32-bit value as a natural in `[0, 2^32)`. -/
def encode32 (x : Int) : Nat := (x + 2147483648).toNat

/-- Decode a natural in `[0, 2^32)` back to a signed 32-bit value. -/
def decode32 (n : Nat) : Int := (n : Int) - 2147483648

theorem encode32_lt (h1 : -2147483648 ≤ x) (h2 : x ≤ 2147483647) :
    encode32 x < 4294967296 := by
  unfold encode32
  omega

theorem decode32_encode32 (h1 : -2147483648 ≤ x) (h2 : x ≤ 2147483647) :
    decode32 (encode32 x) = x := by
  unfold decode32 encode32
  omega

/-- Pack two Q16.16 components into one uint64 word
(mirrors `pack_c64`, up to the two's-complement offset). -/
def pack (re im : Int) : Nat :=
  encode32 re * 4294967296 + encode32 im

theorem pack_lt (hr1 : -2147483648 ≤ re) (hr2 : re ≤ 2147483647)
    (hi1 : -2147483648 ≤ im) (hi2 : im ≤ 2147483647) :
    pack re im < 18446744073709551616 := by
  unfold pack
  have hre := encode32_lt hr1 hr2
  have him := encode32_lt hi1 hi2
  have hle : encode32 re * 4294967296 + encode32 im
      ≤ 4294967295 * 4294967296 + 4294967295 := by
    apply Nat.add_le_add
    · exact Nat.mul_le_mul_right _ (by omega)
    · omega
  omega

theorem pack_unpack_re (hr1 : -2147483648 ≤ re) (hr2 : re ≤ 2147483647)
    (hi1 : -2147483648 ≤ im) (hi2 : im ≤ 2147483647) :
    decode32 (pack re im / 4294967296) = re := by
  unfold pack
  have hre := encode32_lt hr1 hr2
  have him := encode32_lt hi1 hi2
  have hdiv : (encode32 re * 4294967296 + encode32 im) / 4294967296
      = encode32 re := by
    rw [Nat.add_comm, Nat.mul_comm (encode32 re) 4294967296, Nat.add_mul_div_left _ _ (by omega),
      Nat.div_eq_of_lt him, Nat.zero_add]
  rw [hdiv]
  exact decode32_encode32 hr1 hr2

theorem pack_unpack_im (hr1 : -2147483648 ≤ re) (hr2 : re ≤ 2147483647)
    (hi1 : -2147483648 ≤ im) (hi2 : im ≤ 2147483647) :
    decode32 (pack re im % 4294967296) = im := by
  unfold pack
  have him := encode32_lt hi1 hi2
  have hmod : (encode32 re * 4294967296 + encode32 im) % 4294967296
      = encode32 im := by
    rw [Nat.add_comm, Nat.mul_comm (encode32 re) 4294967296, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt him]
  rw [hmod]
  exact decode32_encode32 hi1 hi2

/-- One saturated MAC accumulation step stays in int64 range. -/
theorem mac_step_bounded (acc prod : Int) :
    -9223372036854775808 ≤ sat (-9223372036854775808) 9223372036854775807 (acc + prod)
    ∧ sat (-9223372036854775808) 9223372036854775807 (acc + prod)
      ≤ 9223372036854775807 :=
  ⟨lo_le_sat (by omega), sat_le_hi (by omega)⟩

end DCLA64

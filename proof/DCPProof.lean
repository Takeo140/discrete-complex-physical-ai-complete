/-! Core proof for discrete-complex-physical-ai-complete (Lean 4, core only). Scope: arithmetic core invariants as defined here; training and accuracy are empirical and outside the proof. -/
namespace Proof

def clamp (lo hi x : Int) : Int := if x < lo then lo else if hi < x then hi else x
theorem clamp_le (h : lo ≤ hi) : clamp lo hi x ≤ hi := by unfold clamp; by_cases h1 : x < lo <;> by_cases h2 : hi < x <;> simp [h1, h2] <;> omega
theorem le_clamp (h : lo ≤ hi) : lo ≤ clamp lo hi x := by unfold clamp; by_cases h1 : x < lo <;> by_cases h2 : hi < x <;> simp [h1, h2] <;> omega
theorem clamp_idem (h : lo ≤ hi) : clamp lo hi (clamp lo hi x) = clamp lo hi x := by
  have h1 := le_clamp h (x:=x); have h2 := clamp_le h (x:=x); unfold clamp; rw [if_neg (by omega), if_neg (by omega)]

def pack (phase amp : Nat) : Nat := phase * 4 + amp
theorem pack_lt (hp : phase < 16) (ha : amp < 4) : pack phase amp < 64 := by unfold pack; omega
theorem pack_unpack_phase (ha : amp < 4) : pack phase amp / 4 = phase := by
  unfold pack; rw [Nat.add_comm, Nat.mul_comm phase 4, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt ha, Nat.zero_add]
theorem pack_unpack_amp (ha : amp < 4) : pack phase amp % 4 = amp := by
  unfold pack; rw [Nat.add_comm, Nat.mul_comm phase 4, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha]
theorem state_frame_len : 256 * 6 / 8 = 192 := by omega
theorem params_len : 16384 + 128 = 16512 := by omega

end Proof

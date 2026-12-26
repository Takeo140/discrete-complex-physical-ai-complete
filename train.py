"""External training & quantization pipeline for Discrete Complex Physical AI.

High-accuracy pipeline strictly targeting the fixed 16,532-byte DCP1 format:
- Node `ch * 8` receives direct current input u_ch(t) via input_map[ch] (zero lag)
  AND aggregates up to 32 learned cross-channel/delayed recurrent couplings from
  the unit's current and previous state buffers.
- Runs vectorized separable discrete coordinate ascent over (weight_phase,
  weight_amp, delay) AND output phase alignment directly against the exact
  integer quantizer (quantize_vector_int).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from model import (
    FAN_IN,
    INPUT_CHANNELS,
    IQ_LUT,
    OUTPUT_CHANNELS,
    PHASES,
    STATE_SIZE,
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    decode_weight,
    encode_weight,
)
from quantize import quantize_complex_symbol


def _symbol_to_complex(sym: Symbol) -> complex:
    if sym.amplitude == 0:
        return 0j
    angle = 2.0 * math.pi * sym.phase / PHASES
    return (sym.amplitude / 3.0) * complex(math.cos(angle), math.sin(angle))


def generate_coupled_wave_dataset(
    num_ticks: int = 160,
    seed: int = 42,
) -> Tuple[List[List[Symbol]], List[List[Symbol]]]:
    """Generate a deterministic 32-channel coupled physical wave next-step dataset."""
    rng = np.random.default_rng(seed)
    omega = np.array([1 + (ch % 3) for ch in range(INPUT_CHANNELS)], dtype=np.float64)
    phase0 = rng.uniform(0, 2.0 * math.pi, size=INPUT_CHANNELS)
    amps_base = np.array([1.0 + 0.5 * (ch % 3 == 0) + 0.3 * (ch % 2) for ch in range(INPUT_CHANNELS)])

    z_seq = np.zeros((num_ticks + 1, INPUT_CHANNELS), dtype=np.complex128)
    z = (amps_base / amps_base.max()) * np.exp(1j * phase0)
    for t in range(num_ticks + 1):
        z_seq[t] = z
        rot = np.exp(1j * (2.0 * math.pi * omega / PHASES))
        z_next = 0.85 * (rot * z) + 0.15 * np.roll(z, 1) * np.exp(1j * (2.0 * math.pi / PHASES))
        mag = np.abs(z_next)
        target_mag = 0.65 + 0.25 * np.sin(2.0 * math.pi * t / 32.0 + np.arange(INPUT_CHANNELS) * 0.2)
        z = np.where(mag > 1e-6, z_next / mag * target_mag, z_next)

    inputs: List[List[Symbol]] = []
    targets: List[List[Symbol]] = []
    for t in range(num_ticks):
        inputs.append([quantize_complex_symbol(complex(v), 1.0) for v in z_seq[t]])
        targets.append([quantize_complex_symbol(complex(v), 1.0) for v in z_seq[t + 1]])
    return inputs, targets


def evaluate_model(
    model: DiscreteComplexPhysicalAI,
    inputs: Sequence[Sequence[Symbol]],
    targets: Sequence[Sequence[Symbol]],
    warmup: int = 8,
) -> Dict[str, float]:
    """Evaluate exact symbol, exact phase, +/-1 phase, angular error, and amplitude MAE."""
    model.reset()
    exact_sym = 0
    exact_phase = 0
    near_phase = 0
    ang_err_sum = 0.0
    amp_err_sum = 0.0
    total = 0

    for t, (inp, tgt) in enumerate(zip(inputs, targets)):
        out = model.step(inp)
        if t < warmup:
            continue
        for o, g in zip(out, tgt):
            total += 1
            if o.code == g.code:
                exact_sym += 1
            diff = abs(o.phase - g.phase)
            circ = min(diff, PHASES - diff)
            if circ == 0:
                exact_phase += 1
            if circ <= 1:
                near_phase += 1
            ang_err_sum += circ * (360.0 / PHASES)
            amp_err_sum += abs(o.amplitude - g.amplitude)

    denom = max(1, total)
    return {
        "samples": float(total),
        "exact_symbol_acc": round(exact_sym / denom, 4),
        "exact_phase_acc": round(exact_phase / denom, 4),
        "phase_within_1bin_acc": round(near_phase / denom, 4),
        "mean_angular_error_deg": round(ang_err_sum / denom, 2),
        "amplitude_mae": round(amp_err_sum / denom, 4),
    }


_LUT_I = np.array([IQ_LUT[c][0] for c in range(64)], dtype=np.int32)
_LUT_Q = np.array([IQ_LUT[c][1] for c in range(64)], dtype=np.int32)


def _quantize_batch_int(acc_i: np.ndarray, acc_q: np.ndarray, gain_shift: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized exact replica of quantize_vector_int."""
    ai_64 = acc_i.astype(np.int64)
    aq_64 = acc_q.astype(np.int64)
    mag_sq = ai_64 * ai_64 + aq_64 * aq_64
    t0 = np.int64(128 << gain_shift)
    t1 = np.int64(384 << gain_shift)
    t2 = np.int64(640 << gain_shift)
    amp = np.zeros_like(acc_i, dtype=np.int32)
    amp = np.where(mag_sq >= t0 * t0, 1, amp)
    amp = np.where(mag_sq >= t1 * t1, 2, amp)
    amp = np.where(mag_sq >= t2 * t2, 3, amp)

    abs_i = np.abs(ai_64)
    abs_q = np.abs(aq_64)
    sq = abs_q << 20
    s = np.full_like(acc_i, 4, dtype=np.int32)
    s = np.where(sq < abs_i * 5271548, 3, s)
    s = np.where(sq < abs_i * 1569305, 2, s)
    s = np.where(sq < abs_i * 700636, 1, s)
    s = np.where(sq < abs_i * 208575, 0, s)

    phase = np.where(
        acc_i >= 0,
        np.where(acc_q >= 0, s, (16 - s) & 0x0F),
        np.where(acc_q >= 0, (8 - s) & 0x0F, (8 + s) & 0x0F),
    )
    phase = np.where(amp == 0, 0, phase)
    return phase, amp


def _score_channel(pred_p: np.ndarray, pred_a: np.ndarray, tgt_p: np.ndarray, tgt_a: np.ndarray) -> float:
    diff = np.abs(pred_p - tgt_p)
    circ = np.minimum(diff, PHASES - diff)
    exact_p = np.mean(circ == 0)
    near_p = np.mean(circ <= 1)
    exact_s = np.mean((circ == 0) & (pred_a == tgt_a))
    amp_mae = np.mean(np.abs(pred_a - tgt_a))
    return float(0.50 * exact_s + 0.30 * exact_p + 0.15 * near_p - 0.15 * amp_mae)


def _optimize_fused_node(
    ch: int,
    direct_p: np.ndarray,
    direct_a: np.ndarray,
    echo_curr_p: np.ndarray,
    echo_curr_a: np.ndarray,
    echo_prev_p: np.ndarray,
    echo_prev_a: np.ndarray,
    tgt_p: np.ndarray,
    tgt_a: np.ndarray,
    gain_shift: int,
    rounds: int = 3,
) -> Tuple[int, List[int], List[int], int]:
    """Optimize fused node `ch * 8`: direct u_ch(t) + sparse recurrent coupling."""
    T = len(tgt_p)
    neighbor = (ch - 1) % INPUT_CHANNELS

    # Candidate direct input weight (phase=0..15, amp=5..7)
    best_score = -1e9
    best_in_w = encode_weight(0, 7, 0)
    best_out_r = 0

    for w_in_amp in (6, 7):
        ci = _LUT_I[(direct_p << 2) | direct_a] * w_in_amp
        cq = _LUT_Q[(direct_p << 2) | direct_a] * w_in_amp
        pp, pa = _quantize_batch_int(ci, cq, gain_shift)
        for r in range(PHASES):
            rp = np.where(pa == 0, 0, (pp + r) & 0x0F)
            sc = _score_channel(rp, pa, tgt_p, tgt_a)
            if sc > best_score:
                best_score = sc
                best_in_w = encode_weight(0, w_in_amp, 0)
                best_out_r = r

    # Active recurrent coupling slots use clean echo nodes `src_ch * 8 + 1` (never polluted)
    rec_sources = [ch * 8 + 1, neighbor * 8 + 1, ((ch + 1) % INPUT_CHANNELS) * 8 + 1]
    while len(rec_sources) < FAN_IN:
        rec_sources.append(ch * 8 + 1)
    rec_weights = [0] * FAN_IN

    def _slot_iq(s_idx: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
        wp, wa, dl = decode_weight(w)
        if wa == 0:
            return np.zeros(T, dtype=np.int32), np.zeros(T, dtype=np.int32)
        src_ch = rec_sources[s_idx] // 8
        sp = echo_prev_p[:, src_ch] if dl else echo_curr_p[:, src_ch]
        sa = echo_prev_a[:, src_ch] if dl else echo_curr_a[:, src_ch]
        code = (((sp + wp) & 0x0F) << 2) | sa
        return _LUT_I[code] * wa, _LUT_Q[code] * wa

    in_wp, in_wa, _ = decode_weight(best_in_w)
    base_in_i = _LUT_I[(((direct_p + in_wp) & 0x0F) << 2) | direct_a] * in_wa
    base_in_q = _LUT_Q[(((direct_p + in_wp) & 0x0F) << 2) | direct_a] * in_wa

    slot_i = [np.zeros(T, dtype=np.int32) for _ in range(3)]
    slot_q = [np.zeros(T, dtype=np.int32) for _ in range(3)]
    total_i = base_in_i.copy()
    total_q = base_in_q.copy()

    # Optimize the 3 physical coupling slots (self, prev-neighbor, next-neighbor)
    for _ in range(rounds):
        improved = False
        for s in range(3):
            src_ch = rec_sources[s] // 8
            rem_i = total_i - slot_i[s]
            rem_q = total_q - slot_q[s]
            best_w = rec_weights[s]
            best_si, best_sq = slot_i[s], slot_q[s]

            for dl in (0, 1):
                sp = echo_prev_p[:, src_ch] if dl else echo_curr_p[:, src_ch]
                sa = echo_prev_a[:, src_ch] if dl else echo_curr_a[:, src_ch]
                for wp in range(PHASES):
                    code = (((sp + wp) & 0x0F) << 2) | sa
                    ui, uq = _LUT_I[code], _LUT_Q[code]
                    for wa in (0, 1, 2, 3, 4):
                        if wa == 0:
                            ci = np.zeros(T, dtype=np.int32)
                            cq = np.zeros(T, dtype=np.int32)
                        else:
                            ci = ui * wa
                            cq = uq * wa
                        pp, pa = _quantize_batch_int(rem_i + ci, rem_q + cq, gain_shift)
                        rp = np.where(pa == 0, 0, (pp + best_out_r) & 0x0F)
                        sc = _score_channel(rp, pa, tgt_p, tgt_a)
                        if sc > best_score + 1e-6:
                            best_score = sc
                            best_w = encode_weight(wp, wa, dl) if wa > 0 else 0
                            best_si, best_sq = ci, cq
                            improved = True
            if best_w != rec_weights[s]:
                rec_weights[s] = best_w
                slot_i[s], slot_q[s] = best_si, best_sq
                total_i = rem_i + best_si
                total_q = rem_q + best_sq

        # Re-check best output rotation
        pp, pa = _quantize_batch_int(total_i, total_q, gain_shift)
        for r in range(PHASES):
            rp = np.where(pa == 0, 0, (pp + r) & 0x0F)
            sc = _score_channel(rp, pa, tgt_p, tgt_a)
            if sc > best_score + 1e-6:
                best_score = sc
                best_out_r = r
                improved = True

        if not improved:
            break

    return best_in_w, rec_sources, rec_weights, best_out_r


def train_coupled_wave_model(
    train_ticks: int = 128,
    test_ticks: int = 64,
    seed: int = 42,
    refine_rounds: int = 2,
) -> Tuple[Parameters, Dict[str, object]]:
    """Train a high-accuracy 256-state DCP1 model strictly using exact integer inference."""
    all_inputs, all_targets = generate_coupled_wave_dataset(train_ticks + test_ticks, seed=seed)
    train_in, train_tgt = all_inputs[:train_ticks], all_targets[:train_ticks]
    test_in, test_tgt = all_inputs[train_ticks:], all_targets[train_ticks:]

    gain_shift = 3  # Exact 1:1 amplitude preservation with w_in_amp = 7 (1->1, 2->2, 3->3)
    warmup = 8

    # First build a pure echo layer on node `ch * 8 + 1` (receives u_ch(t) with weight 7)
    # Wait: each input channel maps to only 1 target in DCP1 input_map!
    # So echo node `ch * 8 + 1` simply copies `ch * 8` from `current` with weight 7 (delay=0),
    # giving us a clean 1-tick/2-tick delayed history while `ch * 8` receives direct u_ch(t)!
    sources = [[i] * FAN_IN for i in range(STATE_SIZE)]
    weights = [[0] * FAN_IN for _ in range(STATE_SIZE)]
    input_map = [(ch * 8, encode_weight(0, 7, 0)) for ch in range(INPUT_CHANNELS)]
    output_map = [(ch * 8, encode_weight(0, 1, 0)) for ch in range(OUTPUT_CHANNELS)]

    for ch in range(INPUT_CHANNELS):
        echo_node = ch * 8 + 1
        sources[echo_node][0] = ch * 8
        weights[echo_node][0] = encode_weight(0, 7, 0)

    init_params = Parameters(
        sources=sources,
        weights=weights,
        input_map=input_map,
        output_map=output_map,
        gain_shift=gain_shift,
    )
    pre_metrics = evaluate_model(
        DiscreteComplexPhysicalAI(init_params, use_int_quantizer=True), test_in, test_tgt
    )

    # Probe exact internal states on training sequence
    probe = DiscreteComplexPhysicalAI(init_params, use_int_quantizer=True)
    probe.reset()
    n = train_ticks - warmup
    direct_p = np.zeros((n, INPUT_CHANNELS), dtype=np.int32)
    direct_a = np.zeros((n, INPUT_CHANNELS), dtype=np.int32)
    echo_curr_p = np.zeros((n, INPUT_CHANNELS), dtype=np.int32)
    echo_curr_a = np.zeros((n, INPUT_CHANNELS), dtype=np.int32)
    echo_prev_p = np.zeros((n, INPUT_CHANNELS), dtype=np.int32)
    echo_prev_a = np.zeros((n, INPUT_CHANNELS), dtype=np.int32)
    tgt_p = np.array([[s.phase for s in row] for row in train_tgt[warmup:]], dtype=np.int32)
    tgt_a = np.array([[s.amplitude for s in row] for row in train_tgt[warmup:]], dtype=np.int32)

    prev_state = probe.state_codes
    for t, inp in enumerate(train_in):
        curr_state = probe.state_codes
        if t >= warmup:
            idx = t - warmup
            for ch in range(INPUT_CHANNELS):
                direct_p[idx, ch] = inp[ch].phase
                direct_a[idx, ch] = inp[ch].amplitude
                c_code = curr_state[ch * 8 + 1]
                p_code = prev_state[ch * 8 + 1]
                echo_curr_p[idx, ch] = c_code >> 2
                echo_curr_a[idx, ch] = c_code & 0b11
                echo_prev_p[idx, ch] = p_code >> 2
                echo_prev_a[idx, ch] = p_code & 0b11
        prev_state = curr_state
        probe.step(inp)

    # Optimize each channel's fused node `ch * 8` independently
    opt_sources = [list(r) for r in sources]
    opt_weights = [list(r) for r in weights]
    opt_input_map: List[Tuple[int, int]] = []
    opt_output_map: List[Tuple[int, int]] = []

    for ch in range(OUTPUT_CHANNELS):
        in_w, r_src, r_w, out_r = _optimize_fused_node(
            ch,
            direct_p[:, ch],
            direct_a[:, ch],
            echo_curr_p,
            echo_curr_a,
            echo_prev_p,
            echo_prev_a,
            tgt_p[:, ch],
            tgt_a[:, ch],
            gain_shift=gain_shift,
            rounds=refine_rounds,
        )
        opt_input_map.append((ch * 8, in_w))
        opt_sources[ch * 8] = r_src
        opt_weights[ch * 8] = r_w
        opt_output_map.append((ch * 8, encode_weight(out_r, 1, 0)))

    final_params = Parameters(
        sources=opt_sources,
        weights=opt_weights,
        input_map=opt_input_map,
        output_map=opt_output_map,
        gain_shift=gain_shift,
    )
    post_metrics = evaluate_model(
        DiscreteComplexPhysicalAI(final_params, use_int_quantizer=True), test_in, test_tgt
    )
    baseline = evaluate_model(
        DiscreteComplexPhysicalAI(Parameters.empty(), use_int_quantizer=True), test_in, test_tgt
    )

    metrics: Dict[str, object] = {
        "task": "coupled_wave_next_step_prediction",
        "train_ticks": train_ticks,
        "test_ticks": test_ticks,
        "gain_shift": final_params.gain_shift,
        "crc32": f"0x{final_params.crc32():08x}",
        "active_connections": sum(1 for row in final_params.weights for w in row if (w >> 4) & 7),
        "baseline_test": baseline,
        "quantized_test": pre_metrics,
        "refined_test": post_metrics,
    }
    return final_params, metrics


def build_trained_test_vectors(params: Parameters, ticks: int = 8, seed: int = 42) -> dict:
    inputs, _ = generate_coupled_wave_dataset(ticks, seed=seed)
    model = DiscreteComplexPhysicalAI(params, use_int_quantizer=True)
    init = [0] * STATE_SIZE
    model.reset(init)
    records = []
    for t in range(ticks):
        in_codes = [s.code for s in inputs[t]]
        out_codes = [s.code for s in model.step(in_codes)]
        records.append(
            {
                "tick": t,
                "inputs": in_codes,
                "outputs": out_codes,
                "state_sha256": hashlib.sha256(bytes(model.state_codes)).hexdigest(),
            }
        )
    return {
        "format": "discrete-complex-physical-ai-test-vectors",
        "version": 1,
        "initial_state": init,
        "ticks": records,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train a high-accuracy Discrete Complex Physical AI model.")
    parser.add_argument("--train-ticks", type=int, default=128)
    parser.add_argument("--test-ticks", type=int, default=64)
    parser.add_argument("--refine-rounds", type=int, default=2)
    parser.add_argument("--out-prefix", default="trained", help="Output filename stem under params/")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    params_dir = root / "params"
    params_dir.mkdir(exist_ok=True)

    params, metrics = train_coupled_wave_model(
        train_ticks=args.train_ticks,
        test_ticks=args.test_ticks,
        refine_rounds=args.refine_rounds,
    )
    dcp_path = params_dir / f"{args.out_prefix}.dcp"
    json_path = params_dir / f"{args.out_prefix}.json"
    vec_path = root / f"test_vectors_{args.out_prefix}.json"

    params.save(dcp_path)
    params.save_json(json_path)
    vec_path.write_text(
        json.dumps(build_trained_test_vectors(params), indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"wrote {dcp_path} ({dcp_path.stat().st_size} bytes)")
    print(f"wrote {json_path}")
    print(f"wrote {vec_path}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

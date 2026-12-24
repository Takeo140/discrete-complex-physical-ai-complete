"""External training & quantization pipeline for Discrete Complex Physical AI.

Trains a continuous complex-valued recurrent model on a physical wave / coupled
oscillator prediction task using NumPy, prunes each state row to fan_in=32,
quantizes weights to the 1-byte DCP1 format, calibrates gain_shift, aligns
output readouts, and optionally runs discrete post-quantization refinement.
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
    OUTPUT_CHANNELS,
    PHASES,
    STATE_SIZE,
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    decode_weight,
    encode_weight,
)
from quantize import auto_gain_shift, build_parameters_from_matrices, quantize_complex_symbol


def _symbol_to_complex(sym: Symbol) -> complex:
    if sym.amplitude == 0:
        return 0j
    angle = 2.0 * math.pi * sym.phase / PHASES
    return (sym.amplitude / 3.0) * complex(math.cos(angle), math.sin(angle))


def generate_coupled_wave_dataset(
    num_ticks: int = 160,
    seed: int = 42,
) -> Tuple[List[List[Symbol]], List[List[Symbol]]]:
    """Generate a deterministic 32-channel coupled physical wave next-step dataset.

    Inputs u(t) are 32 complex oscillator channels. Targets y(t) are the next-step
    coupled physical states u(t+1), where each channel rotates by its natural
    frequency and couples weakly to its immediate neighbor.
    """
    rng = np.random.default_rng(seed)
    # Integer phase steps per tick so the underlying physics is clean and learnable
    # Channels 0..31 rotate at 1, 2, or 3 phase bins per tick depending on group
    omega = np.array([1 + (ch % 3) for ch in range(INPUT_CHANNELS)], dtype=np.float64)
    phase0 = rng.uniform(0, 2.0 * math.pi, size=INPUT_CHANNELS)
    amps_base = np.array([1.0 + 0.5 * (ch % 3 == 0) + 0.3 * (ch % 2) for ch in range(INPUT_CHANNELS)])

    # Continuous complex state evolution
    z_seq = np.zeros((num_ticks + 1, INPUT_CHANNELS), dtype=np.complex128)
    z = (amps_base / amps_base.max()) * np.exp(1j * phase0)
    for t in range(num_ticks + 1):
        z_seq[t] = z
        rot = np.exp(1j * (2.0 * math.pi * omega / PHASES))
        z_next = 0.85 * (rot * z) + 0.15 * np.roll(z, 1) * np.exp(1j * (2.0 * math.pi / PHASES))
        # Soft amplitude stabilization around realistic sensor range [0.35, 1.0]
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


def _align_output_map(
    params: Parameters,
    train_inputs: Sequence[Sequence[Symbol]],
    train_targets: Sequence[Sequence[Symbol]],
    warmup: int = 8,
) -> Parameters:
    """Align each output channel's (source_state, phase_rotation) on training states."""
    model = DiscreteComplexPhysicalAI(params)
    model.reset()
    state_history: List[List[int]] = []
    target_history: List[Sequence[Symbol]] = []
    for t, (inp, tgt) in enumerate(zip(train_inputs, train_targets)):
        model.step(inp)
        if t >= warmup:
            state_history.append(model.state_codes)
            target_history.append(tgt)

    # Candidate sources: focus on each channel's block and global best
    new_output_map: List[Tuple[int, int]] = []
    T = len(state_history)
    state_arr = np.array(state_history, dtype=np.int32)  # (T, 256)
    s_phase = state_arr >> 2
    s_amp = state_arr & 0b11

    for ch in range(OUTPUT_CHANNELS):
        t_phase = np.array([row[ch].phase for row in target_history], dtype=np.int32)
        t_amp = np.array([row[ch].amplitude for row in target_history], dtype=np.int32)

        best_score = -1.0
        best_pair = (ch * 8, encode_weight(0, 1, 0))
        for src in range(STATE_SIZE):
            sp = s_phase[:, src]
            sa = s_amp[:, src]
            amp_match = 1.0 - np.mean(np.abs(sa - t_amp)) / 3.0
            # Try all 16 phase offsets
            for rot in range(PHASES):
                pred_p = (sp + rot) & 0x0F
                diff = np.abs(pred_p - t_phase)
                circ = np.minimum(diff, PHASES - diff)
                near = np.mean(circ <= 1)
                exact = np.mean(circ == 0)
                score = 0.55 * exact + 0.30 * near + 0.15 * amp_match
                if score > best_score:
                    best_score = score
                    best_pair = (src, encode_weight(rot, 1, 0))
        new_output_map.append(best_pair)

    return Parameters(
        sources=params.sources,
        weights=params.weights,
        input_map=params.input_map,
        output_map=new_output_map,
        gain_shift=params.gain_shift,
    )


def _refine_discrete_weights(
    params: Parameters,
    train_inputs: Sequence[Sequence[Symbol]],
    train_targets: Sequence[Sequence[Symbol]],
    warmup: int = 8,
    rounds: int = 2,
) -> Parameters:
    """Coordinate local search on active output-source weights using exact integer inference."""
    best = Parameters(
        sources=[list(r) for r in params.sources],
        weights=[list(r) for r in params.weights],
        input_map=list(params.input_map),
        output_map=list(params.output_map),
        gain_shift=params.gain_shift,
    )
    def _score(p: Parameters) -> float:
        m = evaluate_model(DiscreteComplexPhysicalAI(p), train_inputs, train_targets, warmup=warmup)
        return 0.55 * m["exact_phase_acc"] + 0.30 * m["phase_within_1bin_acc"] + 0.15 * m["exact_symbol_acc"]

    best_score = _score(best)
    # Focus refinement on the primary state element driving each output channel
    out_sources = sorted({src for src, _w in best.output_map})
    for _ in range(rounds):
        improved = False
        for row_idx in out_sources:
            row_w = best.weights[row_idx]
            for slot in range(FAN_IN):
                phase, amp, delay = decode_weight(row_w[slot])
                if amp == 0:
                    continue
                orig_w = row_w[slot]
                best_w = orig_w
                for dp in (-1, 1):
                    cand_w = encode_weight((phase + dp) & 0x0F, amp, delay)
                    row_w[slot] = cand_w
                    sc = _score(best)
                    if sc > best_score + 1e-6:
                        best_score = sc
                        best_w = cand_w
                        improved = True
                row_w[slot] = best_w
        if not improved:
            break
    return best


def train_coupled_wave_model(
    train_ticks: int = 128,
    test_ticks: int = 64,
    ridge_lambda: float = 1e-2,
    seed: int = 42,
    refine_rounds: int = 2,
) -> Tuple[Parameters, Dict[str, object]]:
    """Train a 256-state DCP1 model on the coupled physical wave benchmark."""
    all_inputs, all_targets = generate_coupled_wave_dataset(train_ticks + test_ticks, seed=seed)
    train_in, train_tgt = all_inputs[:train_ticks], all_targets[:train_ticks]
    test_in, test_tgt = all_inputs[train_ticks:], all_targets[train_ticks:]

    # Build continuous complex input/target trajectories
    U = np.array([[_symbol_to_complex(s) for s in row] for row in train_in], dtype=np.complex128)
    Y = np.array([[_symbol_to_complex(s) for s in row] for row in train_tgt], dtype=np.complex128)

    # Fit coupled complex linear dynamics: Y(t) ≈ U(t) @ A_curr^T + U(t-1) @ A_prev^T
    X_curr = U[1:]        # (T-1, 32)
    X_prev = U[:-1]       # (T-1, 32)
    X = np.concatenate([X_curr, X_prev], axis=1)  # (T-1, 64)
    T_tgt = Y[1:]         # (T-1, 32)

    gram = X.conj().T @ X + ridge_lambda * np.eye(2 * INPUT_CHANNELS, dtype=np.complex128)
    rhs = X.conj().T @ T_tgt
    coeff = np.linalg.solve(gram, rhs).T  # (32, 64)
    A_curr = coeff[:, :INPUT_CHANNELS]    # (32, 32)
    A_prev = coeff[:, INPUT_CHANNELS:]    # (32, 32)

    # Embed the 32-channel learned dynamics into the 256-state standard unit:
    # Each channel ch owns an 8-element block starting at base = ch * 8.
    # Element (ch * 8 + 0) directly receives external input u_ch(t).
    # Element (ch * 8 + 4) aggregates the learned recurrent prediction for y_ch(t).
    w_curr = np.zeros((STATE_SIZE, STATE_SIZE), dtype=np.complex128)
    w_prev = np.zeros((STATE_SIZE, STATE_SIZE), dtype=np.complex128)

    for ch in range(INPUT_CHANNELS):
        in_node = ch * 8
        pred_node = ch * 8 + 4
        # Input echo buffer so both current and 1-tick-delayed states are available
        w_curr[in_node, in_node] = 0.0
        for src_ch in range(INPUT_CHANNELS):
            src_node = src_ch * 8
            w_curr[pred_node, src_node] = A_curr[ch, src_ch]
            w_prev[pred_node, src_node] = A_prev[ch, src_ch]
        # Auxiliary spatial smoothing / neighbor coupling nodes in the block
        for offset in (1, 2, 3, 5, 6, 7):
            node = ch * 8 + offset
            w_curr[node, in_node] = 0.7 * np.exp(1j * (2.0 * math.pi * offset / PHASES))
            w_curr[node, pred_node] = 0.3

    # Map each input channel to its dedicated input buffer node (strong weight amp=6)
    input_map = [(ch * 8, encode_weight(0, 6, 0)) for ch in range(INPUT_CHANNELS)]
    output_map = [(ch * 8 + 4, encode_weight(0, 1, 0)) for ch in range(OUTPUT_CHANNELS)]

    # Quantize continuous complex matrices to top-32 sparse DCP1 weights
    params = build_parameters_from_matrices(
        w_curr.tolist(),
        w_prev.tolist(),
        input_map=input_map,
        output_map=output_map,
        gain_shift=0,
    )

    # Calibrate gain_shift on training inputs
    best_shift = auto_gain_shift(params, train_in[:48], target_mean_amp=1.9)
    params = Parameters(
        sources=params.sources,
        weights=params.weights,
        input_map=params.input_map,
        output_map=params.output_map,
        gain_shift=best_shift,
    )

    # Align output readouts directly on discrete states
    params = _align_output_map(params, train_in, train_tgt)
    pre_refine = evaluate_model(DiscreteComplexPhysicalAI(params), test_in, test_tgt)

    # Optional discrete coordinate refinement
    if refine_rounds > 0:
        params = _refine_discrete_weights(params, train_in, train_tgt, rounds=refine_rounds)
    post_refine = evaluate_model(DiscreteComplexPhysicalAI(params), test_in, test_tgt)

    # Baseline (untrained empty model)
    baseline = evaluate_model(DiscreteComplexPhysicalAI(Parameters.empty()), test_in, test_tgt)

    metrics: Dict[str, object] = {
        "task": "coupled_wave_next_step_prediction",
        "train_ticks": train_ticks,
        "test_ticks": test_ticks,
        "gain_shift": params.gain_shift,
        "crc32": f"0x{params.crc32():08x}",
        "baseline_test": baseline,
        "quantized_test": pre_refine,
        "refined_test": post_refine,
    }
    return params, metrics


def build_trained_test_vectors(params: Parameters, ticks: int = 8, seed: int = 42) -> dict:
    inputs, _ = generate_coupled_wave_dataset(ticks, seed=seed)
    model = DiscreteComplexPhysicalAI(params)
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
    parser = argparse.ArgumentParser(description="Train a Discrete Complex Physical AI model.")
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

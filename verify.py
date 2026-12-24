"""Stability, boundedness, bit-exactness, and hardware-parity verifier (SPEC 10, 12)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from model import (
    INPUT_CHANNELS,
    PHASES,
    STATE_SIZE,
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    quantize_vector,
    quantize_vector_int,
)


def _check_quantizer_parity() -> Dict[str, object]:
    mismatches = 0
    total = 0
    for shift in (0, 2, 4):
        for i_val in range(-1024, 1025, 128):
            for q_val in range(-1024, 1025, 128):
                a = quantize_vector(i_val, q_val, shift)
                b = quantize_vector_int(i_val, q_val, shift)
                total += 1
                if a != b:
                    mismatches += 1
    return {"checked": total, "mismatches": mismatches, "exact": mismatches == 0}


def verify_model(
    param_path: Path,
    test_vectors_path: Optional[Path] = None,
    zero_ticks: int = 128,
    perturb_ticks: int = 32,
) -> Dict[str, object]:
    """Run integrity, bit-exact test-vector, boundedness, and stability checks."""
    params = Parameters.load(param_path)
    params.validate()
    file_size = param_path.stat().st_size

    result: Dict[str, object] = {
        "param_file": str(param_path),
        "file_size_bytes": file_size,
        "gain_shift": params.gain_shift,
        "crc32": f"0x{params.crc32():08x}",
        "active_connections": sum(1 for row in params.weights for w in row if (w >> 4) & 0x07),
        "total_connection_slots": STATE_SIZE * len(params.weights[0]),
    }

    # 1. Pure-integer quantizer parity check
    result["int_quantizer_parity"] = _check_quantizer_parity()

    # 2. Test vectors (bit-exact check for both float atan2 and pure-int quantizers)
    if test_vectors_path is not None and test_vectors_path.exists():
        tv = json.loads(test_vectors_path.read_text(encoding="utf-8"))
        m_std = DiscreteComplexPhysicalAI(params, use_int_quantizer=False)
        m_int = DiscreteComplexPhysicalAI(params, use_int_quantizer=True)
        m_std.reset(tv["initial_state"])
        m_int.reset(tv["initial_state"])
        std_ok = True
        int_ok = True
        for entry in tv["ticks"]:
            out_s = [s.code for s in m_std.step(entry["inputs"])]
            sha_s = hashlib.sha256(bytes(m_std.state_codes)).hexdigest()
            if out_s != entry["outputs"] or sha_s != entry["state_sha256"]:
                std_ok = False
            out_i = [s.code for s in m_int.step(entry["inputs"])]
            sha_i = hashlib.sha256(bytes(m_int.state_codes)).hexdigest()
            if out_i != entry["outputs"] or sha_i != entry["state_sha256"]:
                int_ok = False
        result["test_vectors"] = {
            "file": str(test_vectors_path),
            "ticks": len(tv["ticks"]),
            "reference_exact": std_ok,
            "int_quantizer_exact": int_ok,
        }

    # 3. Zero-input boundedness & amplitude distribution
    model = DiscreteComplexPhysicalAI(params)
    init = [Symbol((i * 3) % PHASES, 1 + (i % 3)) for i in range(STATE_SIZE)]
    model.reset(init)
    zero_in = [Symbol(0, 0)] * INPUT_CHANNELS
    bounds_ok = True
    amp_hist = [0, 0, 0, 0]
    for _ in range(zero_ticks):
        outputs = model.step(zero_in)
        for s in model.state:
            if not (0 <= s.phase < PHASES and 0 <= s.amplitude <= 3):
                bounds_ok = False
            amp_hist[s.amplitude] += 1
        for o in outputs:
            if not (0 <= o.phase < PHASES and 0 <= o.amplitude <= 3):
                bounds_ok = False
    total_samples = max(1, zero_ticks * STATE_SIZE)
    result["boundedness"] = {
        "ticks": zero_ticks,
        "all_in_bounds": bounds_ok,
        "amplitude_distribution": {str(k): round(v / total_samples, 4) for k, v in enumerate(amp_hist)},
        "final_active_elements": sum(1 for s in model.state if s.amplitude > 0),
        "final_mean_amplitude": round(sum(s.amplitude for s in model.state) / STATE_SIZE, 4),
    }

    # 4. Single-symbol perturbation sensitivity
    base = DiscreteComplexPhysicalAI(params)
    pert = DiscreteComplexPhysicalAI(params)
    base.reset(init)
    init_p = list(init)
    init_p[0] = Symbol((init_p[0].phase + 1) % PHASES, init_p[0].amplitude)
    pert.reset(init_p)
    diffs: List[int] = []
    for t in range(perturb_ticks):
        inp = [Symbol((t + ch) % PHASES, 1 + (ch % 2)) for ch in range(INPUT_CHANNELS)]
        base.step(inp)
        pert.step(inp)
        diff_count = sum(1 for a, b in zip(base.state_codes, pert.state_codes) if a != b)
        diffs.append(diff_count)
    result["perturbation"] = {
        "ticks": perturb_ticks,
        "initial_diff": 1,
        "final_diff": diffs[-1] if diffs else 0,
        "max_diff": max(diffs) if diffs else 0,
        "fraction_changed_final": round((diffs[-1] if diffs else 0) / STATE_SIZE, 4),
    }

    # Overall status
    tv_ok = True
    if "test_vectors" in result:
        tv_info = result["test_vectors"]
        assert isinstance(tv_info, dict)
        tv_ok = bool(tv_info["reference_exact"])
    result["passed"] = bool(bounds_ok and tv_ok)
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Verify Discrete Complex Physical AI parameters.")
    parser.add_argument("params", nargs="?", default="params/example.dcp", help="Path to .dcp parameter file")
    parser.add_argument("--vectors", default="test_vectors.json", help="Path to test_vectors.json")
    parser.add_argument("--report", default="", help="Optional path to write JSON verification report")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    param_path = Path(args.params)
    if not param_path.is_absolute():
        param_path = root / param_path
    vectors_path = Path(args.vectors) if args.vectors else None
    if vectors_path is not None and not vectors_path.is_absolute():
        vectors_path = root / vectors_path

    report = verify_model(param_path, vectors_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        report_path = Path(args.report)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

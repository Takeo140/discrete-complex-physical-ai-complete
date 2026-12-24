"""Convert continuous complex models learned outside into order parameters."""

from __future__ import annotations

import cmath
import math
from typing import Iterable, List, Sequence, Tuple

from model import (
    FAN_IN,
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    STATE_SIZE,
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    SymbolLike,
    encode_weight,
)


def _nearest_phase(value: complex) -> int:
    angle = cmath.phase(value)
    return int(math.floor(angle / (2.0 * math.pi) * 16.0 + 0.5)) % 16


def quantize_complex_symbol(value: complex, max_amplitude: float = 1.0) -> Symbol:
    if max_amplitude <= 0:
        raise ValueError("max_amplitude must be positive")
    ratio = abs(value) / max_amplitude
    if ratio < 0.125:
        return Symbol(0, 0)
    amplitude = max(1, min(3, int(math.floor(ratio * 3.0 + 0.5))))
    return Symbol(_nearest_phase(value), amplitude)


def quantize_weight(value: complex, max_amplitude: float = 1.0, delay: int = 0) -> int:
    if max_amplitude <= 0:
        raise ValueError("max_amplitude must be positive")
    if abs(value) == 0:
        return 0
    amplitude = max(
        1,
        min(7, int(math.floor(abs(value) / max_amplitude * 7.0 + 0.5))),
    )
    return encode_weight(_nearest_phase(value), amplitude, delay)


def quantize_matrix(
    matrix: Sequence[Sequence[complex]],
    fan_in: int = FAN_IN,
    delay_matrix: Sequence[Sequence[bool]] | None = None,
    max_amplitude: float | None = None,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Select the strongest connections in each row and quantize them.

    The continuous matrix may be produced by any external training process.
    This function is the boundary between outside learning and the fixed
    discrete inference format.
    """

    if fan_in <= 0:
        raise ValueError("fan_in must be positive")
    rows = [list(row) for row in matrix]
    if not rows:
        return [], []
    width = len(rows[0])
    if width > 256:
        raise ValueError("source indices must fit in one byte")
    if any(len(row) != width for row in rows):
        raise ValueError("matrix rows must have the same width")
    if delay_matrix is not None:
        if len(delay_matrix) != len(rows) or any(
            len(row) != width for row in delay_matrix
        ):
            raise ValueError("delay_matrix must match matrix shape")
    if max_amplitude is None:
        max_amplitude = max((abs(value) for row in rows for value in row), default=0.0)
        if max_amplitude == 0:
            max_amplitude = 1.0

    all_sources: List[List[int]] = []
    all_weights: List[List[int]] = []
    for row_index, row in enumerate(rows):
        ranked = sorted(range(width), key=lambda index: (-abs(row[index]), index))
        selected = sorted(ranked[:fan_in])
        sources = list(selected)
        weights = [
            quantize_weight(
                row[source],
                max_amplitude=max_amplitude,
                delay=1 if delay_matrix is not None and delay_matrix[row_index][source] else 0,
            )
            for source in selected
        ]
        padding_source = row_index if row_index < 256 else 0
        while len(sources) < fan_in:
            sources.append(padding_source)
            weights.append(0)
        all_sources.append(sources[:fan_in])
        all_weights.append(weights[:fan_in])
    return all_sources, all_weights


def build_parameters_from_matrices(
    w_curr: Sequence[Sequence[complex]],
    w_prev: Sequence[Sequence[complex]] | None = None,
    input_map: Sequence[Tuple[int, int]] | None = None,
    output_map: Sequence[Tuple[int, int]] | None = None,
    gain_shift: int = 0,
    fan_in: int = FAN_IN,
    max_amplitude: float | None = None,
) -> Parameters:
    """Quantize current (delay=0) and previous-tick (delay=1) matrices into Parameters.

    For each target row and each source element, the stronger connection between
    w_curr and w_prev is retained, preserving its delay bit (0 or 1), then the
    top ``fan_in`` connections are quantized.
    """
    if len(w_curr) != STATE_SIZE or any(len(r) != STATE_SIZE for r in w_curr):
        raise ValueError(f"w_curr must be {STATE_SIZE}x{STATE_SIZE}")
    if w_prev is not None:
        if len(w_prev) != STATE_SIZE or any(len(r) != STATE_SIZE for r in w_prev):
            raise ValueError(f"w_prev must be {STATE_SIZE}x{STATE_SIZE}")

    merged: List[List[complex]] = []
    delays: List[List[bool]] = []
    for i in range(STATE_SIZE):
        m_row: List[complex] = []
        d_row: List[bool] = []
        for j in range(STATE_SIZE):
            c_val = complex(w_curr[i][j])
            p_val = complex(w_prev[i][j]) if w_prev is not None else 0j
            if abs(p_val) > abs(c_val):
                m_row.append(p_val)
                d_row.append(True)
            else:
                m_row.append(c_val)
                d_row.append(False)
        merged.append(m_row)
        delays.append(d_row)

    sources, weights = quantize_matrix(
        merged, fan_in=fan_in, delay_matrix=delays, max_amplitude=max_amplitude
    )
    in_map = (
        list(input_map)
        if input_map is not None
        else [(ch * (STATE_SIZE // INPUT_CHANNELS), encode_weight(0, 2, 0)) for ch in range(INPUT_CHANNELS)]
    )
    out_map = (
        list(output_map)
        if output_map is not None
        else [(ch * (STATE_SIZE // OUTPUT_CHANNELS) + 4, encode_weight(0, 1, 0)) for ch in range(OUTPUT_CHANNELS)]
    )
    return Parameters(
        sources=sources,
        weights=weights,
        input_map=in_map,
        output_map=out_map,
        gain_shift=gain_shift,
    )


def auto_gain_shift(
    parameters: Parameters,
    sample_inputs: Sequence[Iterable[SymbolLike]],
    target_mean_amp: float = 1.8,
) -> int:
    """Choose gain_shift in 0..7 whose average active state amplitude is closest to target."""
    best_shift = parameters.gain_shift
    best_score = float("inf")
    for shift in range(8):
        cand = Parameters(
            sources=parameters.sources,
            weights=parameters.weights,
            input_map=parameters.input_map,
            output_map=parameters.output_map,
            gain_shift=shift,
        )
        model = DiscreteComplexPhysicalAI(cand)
        amps: List[int] = []
        for inp in sample_inputs:
            model.step(inp)
            amps.extend(s.amplitude for s in model.state)
        if not amps:
            continue
        mean_amp = sum(amps) / len(amps)
        sat_rate = sum(1 for a in amps if a == 3) / len(amps)
        zero_rate = sum(1 for a in amps if a == 0) / len(amps)
        score = abs(mean_amp - target_mean_amp) + 1.5 * sat_rate + 2.0 * zero_rate
        if score < best_score:
            best_score = score
            best_shift = shift
    return best_shift

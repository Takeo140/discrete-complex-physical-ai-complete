"""Build the bundled example order parameters and test vectors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List

from model import (
    FAN_IN,
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    encode_weight,
)


def build_example_parameters() -> Parameters:
    """A 16x16 local phase-coupled physical model.

    Each state element is coupled to itself and its physical neighbours.
    The remaining connection slots are reserved for order-specific wiring.
    """

    sources: List[List[int]] = []
    weights: List[List[int]] = []
    for y in range(16):
        for x in range(16):
            index = y * 16 + x
            left = y * 16 + ((x - 1) % 16)
            right = y * 16 + ((x + 1) % 16)
            up = ((y - 1) % 16) * 16 + x
            down = ((y + 1) % 16) * 16 + x
            diag_a = ((y - 1) % 16) * 16 + ((x - 1) % 16)
            diag_b = ((y + 1) % 16) * 16 + ((x + 1) % 16)
            connections = [
                (index, encode_weight(1, 2, 0)),
                (left, encode_weight(0, 1, 0)),
                (right, encode_weight(0, 1, 0)),
                (up, encode_weight(1, 1, 0)),
                (down, encode_weight(15, 1, 0)),
                (diag_a, encode_weight(2, 1, 1)),
                (diag_b, encode_weight(14, 1, 1)),
            ]
            row_sources = [source for source, _weight in connections]
            row_weights = [weight for _source, weight in connections]
            while len(row_sources) < FAN_IN:
                row_sources.append(index)
                row_weights.append(0)
            sources.append(row_sources)
            weights.append(row_weights)

    input_map = [
        (channel * 8, encode_weight(channel % 16, 2, 0))
        for channel in range(32)
    ]
    output_map = [
        (channel * 8 + 4, encode_weight(0, 1, 0))
        for channel in range(32)
    ]
    return Parameters(
        sources=sources,
        weights=weights,
        input_map=input_map,
        output_map=output_map,
        gain_shift=3,
    )


def initial_state() -> List[int]:
    state: List[int] = []
    for y in range(16):
        for x in range(16):
            state.append(Symbol((x + 2 * y) % 16, 1 + ((x + y) % 3)).code)
    return state


def demo_inputs(tick: int) -> List[int]:
    return [
        Symbol((tick + channel) % 16, 2 if channel % 2 == 0 else 1).code
        for channel in range(32)
    ]


def build_test_vectors() -> dict:
    parameters = build_example_parameters()
    model = DiscreteComplexPhysicalAI(parameters)
    initial = initial_state()
    model.reset(initial)
    ticks = []
    for tick in range(8):
        inputs = demo_inputs(tick)
        outputs = model.step(inputs)
        state_codes = model.state_codes
        ticks.append(
            {
                "tick": tick,
                "inputs": inputs,
                "outputs": [symbol.code for symbol in outputs],
                "state_sha256": hashlib.sha256(bytes(state_codes)).hexdigest(),
            }
        )
    return {
        "format": "discrete-complex-physical-ai-test-vectors",
        "version": 1,
        "initial_state": initial,
        "ticks": ticks,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    params_dir = root / "params"
    params_dir.mkdir(exist_ok=True)
    parameters = build_example_parameters()
    parameters.save(params_dir / "example.dcp")
    parameters.save_json(params_dir / "example.json")
    (root / "test_vectors.json").write_text(
        json.dumps(build_test_vectors(), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {params_dir / 'example.dcp'}")
    print(f"wrote {params_dir / 'example.json'}")
    print(f"wrote {root / 'test_vectors.json'}")


if __name__ == "__main__":
    main()

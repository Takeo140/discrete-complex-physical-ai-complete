"""Reference implementation of a discrete complex physical AI model.

Specification summary:
- 16 phases (4 bits) and 4 amplitudes (2 bits) per symbol
- 256 state elements, 32 recurrent connections per element
- 32 input channels and 32 output channels
- one-byte weights: delay (1 bit), amplitude (3 bits), phase (4 bits)
- integer arithmetic only in the recurrent update
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple, Union

__version__ = "0.2.0"

PHASES = 16
AMPLITUDES = 4
STATE_SIZE = 256
FAN_IN = 32
INPUT_CHANNELS = 32
OUTPUT_CHANNELS = 32
UNIT_SCALE = 256
AMP_THRESHOLDS = (128, 384, 640)
MAGIC = b"DCP1"
FORMAT_VERSION = 1
HEADER = struct.Struct("<4sBHBBBBBII")
FRAME_HEADER = struct.Struct("<2sBHIH")
FRAME_MAGIC = b"DP"

UNIT_VECTORS = tuple(
    (
        int(round(math.cos(2.0 * math.pi * phase / PHASES) * UNIT_SCALE)),
        int(round(math.sin(2.0 * math.pi * phase / PHASES) * UNIT_SCALE)),
    )
    for phase in range(PHASES)
)

# 64-entry LUT indexed by 6-bit symbol code: (phase << 2) | amplitude
IQ_LUT = tuple(
    (
        UNIT_VECTORS[code >> 2][0] * (code & 0b11),
        UNIT_VECTORS[code >> 2][1] * (code & 0b11),
    )
    for code in range(PHASES * AMPLITUDES)
)

# Fixed-point tangent thresholds for 11.25, 33.75, 56.25, 78.75 degrees (scale 2^20)
_TAN_SHIFT = 20
_TAN_SCALE = 1 << _TAN_SHIFT
_TAN_BOUNDARIES = (
    int(round(math.tan(math.pi / 16.0) * _TAN_SCALE)),       # 11.25 deg
    int(round(math.tan(3.0 * math.pi / 16.0) * _TAN_SCALE)), # 33.75 deg
    int(round(math.tan(5.0 * math.pi / 16.0) * _TAN_SCALE)), # 56.25 deg
    int(round(math.tan(7.0 * math.pi / 16.0) * _TAN_SCALE)), # 78.75 deg
)

SymbolLike = Union[int, "Symbol"]


def _check_int(name: str, value: int, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")


@dataclass(frozen=True)
class Symbol:
    """A discrete complex symbol: 4-bit phase and 2-bit amplitude."""

    phase: int = 0
    amplitude: int = 0

    def __post_init__(self) -> None:
        _check_int("phase", self.phase, 0, PHASES - 1)
        _check_int("amplitude", self.amplitude, 0, AMPLITUDES - 1)

    @property
    def code(self) -> int:
        return (self.phase << 2) | self.amplitude

    @classmethod
    def from_code(cls, code: int) -> "Symbol":
        _check_int("symbol code", code, 0, 63)
        return cls(phase=code >> 2, amplitude=code & 0b11)

    def normalized(self) -> "Symbol":
        """Normalize phase to 0 when amplitude is 0 (SPEC section 2)."""
        return Symbol(0, 0) if self.amplitude == 0 else self

    def rotated(self, phase_delta: int) -> "Symbol":
        if self.amplitude == 0:
            return Symbol(0, 0)
        return Symbol((self.phase + phase_delta) % PHASES, self.amplitude)


def encode_symbol(phase: int, amplitude: int) -> int:
    return Symbol(phase, amplitude).code


def decode_symbol(code: int) -> Symbol:
    return Symbol.from_code(code)


def encode_weight(phase: int, amplitude: int, delay: int = 0) -> int:
    """Encode a one-byte weight.

    Bit layout: delay[7], amplitude[6:4], phase[3:0].
    Amplitude zero disconnects the connection.
    """

    _check_int("weight phase", phase, 0, 15)
    _check_int("weight amplitude", amplitude, 0, 7)
    _check_int("weight delay", delay, 0, 1)
    return (delay << 7) | (amplitude << 4) | phase


def decode_weight(weight: int) -> Tuple[int, int, int]:
    """Return (phase, amplitude, delay)."""

    _check_int("weight", weight, 0, 255)
    return weight & 0x0F, (weight >> 4) & 0x07, (weight >> 7) & 0x01


def _sector_q1(abs_i: int, abs_q: int) -> int:
    """Return phase sector 0..4 in the first quadrant using integer arithmetic only."""
    scaled_q = abs_q << _TAN_SHIFT
    if scaled_q < abs_i * _TAN_BOUNDARIES[0]:
        return 0
    if scaled_q < abs_i * _TAN_BOUNDARIES[1]:
        return 1
    if scaled_q < abs_i * _TAN_BOUNDARIES[2]:
        return 2
    if scaled_q < abs_i * _TAN_BOUNDARIES[3]:
        return 3
    return 4


def quantize_vector_int(i_value: int, q_value: int, gain_shift: int = 0) -> Symbol:
    """Pure-integer I/Q vector quantization (no floating point, no atan2)."""

    _check_int("gain_shift", gain_shift, 0, 7)
    mag_sq = i_value * i_value + q_value * q_value
    t0 = AMP_THRESHOLDS[0] << gain_shift
    if mag_sq < t0 * t0:
        return Symbol(0, 0)
    t1 = AMP_THRESHOLDS[1] << gain_shift
    t2 = AMP_THRESHOLDS[2] << gain_shift
    if mag_sq < t1 * t1:
        amplitude = 1
    elif mag_sq < t2 * t2:
        amplitude = 2
    else:
        amplitude = 3

    abs_i = -i_value if i_value < 0 else i_value
    abs_q = -q_value if q_value < 0 else q_value
    s = _sector_q1(abs_i, abs_q)
    if i_value >= 0:
        if q_value >= 0:
            phase = s
        else:
            phase = (PHASES - s) & 0x0F
    else:
        if q_value >= 0:
            phase = (8 - s) & 0x0F
        else:
            phase = (8 + s) & 0x0F
    return Symbol(phase, amplitude)


def quantize_vector(i_value: int, q_value: int, gain_shift: int = 0) -> Symbol:
    """Quantize an integer I/Q accumulator to a 6-bit symbol."""

    _check_int("gain_shift", gain_shift, 0, 7)
    magnitude = math.isqrt(i_value * i_value + q_value * q_value)
    thresholds = tuple(value << gain_shift for value in AMP_THRESHOLDS)
    if magnitude < thresholds[0]:
        return Symbol(0, 0)
    if magnitude < thresholds[1]:
        amplitude = 1
    elif magnitude < thresholds[2]:
        amplitude = 2
    else:
        amplitude = 3
    angle = math.atan2(q_value, i_value)
    phase = int(math.floor(angle / (2.0 * math.pi) * PHASES + 0.5)) % PHASES
    return Symbol(phase, amplitude)


def _normalize_codes(values: Iterable[SymbolLike], expected: int, name: str) -> List[int]:
    items = list(values)
    if len(items) != expected:
        raise ValueError(f"{name} must contain {expected} symbols")
    codes: List[int] = []
    for item in items:
        if isinstance(item, Symbol):
            codes.append(item.code)
        else:
            codes.append(Symbol.from_code(item).code)
    return codes


@dataclass
class Parameters:
    """Order parameters for one standard chip unit."""

    sources: List[List[int]]
    weights: List[List[int]]
    input_map: List[Tuple[int, int]]
    output_map: List[Tuple[int, int]]
    gain_shift: int = 0
    state_size: int = STATE_SIZE
    fan_in: int = FAN_IN
    input_channels: int = INPUT_CHANNELS
    output_channels: int = OUTPUT_CHANNELS

    def __post_init__(self) -> None:
        self.input_map = [tuple(item) for item in self.input_map]
        self.output_map = [tuple(item) for item in self.output_map]
        self.validate()

    @classmethod
    def empty(cls) -> "Parameters":
        return cls(
            sources=[[index] * FAN_IN for index in range(STATE_SIZE)],
            weights=[[0] * FAN_IN for _ in range(STATE_SIZE)],
            input_map=[(index, 0) for index in range(INPUT_CHANNELS)],
            output_map=[(index, 0) for index in range(OUTPUT_CHANNELS)],
        )

    def validate(self) -> None:
        if (self.state_size, self.fan_in, self.input_channels, self.output_channels) != (
            STATE_SIZE,
            FAN_IN,
            INPUT_CHANNELS,
            OUTPUT_CHANNELS,
        ):
            raise ValueError("this reference implementation uses the fixed 256/32/32/32 format")
        _check_int("gain_shift", self.gain_shift, 0, 7)
        if len(self.sources) != self.state_size or len(self.weights) != self.state_size:
            raise ValueError("sources and weights must have one row per state element")
        for row in self.sources:
            if len(row) != self.fan_in:
                raise ValueError("each source row must contain fan_in entries")
            for source in row:
                _check_int("source", source, 0, self.state_size - 1)
        for row in self.weights:
            if len(row) != self.fan_in:
                raise ValueError("each weight row must contain fan_in entries")
            for weight in row:
                _check_int("weight", weight, 0, 255)
        if len(self.input_map) != self.input_channels:
            raise ValueError("input_map must have one entry per input channel")
        if len(self.output_map) != self.output_channels:
            raise ValueError("output_map must have one entry per output channel")
        for target, weight in self.input_map:
            _check_int("input target", target, 0, self.state_size - 1)
            _check_int("input weight", weight, 0, 255)
        for source, weight in self.output_map:
            _check_int("output source", source, 0, self.state_size - 1)
            _check_int("output weight", weight, 0, 255)

    def payload(self) -> bytes:
        data = bytearray()
        for row in self.sources:
            data.extend(row)
        for row in self.weights:
            data.extend(row)
        for target, weight in self.input_map:
            data.extend((target, weight))
        for source, weight in self.output_map:
            data.extend((source, weight))
        return bytes(data)

    def crc32(self) -> int:
        return zlib.crc32(self.payload()) & 0xFFFFFFFF

    def save(self, path: Union[str, Path]) -> None:
        payload = self.payload()
        header = HEADER.pack(
            MAGIC,
            FORMAT_VERSION,
            self.state_size,
            self.fan_in,
            self.input_channels,
            self.output_channels,
            self.gain_shift,
            0,
            len(payload),
            zlib.crc32(payload) & 0xFFFFFFFF,
        )
        Path(path).write_bytes(header + payload)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Parameters":
        data = Path(path).read_bytes()
        if len(data) < HEADER.size:
            raise ValueError("parameter file is too short")
        (
            magic,
            version,
            state_size,
            fan_in,
            input_channels,
            output_channels,
            gain_shift,
            _reserved,
            payload_len,
            crc,
        ) = HEADER.unpack_from(data)
        if magic != MAGIC:
            raise ValueError("invalid parameter magic")
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported parameter version: {version}")
        payload = data[HEADER.size :]
        if len(payload) != payload_len:
            raise ValueError("parameter payload length mismatch")
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            raise ValueError("parameter CRC mismatch")
        expected = state_size * fan_in * 2 + (input_channels + output_channels) * 2
        if payload_len != expected:
            raise ValueError("parameter payload has an unexpected size")

        offset = 0
        sources: List[List[int]] = []
        for _ in range(state_size):
            sources.append(list(payload[offset : offset + fan_in]))
            offset += fan_in
        weights: List[List[int]] = []
        for _ in range(state_size):
            weights.append(list(payload[offset : offset + fan_in]))
            offset += fan_in
        input_map: List[Tuple[int, int]] = []
        for _ in range(input_channels):
            input_map.append((payload[offset], payload[offset + 1]))
            offset += 2
        output_map: List[Tuple[int, int]] = []
        for _ in range(output_channels):
            output_map.append((payload[offset], payload[offset + 1]))
            offset += 2
        return cls(
            sources=sources,
            weights=weights,
            input_map=input_map,
            output_map=output_map,
            gain_shift=gain_shift,
            state_size=state_size,
            fan_in=fan_in,
            input_channels=input_channels,
            output_channels=output_channels,
        )

    def to_dict(self) -> dict:
        return {
            "format": "discrete-complex-physical-ai",
            "version": FORMAT_VERSION,
            "state_size": self.state_size,
            "fan_in": self.fan_in,
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "gain_shift": self.gain_shift,
            "sources": self.sources,
            "weights": self.weights,
            "input_map": [list(item) for item in self.input_map],
            "output_map": [list(item) for item in self.output_map],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Parameters":
        return cls(
            sources=[list(row) for row in data["sources"]],
            weights=[list(row) for row in data["weights"]],
            input_map=[tuple(item) for item in data["input_map"]],
            output_map=[tuple(item) for item in data["output_map"]],
            gain_shift=int(data.get("gain_shift", 0)),
            state_size=int(data.get("state_size", STATE_SIZE)),
            fan_in=int(data.get("fan_in", FAN_IN)),
            input_channels=int(data.get("input_channels", INPUT_CHANNELS)),
            output_channels=int(data.get("output_channels", OUTPUT_CHANNELS)),
        )

    def save_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "Parameters":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class DiscreteComplexPhysicalAI:
    """Bit-exact reference model for inference.

    Learning is performed outside this model. The resulting order
    parameters are loaded into a standard unit and executed tick by tick.
    """

    def __init__(self, parameters: Parameters | None = None, *, use_int_quantizer: bool = False) -> None:
        self.parameters = parameters if parameters is not None else Parameters.empty()
        self.parameters.validate()
        self.use_int_quantizer = use_int_quantizer
        self._connections = []
        for row_sources, row_weights in zip(self.parameters.sources, self.parameters.weights):
            row = []
            for source, weight in zip(row_sources, row_weights):
                phase, amplitude, delay = decode_weight(weight)
                row.append((source, phase, amplitude, delay))
            self._connections.append(tuple(row))
        self._inputs_by_target: List[List[Tuple[int, int, int]]] = [
            [] for _ in range(self.parameters.state_size)
        ]
        for channel, (target, weight) in enumerate(self.parameters.input_map):
            phase, amplitude, _delay = decode_weight(weight)
            if amplitude:
                self._inputs_by_target[target].append((channel, phase, amplitude))
        self._outputs = []
        for source, weight in self.parameters.output_map:
            phase, amplitude, _delay = decode_weight(weight)
            self._outputs.append((source, phase, amplitude))
        self.reset()

    @classmethod
    def load(cls, path: Union[str, Path], *, use_int_quantizer: bool = False) -> "DiscreteComplexPhysicalAI":
        return cls(Parameters.load(path), use_int_quantizer=use_int_quantizer)

    def save(self, path: Union[str, Path]) -> None:
        self.parameters.save(path)

    def reset(self, initial_state: Iterable[SymbolLike] | None = None) -> None:
        if initial_state is None:
            self._state = [0] * self.parameters.state_size
        else:
            self._state = _normalize_codes(
                initial_state, self.parameters.state_size, "initial_state"
            )
        self._previous = list(self._state)

    def set_state(self, state: Iterable[SymbolLike]) -> None:
        self.reset(state)

    @property
    def state(self) -> List[Symbol]:
        return [Symbol.from_code(code) for code in self._state]

    @property
    def state_codes(self) -> List[int]:
        return list(self._state)

    def step(self, inputs: Iterable[SymbolLike] | None = None) -> List[Symbol]:
        if inputs is None:
            input_codes = [0] * self.parameters.input_channels
        else:
            input_codes = _normalize_codes(
                inputs, self.parameters.input_channels, "inputs"
            )

        current = self._state
        previous = self._previous
        new_state: List[int] = []
        quantize = quantize_vector_int if self.use_int_quantizer else quantize_vector
        gain_shift = self.parameters.gain_shift

        for target, connections in enumerate(self._connections):
            acc_i = 0
            acc_q = 0
            for source, weight_phase, weight_amp, delay in connections:
                if weight_amp == 0:
                    continue
                code = (previous if delay else current)[source]
                symbol_amp = code & 0b11
                if symbol_amp == 0:
                    continue
                phase = ((code >> 2) + weight_phase) & 0x0F
                unit_i, unit_q = IQ_LUT[(phase << 2) | symbol_amp]
                acc_i += unit_i * weight_amp
                acc_q += unit_q * weight_amp

            for channel, weight_phase, weight_amp in self._inputs_by_target[target]:
                code = input_codes[channel]
                symbol_amp = code & 0b11
                if symbol_amp == 0:
                    continue
                phase = ((code >> 2) + weight_phase) & 0x0F
                unit_i, unit_q = IQ_LUT[(phase << 2) | symbol_amp]
                acc_i += unit_i * weight_amp
                acc_q += unit_q * weight_amp

            new_state.append(quantize(acc_i, acc_q, gain_shift).code)

        self._previous = current
        self._state = new_state

        outputs: List[Symbol] = []
        for source, weight_phase, weight_amp in self._outputs:
            code = self._state[source]
            amplitude = code & 0b11
            if weight_amp == 0 or amplitude == 0:
                outputs.append(Symbol(0, 0))
            else:
                outputs.append(
                    Symbol(((code >> 2) + weight_phase) & 0x0F, amplitude)
                )
        return outputs

    def run(self, input_sequence: Iterable[Iterable[SymbolLike]]) -> List[List[Symbol]]:
        return [self.step(inputs) for inputs in input_sequence]


def pack_phase_state(state: Iterable[SymbolLike]) -> bytes:
    codes = [item.code if isinstance(item, Symbol) else Symbol.from_code(item).code for item in state]
    if len(codes) % 2:
        raise ValueError("phase packing requires an even number of symbols")
    packed = bytearray()
    for index in range(0, len(codes), 2):
        packed.append(((codes[index] >> 2) << 4) | (codes[index + 1] >> 2))
    return bytes(packed)


def pack_amplitude_state(state: Iterable[SymbolLike]) -> bytes:
    codes = [item.code if isinstance(item, Symbol) else Symbol.from_code(item).code for item in state]
    if len(codes) % 4:
        raise ValueError("amplitude packing requires a multiple of four symbols")
    packed = bytearray()
    for index in range(0, len(codes), 4):
        packed.append(
            ((codes[index] & 3) << 6)
            | ((codes[index + 1] & 3) << 4)
            | ((codes[index + 2] & 3) << 2)
            | (codes[index + 3] & 3)
        )
    return bytes(packed)


def pack_state(state: Iterable[SymbolLike]) -> bytes:
    items = list(state)
    return pack_phase_state(items) + pack_amplitude_state(items)


def unpack_state(data: bytes, state_size: int = STATE_SIZE) -> List[Symbol]:
    phase_len = state_size // 2
    amplitude_len = state_size // 4
    if len(data) != phase_len + amplitude_len:
        raise ValueError("packed state length mismatch")
    phases: List[int] = []
    for byte in data[:phase_len]:
        phases.extend((byte >> 4, byte & 0x0F))
    amplitudes: List[int] = []
    for byte in data[phase_len:]:
        amplitudes.extend(((byte >> 6) & 3, (byte >> 4) & 3, (byte >> 2) & 3, byte & 3))
    return [Symbol(phase, amplitude) for phase, amplitude in zip(phases, amplitudes)]


def crc16_ccitt(data: bytes, initial: int = 0xFFFF) -> int:
    crc = initial
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def pack_state_frame(
    state: Iterable[SymbolLike], sequence: int, timestamp_ms: int
) -> bytes:
    _check_int("sequence", sequence, 0, 0xFFFF)
    _check_int("timestamp_ms", timestamp_ms, 0, 0xFFFFFFFF)
    payload = pack_state(state)
    header = FRAME_HEADER.pack(FRAME_MAGIC, FORMAT_VERSION, sequence, timestamp_ms, len(payload))
    crc = crc16_ccitt(header + payload)
    return header + payload + struct.pack("<H", crc)


def unpack_state_frame(data: bytes) -> Tuple[int, int, List[Symbol]]:
    if len(data) < FRAME_HEADER.size + 2:
        raise ValueError("state frame is too short")
    magic, version, sequence, timestamp_ms, payload_len = FRAME_HEADER.unpack_from(data)
    if magic != FRAME_MAGIC or version != FORMAT_VERSION:
        raise ValueError("invalid state frame header")
    expected_len = FRAME_HEADER.size + payload_len + 2
    if len(data) != expected_len:
        raise ValueError("state frame length mismatch")
    expected_crc = struct.unpack_from("<H", data, len(data) - 2)[0]
    if crc16_ccitt(data[:-2]) != expected_crc:
        raise ValueError("state frame CRC mismatch")
    payload = data[FRAME_HEADER.size : FRAME_HEADER.size + payload_len]
    return sequence, timestamp_ms, unpack_state(payload)

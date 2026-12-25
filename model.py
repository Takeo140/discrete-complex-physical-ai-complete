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
ACC_LIMIT = (1 << 23) - 1  # signed 24-bit accumulator maximum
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

# Squared amplitude thresholds per gain_shift (0..7), for the hot path.
_AMP_THRESHOLDS_SQ = tuple(
    tuple((threshold << gain) ** 2 for threshold in AMP_THRESHOLDS)
    for gain in range(8)
)

# Packed contribution LUT: _CONTRIB_PACKED[(weight & 0x7F) << 6 | code]
# holds one connection's (I, Q) contribution in a single int:
#   (di + _CONTRIB_BIAS) | ((dq + _CONTRIB_BIAS) << 24)
# |di|, |dq| <= 256 * 3 * 7 = 5376 < _CONTRIB_BIAS, and a target has at
# most 64 connections (32 recurrent + 32 inputs), so each packed half
# stays within [0, 64 * (5376 + 8192)] < 2**24: summing packed values
# never carries between the I and Q halves.  Decoding subtracts
# n_connections * _CONTRIB_BIAS from each half.  This is exactly the
# SPEC section 5.1 accumulation, only packed; results are bit-identical.
_CONTRIB_BIAS = 8192
_CONTRIB_PACKED = tuple(
    (
        (IQ_LUT[(((code >> 2) + (weight & 0x0F)) & 0x0F) << 2 | (code & 0b11)][0]
         * ((weight >> 4) & 0x07) + _CONTRIB_BIAS)
        | ((IQ_LUT[(((code >> 2) + (weight & 0x0F)) & 0x0F) << 2 | (code & 0b11)][1]
            * ((weight >> 4) & 0x07) + _CONTRIB_BIAS) << 24)
    )
    if (weight >> 4) & 0x07 and code & 0b11
    else _CONTRIB_BIAS | (_CONTRIB_BIAS << 24)
    for weight in range(128)
    for code in range(64)
)

# CRC-16/CCITT byte table (poly 0x1021), same algorithm as the bitwise form.
def _build_crc16_table() -> Tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


_CRC16_TABLE = _build_crc16_table()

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
        return _SYMBOLS[code]

    def normalized(self) -> "Symbol":
        """Normalize phase to 0 when amplitude is 0 (SPEC section 2)."""
        return _SYMBOLS[0] if self.amplitude == 0 else self

    def rotated(self, phase_delta: int) -> "Symbol":
        if self.amplitude == 0:
            return _SYMBOLS[0]
        return _SYMBOLS[(((self.phase + phase_delta) % PHASES) << 2) | self.amplitude]


# All 64 symbols, cached (Symbol is frozen, so sharing instances is safe).
_SYMBOLS = tuple(Symbol(code >> 2, code & 0b11) for code in range(64))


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
    b0, b1, b2, b3 = _TAN_BOUNDARIES
    if scaled_q < abs_i * b0:
        return 0
    if scaled_q < abs_i * b1:
        return 1
    if scaled_q < abs_i * b2:
        return 2
    if scaled_q < abs_i * b3:
        return 3
    return 4


def _quantize_code_int(i_value: int, q_value: int, gain_shift: int) -> int:
    """SPEC 5.2 pure-integer quantization, returning the 6-bit code."""
    t0, t1, t2 = _AMP_THRESHOLDS_SQ[gain_shift]
    mag_sq = i_value * i_value + q_value * q_value
    if mag_sq < t0:
        return 0
    amplitude = 1 if mag_sq < t1 else 2 if mag_sq < t2 else 3
    abs_i = -i_value if i_value < 0 else i_value
    abs_q = -q_value if q_value < 0 else q_value
    s = _sector_q1(abs_i, abs_q)
    if i_value >= 0:
        phase = s if q_value >= 0 else (PHASES - s) & 0x0F
    else:
        phase = (8 - s) & 0x0F if q_value >= 0 else (8 + s) & 0x0F
    return (phase << 2) | amplitude


def quantize_vector_int(i_value: int, q_value: int, gain_shift: int = 0) -> Symbol:
    """Pure-integer I/Q vector quantization (no floating point, no atan2)."""

    _check_int("gain_shift", gain_shift, 0, 7)
    return _SYMBOLS[_quantize_code_int(i_value, q_value, gain_shift)]


def quantize_vector(i_value: int, q_value: int, gain_shift: int = 0) -> Symbol:
    """Quantize an integer I/Q accumulator to a 6-bit symbol.

    Floating-point reference form.  The normative SPEC 5.2 form is
    quantize_vector_int; the two can differ exactly on sector
    boundaries, where the integer form defines the result.
    """

    _check_int("gain_shift", gain_shift, 0, 7)
    magnitude = math.isqrt(i_value * i_value + q_value * q_value)
    thresholds = tuple(value << gain_shift for value in AMP_THRESHOLDS)
    if magnitude < thresholds[0]:
        return _SYMBOLS[0]
    if magnitude < thresholds[1]:
        amplitude = 1
    elif magnitude < thresholds[2]:
        amplitude = 2
    else:
        amplitude = 3
    angle = math.atan2(q_value, i_value)
    phase = int(math.floor(angle / (2.0 * math.pi) * PHASES + 0.5)) % PHASES
    return _SYMBOLS[(phase << 2) | amplitude]


def _codes_list(values: Iterable[SymbolLike]) -> List[int]:
    """Convert symbols/codes to a list of validated 6-bit codes (fast paths first)."""
    if type(values) is list or type(values) is tuple:
        items = values
        if items:
            kinds = set(map(type, items))
            if kinds == {int}:
                if min(items) < 0 or max(items) > 63:
                    raise ValueError("symbol code must be between 0 and 63")
                return list(items)
            if kinds == {Symbol}:
                return [item.code for item in items]
        else:
            return []
    codes: List[int] = []
    for item in values:
        if isinstance(item, Symbol):
            codes.append(item.code)
        else:
            _check_int("symbol code", item, 0, 63)
            codes.append(item)
    return codes


def _normalize_codes(values: Iterable[SymbolLike], expected: int, name: str) -> List[int]:
    codes = _codes_list(values)
    if len(codes) != expected:
        raise ValueError(f"{name} must contain {expected} symbols")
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
        # bytes(row) validates in C that every entry is an int in 0..255,
        # which is exactly the source (0..255) and weight (0..255) range.
        # Booleans are rejected explicitly to keep the original strictness.
        for rows, name in ((self.sources, "source"), (self.weights, "weight")):
            for row in rows:
                if len(row) != self.fan_in:
                    raise ValueError("each row must contain fan_in entries")
                if bool in set(map(type, row)):
                    raise TypeError(f"{name} must be an integer")
                try:
                    bytes(row)
                except (TypeError, ValueError):
                    for value in row:
                        _check_int(name, value, 0, 255)
                    raise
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
        parts = [b"".join(map(bytes, self.sources)), b"".join(map(bytes, self.weights))]
        tail = bytearray()
        for target, weight in self.input_map:
            tail.extend((target, weight))
        for source, weight in self.output_map:
            tail.extend((source, weight))
        parts.append(bytes(tail))
        return b"".join(parts)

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

        body = state_size * fan_in
        sources = [
            list(payload[offset : offset + fan_in])
            for offset in range(0, body, fan_in)
        ]
        weights = [
            list(payload[offset : offset + fan_in])
            for offset in range(body, 2 * body, fan_in)
        ]
        offset = 2 * body
        input_map = [
            (payload[offset + 2 * i], payload[offset + 2 * i + 1])
            for i in range(input_channels)
        ]
        offset += 2 * input_channels
        output_map = [
            (payload[offset + 2 * i], payload[offset + 2 * i + 1])
            for i in range(output_channels)
        ]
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

    The default quantizer is the normative pure-integer form of
    SPEC 5.2.  ``use_int_quantizer=False`` selects the floating-point
    reference form, which can differ on sector boundaries.
    """

    def __init__(self, parameters: Parameters | None = None, *, use_int_quantizer: bool = True) -> None:
        self.parameters = parameters if parameters is not None else Parameters.empty()
        self.parameters.validate()
        self.use_int_quantizer = use_int_quantizer
        # Sparse packed-connection rows.  Weight-amplitude-0 connections
        # contribute exactly zero and are dropped.  Each entry is
        # (index into current+previous+inputs, packed-LUT offset);
        # inputs live at indices 512..543 so one loop covers recurrent
        # and input connections.  ``_row_bias`` is the packed-LUT bias
        # to subtract after summing a row.
        rows: List[List[Tuple[int, int]]] = []
        self._connections = []
        for row_sources, row_weights in zip(self.parameters.sources, self.parameters.weights):
            self._connections.append(
                tuple(
                    (source, weight & 0x0F, (weight >> 4) & 0x07, weight >> 7)
                    for source, weight in zip(row_sources, row_weights)
                )
            )
            rows.append(
                [
                    (source + (STATE_SIZE if weight >> 7 else 0), (weight & 0x7F) << 6)
                    for source, weight in zip(row_sources, row_weights)
                    if (weight >> 4) & 0x07
                ]
            )
        self._inputs_by_target: List[List[Tuple[int, int, int]]] = [
            [] for _ in range(self.parameters.state_size)
        ]
        for channel, (target, weight) in enumerate(self.parameters.input_map):
            amplitude = (weight >> 4) & 0x07
            if amplitude:
                self._inputs_by_target[target].append((channel, weight & 0x0F, amplitude))
                rows[target].append((2 * STATE_SIZE + channel, (weight & 0x7F) << 6))
        self._rows = tuple(tuple(row) for row in rows)
        self._row_bias = tuple(len(row) * _CONTRIB_BIAS for row in rows)
        self._outputs = []
        self._output_tables = []
        for source, weight in self.parameters.output_map:
            phase, amplitude = weight & 0x0F, (weight >> 4) & 0x07
            self._outputs.append((source, phase, amplitude))
            if amplitude == 0:
                self._output_tables.append((source, (_SYMBOLS[0],) * 64))
            else:
                self._output_tables.append(
                    (
                        source,
                        tuple(
                            _SYMBOLS[0]
                            if code & 0b11 == 0
                            else _SYMBOLS[((((code >> 2) + phase) & 0x0F) << 2) | (code & 0b11)]
                            for code in range(64)
                        ),
                    )
                )
        self._output_tables = tuple(self._output_tables)
        gain_shift = self.parameters.gain_shift
        self._thresholds_sq = _AMP_THRESHOLDS_SQ[gain_shift]
        self._quantize_cache: dict = {}
        self.reset()

    @classmethod
    def load(cls, path: Union[str, Path], *, use_int_quantizer: bool = True) -> "DiscreteComplexPhysicalAI":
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
        return [_SYMBOLS[code] for code in self._state]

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

        # current (0..255) + previous (256..511) + inputs (512..543)
        both = self._state + self._previous + input_codes
        packed = _CONTRIB_PACKED
        t0, t1, t2 = self._thresholds_sq
        b0, b1, b2, b3 = _TAN_BOUNDARIES
        cache = self._quantize_cache
        cache_get = cache.get
        use_int = self.use_int_quantizer
        new_state: List[int] = []
        append = new_state.append

        for connections, bias in zip(self._rows, self._row_bias):
            acc = 0
            for index, offset in connections:
                acc += packed[offset + both[index]]
            acc_i = (acc & 0xFFFFFF) - bias
            acc_q = (acc >> 24) - bias
            # Accumulators are bounded by +-344064 (SPEC 4.2), so this
            # key is unique per (acc_i, acc_q) pair.
            key = ((acc_i + 524288) << 20) | (acc_q + 524288)
            code = cache_get(key)
            if code is not None:
                append(code)
                continue
            mag_sq = acc_i * acc_i + acc_q * acc_q
            if mag_sq < t0:
                code = 0
            else:
                amplitude = 1 if mag_sq < t1 else 2 if mag_sq < t2 else 3
                if use_int:
                    abs_i = -acc_i if acc_i < 0 else acc_i
                    abs_q = -acc_q if acc_q < 0 else acc_q
                    scaled_q = abs_q << _TAN_SHIFT
                    if scaled_q < abs_i * b0:
                        sector = 0
                    elif scaled_q < abs_i * b1:
                        sector = 1
                    elif scaled_q < abs_i * b2:
                        sector = 2
                    elif scaled_q < abs_i * b3:
                        sector = 3
                    else:
                        sector = 4
                    if acc_i >= 0:
                        phase = sector if acc_q >= 0 else (PHASES - sector) & 0x0F
                    else:
                        phase = (8 - sector) & 0x0F if acc_q >= 0 else (8 + sector) & 0x0F
                else:
                    angle = math.atan2(acc_q, acc_i)
                    phase = int(math.floor(angle / (2.0 * math.pi) * PHASES + 0.5)) % PHASES
                code = (phase << 2) | amplitude
            if len(cache) >= 65536:
                cache.clear()
            cache[key] = code
            append(code)

        self._previous = self._state
        self._state = new_state
        return [table[new_state[source]] for source, table in self._output_tables]

    def run(self, input_sequence: Iterable[Iterable[SymbolLike]]) -> List[List[Symbol]]:
        return [self.step(inputs) for inputs in input_sequence]


def pack_phase_state(state: Iterable[SymbolLike]) -> bytes:
    codes = _codes_list(state)
    if len(codes) % 2:
        raise ValueError("phase packing requires an even number of symbols")
    return bytes(
        ((codes[index] >> 2) << 4) | (codes[index + 1] >> 2)
        for index in range(0, len(codes), 2)
    )


def pack_amplitude_state(state: Iterable[SymbolLike]) -> bytes:
    codes = _codes_list(state)
    if len(codes) % 4:
        raise ValueError("amplitude packing requires a multiple of four symbols")
    return bytes(
        ((codes[index] & 3) << 6)
        | ((codes[index + 1] & 3) << 4)
        | ((codes[index + 2] & 3) << 2)
        | (codes[index + 3] & 3)
        for index in range(0, len(codes), 4)
    )


def pack_state(state: Iterable[SymbolLike]) -> bytes:
    codes = _codes_list(state)
    if len(codes) % 4:
        # Preserve the original error split: phase packing complains
        # about odd lengths, amplitude packing about non-multiples of 4.
        return pack_phase_state(codes) + pack_amplitude_state(codes)
    phases = bytes(
        ((codes[index] >> 2) << 4) | (codes[index + 1] >> 2)
        for index in range(0, len(codes), 2)
    )
    amplitudes = bytes(
        ((codes[index] & 3) << 6)
        | ((codes[index + 1] & 3) << 4)
        | ((codes[index + 2] & 3) << 2)
        | (codes[index + 3] & 3)
        for index in range(0, len(codes), 4)
    )
    return phases + amplitudes


def unpack_state(data: bytes, state_size: int = STATE_SIZE) -> List[Symbol]:
    phase_len = state_size // 2
    amplitude_len = state_size // 4
    if len(data) != phase_len + amplitude_len:
        raise ValueError("packed state length mismatch")
    symbols = _SYMBOLS
    result: List[Symbol] = []
    append = result.append
    amp_data = data[phase_len:]
    for index, byte in enumerate(data[:phase_len]):
        amp_byte = amp_data[index >> 1]
        shift = 6 if index & 1 == 0 else 2
        append(symbols[((byte >> 4) << 2) | ((amp_byte >> shift) & 3)])
        append(symbols[((byte & 0x0F) << 2) | ((amp_byte >> (shift - 2)) & 3)])
    return result


def crc16_ccitt(data: bytes, initial: int = 0xFFFF) -> int:
    crc = initial
    table = _CRC16_TABLE
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ byte) & 0xFF]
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

"""Sensor/actuator symbol codecs and delta state communication frames (SPEC 7, 9)."""

from __future__ import annotations

import math
import struct
from typing import Iterable, List, Sequence, Tuple

from model import (
    FORMAT_VERSION,
    FRAME_HEADER,
    PHASES,
    STATE_SIZE,
    Symbol,
    SymbolLike,
    _check_int,
    _codes_list,
    crc16_ccitt,
)

DELTA_FRAME_MAGIC = b"DD"


def _to_symbol(item: SymbolLike) -> Symbol:
    return item if isinstance(item, Symbol) else Symbol.from_code(item)


def encode_scalar(value: float, full_scale: float = 1.0) -> Symbol:
    """Encode a signed scalar sensor value into phase 0 (+) or 8 (-) and amplitude 0..3."""
    if full_scale <= 0:
        raise ValueError("full_scale must be positive")
    ratio = abs(value) / full_scale
    if ratio < 0.125:
        return Symbol.from_code(0)
    amplitude = max(1, min(3, int(math.floor(ratio * 3.0 + 0.5))))
    phase = 0 if value >= 0 else 8
    return Symbol.from_code((phase << 2) | amplitude)


def decode_scalar(symbol: SymbolLike, full_scale: float = 1.0) -> float:
    """Decode a scalar symbol back to a signed floating-point value."""
    sym = _to_symbol(symbol)
    if sym.amplitude == 0:
        return 0.0
    angle = 2.0 * math.pi * sym.phase / PHASES
    return math.cos(angle) * (sym.amplitude / 3.0) * full_scale


def encode_iq(i_value: float, q_value: float, full_scale: float = 1.0) -> Symbol:
    """Quantize a continuous complex/IQ sensor reading to the nearest 6-bit symbol."""
    if full_scale <= 0:
        raise ValueError("full_scale must be positive")
    ratio = math.hypot(i_value, q_value) / full_scale
    if ratio < 0.125:
        return Symbol.from_code(0)
    amplitude = max(1, min(3, int(math.floor(ratio * 3.0 + 0.5))))
    angle = math.atan2(q_value, i_value)
    phase = int(math.floor(angle / (2.0 * math.pi) * PHASES + 0.5)) % PHASES
    return Symbol.from_code((phase << 2) | amplitude)


def decode_iq(symbol: SymbolLike, full_scale: float = 1.0) -> Tuple[float, float]:
    """Decode a 6-bit symbol back to an approximate (I, Q) pair."""
    sym = _to_symbol(symbol)
    if sym.amplitude == 0:
        return 0.0, 0.0
    radius = (sym.amplitude / 3.0) * full_scale
    angle = 2.0 * math.pi * sym.phase / PHASES
    return radius * math.cos(angle), radius * math.sin(angle)


def encode_scalars(values: Sequence[float], full_scale: float = 1.0) -> List[Symbol]:
    return [encode_scalar(v, full_scale) for v in values]


def decode_scalars(symbols: Iterable[SymbolLike], full_scale: float = 1.0) -> List[float]:
    return [decode_scalar(s, full_scale) for s in symbols]


def encode_iq_batch(pairs: Sequence[Tuple[float, float]], full_scale: float = 1.0) -> List[Symbol]:
    return [encode_iq(i_v, q_v, full_scale) for i_v, q_v in pairs]


def decode_iq_batch(symbols: Iterable[SymbolLike], full_scale: float = 1.0) -> List[Tuple[float, float]]:
    return [decode_iq(s, full_scale) for s in symbols]


def pack_delta_frame(
    previous_state: Iterable[SymbolLike],
    current_state: Iterable[SymbolLike],
    sequence: int,
    timestamp_ms: int,
) -> bytes:
    """Pack only changed state elements as (index, symbol_code) pairs with CRC16."""
    _check_int("sequence", sequence, 0, 0xFFFF)
    _check_int("timestamp_ms", timestamp_ms, 0, 0xFFFFFFFF)
    prev_codes = _codes_list(previous_state)
    curr_codes = _codes_list(current_state)
    if len(prev_codes) != len(curr_codes) or len(curr_codes) > 256:
        raise ValueError("states must have matching lengths up to 256 elements")
    payload = bytearray()
    for idx, (old, new) in enumerate(zip(prev_codes, curr_codes)):
        if old != new:
            payload.extend((idx, new))
    header = FRAME_HEADER.pack(DELTA_FRAME_MAGIC, FORMAT_VERSION, sequence, timestamp_ms, len(payload))
    body = header + bytes(payload)
    crc = crc16_ccitt(body)
    return body + struct.pack("<H", crc)


def unpack_delta_frame(
    data: bytes,
    base_state: Iterable[SymbolLike],
    state_size: int = STATE_SIZE,
) -> Tuple[int, int, List[Symbol]]:
    """Apply a delta state frame on top of base_state and return (seq, ts, new_state)."""
    if len(data) < FRAME_HEADER.size + 2:
        raise ValueError("delta frame is too short")
    magic, version, sequence, timestamp_ms, payload_len = FRAME_HEADER.unpack_from(data)
    if magic != DELTA_FRAME_MAGIC or version != FORMAT_VERSION:
        raise ValueError("invalid delta frame header")
    if len(data) != FRAME_HEADER.size + payload_len + 2:
        raise ValueError("delta frame length mismatch")
    if payload_len % 2 != 0:
        raise ValueError("delta frame payload length must be even")
    expected_crc = struct.unpack_from("<H", data, len(data) - 2)[0]
    if crc16_ccitt(data[:-2]) != expected_crc:
        raise ValueError("delta frame CRC mismatch")
    codes = _codes_list(base_state)
    if len(codes) != state_size:
        raise ValueError(f"base_state must contain {state_size} symbols")
    payload = data[FRAME_HEADER.size : FRAME_HEADER.size + payload_len]
    for offset in range(0, len(payload), 2):
        index = payload[offset]
        if index >= state_size:
            raise ValueError(f"delta index out of range: {index}")
        code = payload[offset + 1]
        if code > 63:
            raise ValueError("symbol code must be between 0 and 63")
        codes[index] = code
    return sequence, timestamp_ms, [Symbol.from_code(c) for c in codes]

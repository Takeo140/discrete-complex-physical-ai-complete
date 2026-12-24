"""Local/intra-machine communication layer for Discrete Complex Physical AI (SPEC 9, 12).

Features:
- Adaptive DP (fixed 205B full state) / DD (delta) frame selection
- Streaming byte parser (handles partial reads, concatenation, noise, CRC16 drops)
- Concrete stdlib transports: LoopbackBus (with fault injection) and UDPStateLink
- UnitCommNode with sequence tracking, drop/CRC counters, and watchdog timeout
"""

from __future__ import annotations

import socket
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from codec import DELTA_FRAME_MAGIC, pack_delta_frame, unpack_delta_frame
from model import (
    FORMAT_VERSION,
    FRAME_HEADER,
    FRAME_MAGIC,
    STATE_SIZE,
    DiscreteComplexPhysicalAI,
    Symbol,
    SymbolLike,
    pack_state_frame,
    unpack_state_frame,
)

FULL_FRAME_SIZE = FRAME_HEADER.size + (STATE_SIZE // 2 + STATE_SIZE // 4) + 2  # 205 bytes


def encode_adaptive_frame(
    previous_state: Optional[Iterable[SymbolLike]],
    current_state: Iterable[SymbolLike],
    sequence: int,
    timestamp_ms: int,
) -> Tuple[str, bytes]:
    """Encode using DD delta frame when strictly smaller than the 205B DP full frame."""
    curr_list = [s if isinstance(s, Symbol) else Symbol.from_code(s) for s in current_state]
    full_frame = pack_state_frame(curr_list, sequence, timestamp_ms)
    if previous_state is None:
        return "DP", full_frame
    delta_frame = pack_delta_frame(previous_state, curr_list, sequence, timestamp_ms)
    if len(delta_frame) < len(full_frame):
        return "DD", delta_frame
    return "DP", full_frame


def decode_any_frame(
    data: bytes,
    base_state: Optional[Iterable[SymbolLike]] = None,
    state_size: int = STATE_SIZE,
) -> Tuple[str, int, int, List[Symbol]]:
    """Decode either a DP full frame or a DD delta frame (requires base_state for DD)."""
    if len(data) < FRAME_HEADER.size + 2:
        raise ValueError("frame is too short")
    magic = data[:2]
    if magic == FRAME_MAGIC:
        seq, ts, state = unpack_state_frame(data)
        return "DP", seq, ts, state
    if magic == DELTA_FRAME_MAGIC:
        if base_state is None:
            raise ValueError("delta frame received without base_state")
        seq, ts, state = unpack_delta_frame(data, base_state, state_size=state_size)
        return "DD", seq, ts, state
    raise ValueError(f"unknown frame magic: {magic!r}")


class FrameStreamParser:
    """Incremental parser for UART / RS-485 / SPI / TCP byte streams containing DP/DD frames."""

    def __init__(self, state_size: int = STATE_SIZE) -> None:
        self.state_size = state_size
        self._buf = bytearray()
        self.crc_errors = 0
        self.resync_bytes = 0
        self._last_state: Optional[List[Symbol]] = None

    def feed(
        self,
        chunk: bytes,
        base_state: Optional[List[Symbol]] = None,
    ) -> List[Tuple[str, int, int, List[Symbol]]]:
        """Feed incoming bytes and return all valid decoded frames in order."""
        self._buf.extend(chunk)
        decoded: List[Tuple[str, int, int, List[Symbol]]] = []
        current_base = list(base_state) if base_state is not None else self._last_state

        while len(self._buf) >= FRAME_HEADER.size + 2:
            # Find earliest DP or DD magic
            pos_dp = self._buf.find(FRAME_MAGIC)
            pos_dd = self._buf.find(DELTA_FRAME_MAGIC)
            candidates = [p for p in (pos_dp, pos_dd) if p != -1]
            if not candidates:
                # Retain trailing byte in case magic spans chunk boundary
                if len(self._buf) > 1:
                    self.resync_bytes += len(self._buf) - 1
                    del self._buf[:-1]
                break
            pos = min(candidates)
            if pos > 0:
                self.resync_bytes += pos
                del self._buf[:pos]
            if len(self._buf) < FRAME_HEADER.size + 2:
                break

            magic, version, _seq, _ts, payload_len = FRAME_HEADER.unpack_from(self._buf)
            max_payload = self.state_size * 2
            if version != FORMAT_VERSION or payload_len > max_payload:
                self.resync_bytes += 1
                del self._buf[:1]
                continue

            total_len = FRAME_HEADER.size + payload_len + 2
            if len(self._buf) < total_len:
                # Wait for remaining bytes
                break

            raw = bytes(self._buf[:total_len])
            try:
                kind, seq, ts, state = decode_any_frame(
                    raw, base_state=current_base, state_size=self.state_size
                )
            except ValueError:
                self.crc_errors += 1
                self.resync_bytes += 1
                del self._buf[:1]
                continue

            del self._buf[:total_len]
            current_base = state
            self._last_state = state
            decoded.append((kind, seq, ts, state))

        return decoded


@dataclass
class CommStats:
    sent_frames: int = 0
    sent_dp: int = 0
    sent_dd: int = 0
    sent_bytes: int = 0
    received_frames: int = 0
    dropped_frames: int = 0
    crc_errors: int = 0
    sequence_gaps: int = 0
    watchdog_trips: int = 0


class LoopbackBus:
    """In-memory local bus for deterministic testing with optional fault injection."""

    def __init__(self, drop_every: int = 0, flip_every: int = 0) -> None:
        self.drop_every = drop_every
        self.flip_every = flip_every
        self._tx_count = 0
        self._queue: List[bytes] = []

    def send(self, frame: bytes) -> None:
        self._tx_count += 1
        if self.drop_every > 0 and self._tx_count % self.drop_every == 0:
            return
        data = bytearray(frame)
        if self.flip_every > 0 and self._tx_count % self.flip_every == 0 and len(data) > 12:
            data[12] ^= 0x01
        self._queue.append(bytes(data))

    def recv_all(self) -> List[bytes]:
        out = self._queue
        self._queue = []
        return out


class UDPStateLink:
    """Low-latency local LAN / localhost / rack-internal UDP link for DP/DD frames."""

    def __init__(
        self,
        local_host: str = "127.0.0.1",
        local_port: int = 0,
        remote_addr: Optional[Tuple[str, int]] = None,
        timeout_s: float = 0.05,
    ) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((local_host, local_port))
        self.sock.settimeout(timeout_s)
        self.remote_addr = remote_addr

    @property
    def address(self) -> Tuple[str, int]:
        host, port = self.sock.getsockname()[:2]
        return str(host), int(port)

    def send(self, frame: bytes, addr: Optional[Tuple[str, int]] = None) -> int:
        target = addr or self.remote_addr
        if target is None:
            raise ValueError("remote address must be specified")
        return self.sock.sendto(frame, target)

    def recv(self, bufsize: int = 2048) -> Optional[Tuple[bytes, Tuple[str, int]]]:
        try:
            data, sender = self.sock.recvfrom(bufsize)
            return data, (str(sender[0]), int(sender[1]))
        except socket.timeout:
            return None

    def close(self) -> None:
        self.sock.close()

    def __enter__(self) -> "UDPStateLink":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass
class UnitCommNode:
    """Wrap a 256-state unit with framing, sequence tracking, CRC accounting, and watchdog."""

    unit_id: str
    model: DiscreteComplexPhysicalAI
    adaptive_delta: bool = True
    watchdog_timeout_ms: int = 500
    stats: CommStats = field(default_factory=CommStats)
    _tx_seq: int = 0
    _last_rx_seq: Optional[int] = None
    _last_rx_ms: Optional[int] = None
    _last_tx_state: Optional[List[Symbol]] = None
    _remote_state: Optional[List[Symbol]] = None
    _safe_state_active: bool = False

    def build_tx_frame(self, timestamp_ms: Optional[int] = None) -> bytes:
        ts = int(time.monotonic() * 1000) & 0xFFFFFFFF if timestamp_ms is None else timestamp_ms & 0xFFFFFFFF
        curr = self.model.state
        prev = self._last_tx_state if self.adaptive_delta else None
        kind, frame = encode_adaptive_frame(prev, curr, self._tx_seq & 0xFFFF, ts)
        self._tx_seq = (self._tx_seq + 1) & 0xFFFF
        self._last_tx_state = curr
        self.stats.sent_frames += 1
        self.stats.sent_bytes += len(frame)
        if kind == "DD":
            self.stats.sent_dd += 1
        else:
            self.stats.sent_dp += 1
        return frame

    def receive_frame(self, frame: bytes, now_ms: Optional[int] = None) -> Optional[List[Symbol]]:
        try:
            kind, seq, _ts, state = decode_any_frame(
                frame, base_state=self._remote_state, state_size=self.model.parameters.state_size
            )
        except ValueError:
            self.stats.crc_errors += 1
            self.stats.dropped_frames += 1
            return None

        if self._last_rx_seq is not None:
            expected = (self._last_rx_seq + 1) & 0xFFFF
            if seq != expected:
                self.stats.sequence_gaps += 1
        self._last_rx_seq = seq
        self._last_rx_ms = int(time.monotonic() * 1000) if now_ms is None else now_ms
        self._remote_state = state
        self._safe_state_active = False
        self.stats.received_frames += 1
        return state

    def check_watchdog(self, now_ms: Optional[int] = None) -> bool:
        """Return True if watchdog tripped and safe state should be entered."""
        if self._last_rx_ms is None:
            return False
        current = int(time.monotonic() * 1000) if now_ms is None else now_ms
        if current - self._last_rx_ms > self.watchdog_timeout_ms:
            if not self._safe_state_active:
                self.stats.watchdog_trips += 1
                self._safe_state_active = True
            return True
        return False

    @property
    def in_safe_state(self) -> bool:
        return self._safe_state_active

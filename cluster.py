"""Multi-unit scaling layer connecting standard 256-state units via state frames (SPEC 3, 9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from model import (
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    DiscreteComplexPhysicalAI,
    Symbol,
    SymbolLike,
    pack_state_frame,
    unpack_state_frame,
)


@dataclass(frozen=True)
class UnitLink:
    """Route output channels of src_unit into input channels of dst_unit via DP frames."""

    src_unit: str
    src_channels: Tuple[int, ...]
    dst_unit: str
    dst_channels: Tuple[int, ...]
    phase_offset: int = 0

    def __post_init__(self) -> None:
        if len(self.src_channels) != len(self.dst_channels):
            raise ValueError("src_channels and dst_channels must have equal length")
        for ch in self.src_channels:
            if not 0 <= ch < OUTPUT_CHANNELS:
                raise ValueError(f"src channel out of range: {ch}")
        for ch in self.dst_channels:
            if not 0 <= ch < INPUT_CHANNELS:
                raise ValueError(f"dst channel out of range: {ch}")


class MultiUnitCluster:
    """Coordinate multiple 256-state units exchanging serialized CRC16 state frames."""

    def __init__(
        self,
        units: Dict[str, DiscreteComplexPhysicalAI],
        links: Sequence[UnitLink] = (),
    ) -> None:
        if not units:
            raise ValueError("cluster must contain at least one unit")
        for link in links:
            if link.src_unit not in units:
                raise ValueError(f"unknown source unit: {link.src_unit}")
            if link.dst_unit not in units:
                raise ValueError(f"unknown destination unit: {link.dst_unit}")
        self.units = dict(units)
        self.links = list(links)
        self._sequence = 0
        self._last_outputs: Dict[str, List[Symbol]] = {
            name: [Symbol(0, 0)] * OUTPUT_CHANNELS for name in self.units
        }

    def reset(self) -> None:
        for name, unit in self.units.items():
            unit.reset()
            self._last_outputs[name] = [Symbol(0, 0)] * OUTPUT_CHANNELS
        self._sequence = 0

    def step(
        self,
        external_inputs: Optional[Dict[str, Iterable[SymbolLike]]] = None,
        timestamp_ms: int = 0,
    ) -> Tuple[Dict[str, List[Symbol]], Dict[str, bytes]]:
        """Execute one synchronous tick across all units and return (outputs, state_frames)."""
        ext = external_inputs or {}
        pending: Dict[str, List[SymbolLike]] = {}
        for name in self.units:
            if name in ext:
                items = list(ext[name])
                if len(items) != INPUT_CHANNELS:
                    raise ValueError(f"external inputs for {name} must have {INPUT_CHANNELS} symbols")
                pending[name] = [s if isinstance(s, Symbol) else Symbol.from_code(s) for s in items]
            else:
                pending[name] = [Symbol(0, 0)] * INPUT_CHANNELS

        # Exchange state symbols via CRC16-protected DP frames from the previous tick
        frames: Dict[str, bytes] = {}
        unpacked_states: Dict[str, List[Symbol]] = {}
        for name, unit in self.units.items():
            frame = pack_state_frame(unit.state, self._sequence & 0xFFFF, timestamp_ms & 0xFFFFFFFF)
            frames[name] = frame
            _seq, _ts, state_symbols = unpack_state_frame(frame)
            unpacked_states[name] = state_symbols

        # Apply inter-unit links using each source unit's output_map on the unpacked frame state
        for link in self.links:
            src_unit = self.units[link.src_unit]
            src_state = unpacked_states[link.src_unit]
            for s_ch, d_ch in zip(link.src_channels, link.dst_channels):
                state_idx, w_phase, w_amp = src_unit._outputs[s_ch]
                sym = src_state[state_idx]
                if w_amp == 0 or sym.amplitude == 0:
                    routed = Symbol(0, 0)
                else:
                    routed = Symbol((sym.phase + w_phase + link.phase_offset) & 0x0F, sym.amplitude)
                pending[link.dst_unit][d_ch] = routed

        outputs: Dict[str, List[Symbol]] = {}
        for name, unit in self.units.items():
            out = unit.step(pending[name])
            outputs[name] = out
            self._last_outputs[name] = out

        self._sequence = (self._sequence + 1) & 0xFFFF
        return outputs, frames

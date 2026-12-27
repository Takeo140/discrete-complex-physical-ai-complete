#!/usr/bin/env python3
"""64-bit Discrete Complex Linear Algebra AI (DCLA-AI-64 v1.0).

Zero external dependencies (Python 3.9+ standard library only).
Uniform 64-bit integer datapath designed to map cleanly to C `uint64_t`/`int64_t`,
64-bit CPUs, and FPGA/ASIC buses:

  - Complex word (`uint64`): [re: int32 Q16.16 (bits 63..32)] | [im: int32 Q16.16 (bits 31..0)]
  - Weight word  (`uint64`): identical format (re: int32 Q16.16, im: int32 Q16.16)
  - Accumulator  (`int64`) : saturating signed 64-bit fixed-point MAC (no wraparound;
                           products of int32 Q16.16 saturate if the sum exceeds int64)
  - Zero-skip              : exact zero weights or zero symbols are skipped (activity proxy)
  - No runtime atan2/sqrt  : pure integer fixed-point complex multiplication & clamping
  - Learning (`fit`)       : pure-Python complex Ridge regression quantized to Q16.16 uint64
  - Framing                : binary frame with IEEE CRC32 integrity & tamper detection
  - CLI modes              : `demo`, `fit-csv`, `predict-csv`, `verify`

Usage:
    python3 dcla_ai_64bit.py demo
    python3 dcla_ai_64bit.py fit-csv --input data.csv --out model64.json
    python3 dcla_ai_64bit.py predict-csv --model model64.json --input context.csv --steps 16
    python3 dcla_ai_64bit.py verify --model model64.json --ticks 5000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import struct
import time
import zlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

FRAC_BITS = 16
ONE_Q16 = 1 << FRAC_BITS
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


def sat_int32(x: int) -> int:
    if x < INT32_MIN:
        return INT32_MIN
    if x > INT32_MAX:
        return INT32_MAX
    return x


def sat_int64(x: int) -> int:
    if x < INT64_MIN:
        return INT64_MIN
    if x > INT64_MAX:
        return INT64_MAX
    return x


def float_to_q16(val: float) -> int:
    return sat_int32(int(round(val * ONE_Q16)))


def q16_to_float(q: int) -> float:
    return q / float(ONE_Q16)


def pack_c64(re_q16: int, im_q16: int) -> int:
    """Pack signed Q16.16 (re, im) into a single unsigned 64-bit integer word."""
    r = sat_int32(re_q16) & MASK32
    i = sat_int32(im_q16) & MASK32
    return (r << 32) | i


def unpack_c64(word: int) -> Tuple[int, int]:
    """Unpack unsigned 64-bit word into signed Q16.16 (re, im)."""
    w = word & MASK64
    r = (w >> 32) & MASK32
    i = w & MASK32
    if r & 0x80000000:
        r -= 0x100000000
    if i & 0x80000000:
        i -= 0x100000000
    return r, i


def c64_from_float(re: float, im: float) -> int:
    return pack_c64(float_to_q16(re), float_to_q16(im))


def c64_to_float(word: int) -> Tuple[float, float]:
    r, i = unpack_c64(word)
    return q16_to_float(r), q16_to_float(i)


def _solve_ridge(X: List[List[float]], Y: List[List[float]], alpha: float = 1e-3) -> List[List[float]]:
    """Pure-Python Gauss-Jordan Ridge solver returning W of shape (p, m)."""
    n = len(X)
    p = len(X[0])
    m = len(Y[0])
    A = [[0.0] * (p + m) for _ in range(p)]
    for i in range(p):
        A[i][i] = alpha
    for r in range(n):
        xr = X[r]
        yr = Y[r]
        for i in range(p):
            xi = xr[i]
            if xi == 0.0:
                continue
            row_a = A[i]
            for j in range(p):
                row_a[j] += xi * xr[j]
            for k in range(m):
                row_a[p + k] += xi * yr[k]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        diag = A[col][col]
        if abs(diag) < 1e-12:
            continue
        inv = 1.0 / diag
        for j in range(col, p + m):
            A[col][j] *= inv
        for r in range(p):
            if r == col:
                continue
            factor = A[r][col]
            if factor == 0.0:
                continue
            row_r = A[r]
            row_c = A[col]
            for j in range(col, p + m):
                row_r[j] -= factor * row_c[j]
    return [A[i][p:] for i in range(p)]


class DiscreteComplexLinearAI64:
    """Uniform 64-bit discrete complex linear algebra dynamical AI.

    State update (saturating int64 fixed-point MAC, rounded >> FRAC_BITS & saturated to int32 Q16.16 in uint64):
        z_{t+1}[i] = sat_c64( (sum_j W[i][j] * z_t[j] + sum_c B[i][c] * u_t[c]) >> FRAC_BITS )
    """

    def __init__(self, n_state: int = 4, n_input: int = 4):
        self.n_state = int(n_state)
        self.n_input = int(n_input)
        self.W: List[List[int]] = [[0] * self.n_state for _ in range(self.n_state)]
        self.B: List[List[int]] = [[0] * self.n_input for _ in range(self.n_state)]
        self.state: List[int] = [0] * self.n_state
        self.last_activity: int = 0
        self.overflow_events: int = 0

        # Optional continuous normalization (for CSV workflows)
        self.mu: Optional[List[float]] = None
        self.sd: Optional[List[float]] = None
        self.dim: int = 0

    def reset(self) -> None:
        self.state = [0] * self.n_state
        self.last_activity = 0

    def total_connection_slots(self) -> int:
        return self.n_state * (self.n_state + self.n_input)

    def active_connections(self) -> int:
        return sum(1 for row in self.W for w in row if w != 0) + sum(
            1 for row in self.B for b in row if b != 0
        )

    def step(self, inputs: Sequence[int]) -> List[int]:
        if len(inputs) != self.n_input:
            raise ValueError(f"Expected {self.n_input} uint64 input words, got {len(inputs)}")

        next_state: List[int] = [0] * self.n_state
        activity = 0
        cur_state = self.state

        for i in range(self.n_state):
            acc_re = 0
            acc_im = 0

            row_w = self.W[i]
            for j in range(self.n_state):
                w = row_w[j]
                z = cur_state[j]
                if w == 0 or z == 0:
                    continue
                wr, wi = unpack_c64(w)
                zr, zi = unpack_c64(z)
                # Complex multiply (int32*int32 -> int64 range, saturated at each accumulate step)
                prod_re = sat_int64(wr * zr - wi * zi)
                prod_im = sat_int64(wr * zi + wi * zr)
                acc_re = sat_int64(acc_re + prod_re)
                acc_im = sat_int64(acc_im + prod_im)
                activity += 1

            row_b = self.B[i]
            for c in range(self.n_input):
                b = row_b[c]
                u = inputs[c]
                if b == 0 or u == 0:
                    continue
                br, bi = unpack_c64(b)
                ur, ui = unpack_c64(u)
                prod_re = br * ur - bi * ui
                prod_im = br * ui + bi * ur
                acc_re = sat_int64(acc_re + prod_re)
                acc_im = sat_int64(acc_im + prod_im)
                activity += 1

            # Round-to-nearest >> FRAC_BITS, saturate to signed 32-bit Q16.16
            out_re_raw = (acc_re + (1 << (FRAC_BITS - 1))) >> FRAC_BITS
            out_im_raw = (acc_im + (1 << (FRAC_BITS - 1))) >> FRAC_BITS
            if (
                out_re_raw < INT32_MIN
                or out_re_raw > INT32_MAX
                or out_im_raw < INT32_MIN
                or out_im_raw > INT32_MAX
            ):
                self.overflow_events += 1
            next_state[i] = pack_c64(out_re_raw, out_im_raw)

        self.state = next_state
        self.last_activity = activity
        return list(self.state)

    def predict_sequence(self, inputs_seq: Sequence[Sequence[int]]) -> List[List[int]]:
        self.reset()
        return [self.step(u) for u in inputs_seq]

    def fit_complex(
        self,
        sequences: Sequence[Tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]],
        alpha: float = 1e-3,
        prune_eps: float = 1e-5,
    ) -> dict:
        """Fit complex matrices (W, B) via real-equivalent Ridge, quantized to Q16.16 uint64.

        Enforces exact complex linear structure for each output node i:
          y_re = sum_k (w_re * x_re - w_im * x_im)
          y_im = sum_k (w_re * x_im + w_im * x_re)
        """
        n_total = self.n_state + self.n_input
        # Build stacked real-equivalent design matrix for all rows at once
        X: List[List[float]] = []
        Y: List[List[float]] = []
        for u_seq, y_seq in sequences:
            prev_z = [0] * self.n_state
            for u, y in zip(u_seq, y_seq):
                vec = list(prev_z) + list(u)
                re_vals = [q16_to_float(unpack_c64(w)[0]) for w in vec]
                im_vals = [q16_to_float(unpack_c64(w)[1]) for w in vec]
                # Complex feature encoding:
                # For real target row: [re_vals, -im_vals]
                # For imag target row: [im_vals,  re_vals]
                X.append(re_vals + [-v for v in im_vals])
                X.append(im_vals + re_vals)
                Y.append([q16_to_float(unpack_c64(w)[0]) for w in y])
                Y.append([q16_to_float(unpack_c64(w)[1]) for w in y])
                prev_z = list(y)

        # Solve (2*n_total) x n_state simultaneously
        coef = _solve_ridge(X, Y, alpha=alpha)
        for i in range(self.n_state):
            for k in range(n_total):
                wr = coef[k][i]
                wi = coef[n_total + k][i]
                if math.hypot(wr, wi) < prune_eps:
                    word = 0
                else:
                    word = c64_from_float(wr, wi)
                if k < self.n_state:
                    self.W[i][k] = word
                else:
                    self.B[i][k - self.n_state] = word

        return self.eval_complex(sequences)

    def eval_complex(
        self,
        sequences: Sequence[Tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]],
    ) -> dict:
        sq = sq_pers = abs_err = count = total_act = ticks = 0
        for u_seq, y_seq in sequences:
            preds = self.predict_sequence(u_seq)
            prev_y = [0] * self.n_state
            for p_vec, y_vec in zip(preds, y_seq):
                total_act += self.last_activity
                ticks += 1
                for p, y, py in zip(p_vec, y_vec, prev_y):
                    pr, pi = c64_to_float(p)
                    yr, yi = c64_to_float(y)
                    pyr, pyi = c64_to_float(py)
                    dr, di = pr - yr, pi - yi
                    dpr, dpi = pyr - yr, pyi - yi
                    sq += dr * dr + di * di
                    sq_pers += dpr * dpr + dpi * dpi
                    abs_err += abs(dr) + abs(di)
                    count += 2
                prev_y = list(y_vec)
        rmse_v = math.sqrt(sq / max(count, 1))
        pers_v = math.sqrt(sq_pers / max(count, 1))
        gain = (pers_v - rmse_v) / max(pers_v, 1e-12) * 100.0
        mean_act = total_act / max(ticks, 1)
        slots = max(self.total_connection_slots(), 1)
        return {
            "rmse": rmse_v,
            "mae": abs_err / max(count, 1),
            "persistence_rmse": pers_v,
            "vs_persistence_pct": gain,
            "mean_activity": mean_act,
            "skip_rate": 1.0 - (mean_act / slots),
        }

    # --- Continuous CSV pairing: pairs dimensions (x_{2k}, x_{2k+1}) into complex words ---
    def _rows_to_c64_seq(self, rows: Sequence[Sequence[float]]) -> List[List[int]]:
        assert self.mu is not None and self.sd is not None
        out: List[List[int]] = []
        n_c = self.n_state
        for r in rows:
            words: List[int] = []
            for k in range(n_c):
                i_re = 2 * k
                i_im = 2 * k + 1
                re = (r[i_re] - self.mu[i_re]) / self.sd[i_re]
                im = ((r[i_im] - self.mu[i_im]) / self.sd[i_im]) if i_im < self.dim else 0.0
                words.append(c64_from_float(re, im))
            out.append(words)
        return out

    def _c64_to_row(self, words: Sequence[int]) -> List[float]:
        assert self.mu is not None and self.sd is not None
        row: List[float] = []
        for k in range(self.n_state):
            re, im = c64_to_float(words[k])
            i_re = 2 * k
            i_im = 2 * k + 1
            row.append(re * self.sd[i_re] + self.mu[i_re])
            if i_im < self.dim:
                row.append(im * self.sd[i_im] + self.mu[i_im])
        return row

    def fit_csv_rows(
        self, rows: Sequence[Sequence[float]], val_fraction: float = 0.25, alpha: float = 1e-4
    ) -> dict:
        if len(rows) < 16:
            raise ValueError("Need at least 16 rows")
        self.dim = len(rows[0])
        n_c = (self.dim + 1) // 2
        if n_c != self.n_state or n_c != self.n_input:
            self.__init__(n_state=n_c, n_input=n_c)
            self.dim = len(rows[0])
        split = max(8, int(len(rows) * (1.0 - val_fraction)))
        tr_rows, va_rows = rows[:split], rows[split:]
        n = len(tr_rows)
        self.mu = [sum(r[j] for r in tr_rows) / n for j in range(self.dim)]
        self.sd = [
            max(math.sqrt(sum((r[j] - self.mu[j]) ** 2 for r in tr_rows) / max(n - 1, 1)), 1e-6)
            for j in range(self.dim)
        ]
        tr_seq = self._rows_to_c64_seq(tr_rows)
        va_seq = self._rows_to_c64_seq(va_rows)
        # Next-state prediction: input u_t = x_t, target y_t = x_{t+1}
        tr_m = self.fit_complex([(tr_seq[:-1], tr_seq[1:])], alpha=alpha)
        va_m = self.eval_complex([(va_seq[:-1], va_seq[1:])])
        return {"train": tr_m, "val": va_m, "complex_dim": n_c}

    def forecast_csv_rows(self, context_rows: Sequence[Sequence[float]], steps: int = 16) -> List[List[float]]:
        ctx = self._rows_to_c64_seq(context_rows)
        self.reset()
        last = ctx[0]
        for w in ctx:
            last = self.step(w)
        out: List[List[float]] = []
        for _ in range(steps):
            last = self.step(last)
            out.append(self._c64_to_row(last))
        return out

    # --- Binary 64-bit Frame with IEEE CRC32 ---
    def pack_frame(self) -> bytes:
        header = struct.pack(">2sH", b"D6", self.n_state)
        payload = struct.pack(f">{self.n_state}Q", *self.state)
        body = header + payload
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack(">I", crc)

    @staticmethod
    def unpack_frame(frame: bytes) -> List[int]:
        if len(frame) < 8 or frame[:2] != b"D6":
            raise ValueError("Invalid D6 frame header")
        body, crc_raw = frame[:-4], frame[-4:]
        expected = struct.unpack(">I", crc_raw)[0]
        actual = zlib.crc32(body) & 0xFFFFFFFF
        if expected != actual:
            raise ValueError(f"CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")
        _, n_state = struct.unpack(">2sH", body[:4])
        payload = body[4:]
        if len(payload) != 8 * n_state:
            raise ValueError("Frame payload length mismatch")
        return list(struct.unpack(f">{n_state}Q", payload))

    def verify(self, stress_ticks: int = 5000, seed: int = 11) -> dict:
        rng = random.Random(seed)
        seq = [
            [c64_from_float(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(self.n_input)]
            for _ in range(32)
        ]
        p1 = self.predict_sequence(seq)
        p2 = self.predict_sequence(seq)
        det_ok = (p1 == p2)

        # uint64 bit round-trip check
        rt_word = pack_c64(-123456789, 987654321)
        pack_ok = unpack_c64(rt_word) == (-123456789, 987654321)

        # CRC32 frame + tamper test
        frame = self.pack_frame()
        crc_ok = (self.unpack_frame(frame) == self.state)
        bad = bytearray(frame)
        bad[-1] ^= 0xFF
        tamper_caught = False
        try:
            self.unpack_frame(bytes(bad))
        except ValueError:
            tamper_caught = True

        # JSON hex uint64 round-trip
        reloaded = DiscreteComplexLinearAI64.from_dict(json.loads(json.dumps(self.to_dict())))
        json_ok = (reloaded.predict_sequence(seq) == p1)

        # Stress test & latency
        self.reset()
        self.overflow_events = 0
        t0 = time.perf_counter()
        for _ in range(stress_ticks):
            u = [c64_from_float(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(self.n_input)]
            out = self.step(u)
            for w in out:
                assert 0 <= w <= MASK64
        elapsed_us = (time.perf_counter() - t0) * 1e6 / max(stress_ticks, 1)

        return {
            "passed": det_ok and pack_ok and crc_ok and tamper_caught and json_ok,
            "bit_width": 64,
            "format": "uint64 = (int32 Q16.16 re << 32) | (int32 Q16.16 im)",
            "determinism_exact": det_ok,
            "pack_unpack_exact": pack_ok,
            "crc32_roundtrip_ok": crc_ok,
            "crc32_tamper_caught": tamper_caught,
            "json_roundtrip_ok": json_ok,
            "stress_ticks": stress_ticks,
            "overflow_saturated": self.overflow_events,
            "latency_us_per_tick": round(elapsed_us, 2),
            "active_connections": self.active_connections(),
            "total_connections": self.total_connection_slots(),
            "frame_bytes": len(frame),
        }

    def to_dict(self) -> dict:
        return {
            "format": "dcla-ai-64bit-v1.0",
            "frac_bits": FRAC_BITS,
            "n_state": self.n_state,
            "n_input": self.n_input,
            "dim": self.dim,
            "mu": self.mu,
            "sd": self.sd,
            "W_hex": [[f"0x{w:016x}" for w in row] for row in self.W],
            "B_hex": [[f"0x{b:016x}" for b in row] for row in self.B],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DiscreteComplexLinearAI64":
        m = cls(d["n_state"], d["n_input"])
        m.dim = d.get("dim", 2 * d["n_state"])
        m.mu = d.get("mu")
        m.sd = d.get("sd")
        m.W = [[int(s, 16) for s in row] for row in d["W_hex"]]
        m.B = [[int(s, 16) for s in row] for row in d["B_hex"]]
        return m

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "DiscreteComplexLinearAI64":
        return cls.from_dict(json.loads(Path(path).read_text()))


def load_csv_rows(path: str | Path) -> List[List[float]]:
    rows: List[List[float]] = []
    with Path(path).open("r", newline="") as f:
        for raw in csv.reader(f):
            if not raw:
                continue
            try:
                rows.append([float(v) for v in raw])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric rows found in {path}")
    return rows


def generate_coupled_wave(n_steps: int = 240, dt: float = 0.08) -> List[List[float]]:
    x1, v1, x2, v2 = 1.0, 0.0, -0.5, 0.4
    rows = []
    for _ in range(n_steps):
        rows.append([x1, v1, x2, v2])
        def deriv(a1, b1, a2, b2):
            return (
                b1,
                -2.2 * a1 - 0.12 * b1 + 0.5 * (a2 - a1),
                b2,
                -1.7 * a2 - 0.10 * b2 + 0.5 * (a1 - a2),
            )
        k1 = deriv(x1, v1, x2, v2)
        k2 = deriv(
            x1 + 0.5 * dt * k1[0],
            v1 + 0.5 * dt * k1[1],
            x2 + 0.5 * dt * k1[2],
            v2 + 0.5 * dt * k1[3],
        )
        x1 += dt * k2[0]
        v1 += dt * k2[1]
        x2 += dt * k2[2]
        v2 += dt * k2[3]
    return rows


def cmd_demo(_: argparse.Namespace) -> None:
    print("=== DCLA-AI-64 v1.0 (64-bit Q16.16 Complex Linear Algebra, zero deps) ===")
    rows = generate_coupled_wave(n_steps=260, dt=0.08)
    ai = DiscreteComplexLinearAI64(n_state=2, n_input=2)
    t0 = time.perf_counter()
    report = ai.fit_csv_rows(rows, val_fraction=0.25, alpha=1e-4)
    elapsed = time.perf_counter() - t0
    val = report["val"]
    print(
        f"Trained in {elapsed*1000:.1f} ms | complex_dim={report['complex_dim']} "
        f"| active_conn={ai.active_connections()}/{ai.total_connection_slots()} "
        f"| skip_rate={val['skip_rate']*100:.1f}%"
    )
    print(
        f"Validation | RMSE={val['rmse']:.6f}  MAE={val['mae']:.6f}  "
        f"Persistence={val['persistence_rmse']:.6f}  gain={val['vs_persistence_pct']:+.2f}%"
    )
    ver = ai.verify(stress_ticks=5000)
    print(
        f"Verify: passed={ver['passed']} | latency={ver['latency_us_per_tick']} us/tick "
        f"| frame={ver['frame_bytes']}B | CRC32={ver['crc32_roundtrip_ok']}/{ver['crc32_tamper_caught']}"
    )
    fc = ai.forecast_csv_rows(rows[-16:], steps=4)
    for k, r in enumerate(fc, start=1):
        print(f"  forecast+{k}: [{', '.join(f'{v:+.5f}' for v in r)}]")


def cmd_fit_csv(args: argparse.Namespace) -> None:
    rows = load_csv_rows(args.input)
    n_c = (len(rows[0]) + 1) // 2
    ai = DiscreteComplexLinearAI64(n_state=n_c, n_input=n_c)
    report = ai.fit_csv_rows(rows, val_fraction=args.val_fraction, alpha=args.alpha)
    ai.save(args.out)
    print(json.dumps({"saved": args.out, "report": report}, indent=2))


def cmd_predict_csv(args: argparse.Namespace) -> None:
    ai = DiscreteComplexLinearAI64.load(args.model)
    ctx = load_csv_rows(args.input)
    fc = ai.forecast_csv_rows(ctx, steps=args.steps)
    for k, r in enumerate(fc, start=1):
        print(f"step={k:02d}  [{', '.join(f'{v:+.6f}' for v in r)}]")
    if args.out:
        with Path(args.out).open("w", newline="") as f:
            csv.writer(f).writerows([[f"{v:.6f}" for v in r] for r in fc])
        print(f"Saved forecast to {args.out}")


def cmd_verify(args: argparse.Namespace) -> None:
    ai = DiscreteComplexLinearAI64.load(args.model)
    print(json.dumps(ai.verify(stress_ticks=args.ticks), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="64-bit Discrete Complex Linear Algebra AI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Train, evaluate vs persistence, verify, and forecast")
    p_demo.set_defaults(func=cmd_demo)

    p_fit = sub.add_parser("fit-csv", help="Train 64-bit complex AI on CSV time series")
    p_fit.add_argument("--input", required=True)
    p_fit.add_argument("--out", default="model64.json")
    p_fit.add_argument("--val-fraction", type=float, default=0.25)
    p_fit.add_argument("--alpha", type=float, default=1e-4)
    p_fit.set_defaults(func=cmd_fit_csv)

    p_pred = sub.add_parser("predict-csv", help="Forecast from CSV context")
    p_pred.add_argument("--model", required=True)
    p_pred.add_argument("--input", required=True)
    p_pred.add_argument("--steps", type=int, default=16)
    p_pred.add_argument("--out", default=None)
    p_pred.set_defaults(func=cmd_predict_csv)

    p_ver = sub.add_parser("verify", help="Run 64-bit integrity, CRC32, and stress test")
    p_ver.add_argument("--model", required=True)
    p_ver.add_argument("--ticks", type=int, default=5000)
    p_ver.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
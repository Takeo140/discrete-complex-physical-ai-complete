import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import dcla_ai_64bit as d64


class TestDCLAAI64v2(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        for re_q, im_q in [(0, 0), (d64.ONE_Q16, -d64.ONE_Q16), (d64.INT32_MAX, d64.INT32_MIN)]:
            w = d64.pack_c64(re_q, im_q)
            self.assertEqual(d64.unpack_c64(w), (re_q, im_q))

    def test_pw_tanh_properties(self):
        self.assertEqual(d64.pw_tanh_q16(0), 0)
        self.assertEqual(d64.pw_tanh_q16(d64.ONE_Q16), d64.ONE_Q16)
        self.assertEqual(d64.pw_tanh_q16(-d64.ONE_Q16), -d64.ONE_Q16)
        # Odd symmetry & hard cap at 2.0
        self.assertEqual(d64.pw_tanh_q16(10 * d64.ONE_Q16), d64.TWO_Q16)
        self.assertEqual(d64.pw_tanh_q16(-10 * d64.ONE_Q16), -d64.TWO_Q16)

    def test_stability_enforcement(self):
        ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2)
        ai.W = [
            [d64.c64_from_float(1.5, 0.2), d64.c64_from_float(0.3, -0.1)],
            [d64.c64_from_float(-0.2, 0.1), d64.c64_from_float(1.4, 0.0)],
        ]
        self.assertGreater(ai.spectral_radius(), 1.2)
        rho_after = ai.enforce_stability(0.95)
        self.assertLessEqual(rho_after, 0.96)

    def test_crc32_and_tamper(self):
        ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2)
        ai.state = [d64.c64_from_float(0.5, -0.25), d64.c64_from_float(-1.0, 0.75)]
        frame = ai.pack_frame()
        self.assertEqual(ai.unpack_frame(frame), ai.state)
        bad = bytearray(frame)
        bad[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            ai.unpack_frame(bytes(bad))

    def test_fit_linear_and_nonlinear_verify(self):
        rows = d64.generate_coupled_wave(n_steps=200, dt=0.08)
        for mode in (0, 1):
            ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2, nonlinear_mode=mode)
            rep = ai.fit_csv_rows(rows, val_fraction=0.25, alpha=1e-4, enforce_max_radius=0.99)
            self.assertGreater(rep["val"]["vs_persistence_pct"], 50.0)
            ver = ai.verify(stress_ticks=1000)
            self.assertTrue(ver["passed"])
            self.assertTrue(ver["noisy_rollout_bounded"])
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.json"
                ai.save(p)
                ld = d64.DiscreteComplexLinearAI64.load(p)
                self.assertEqual(ai.forecast_csv_rows(rows[-16:], 5), ld.forecast_csv_rows(rows[-16:], 5))

    def test_c99_bit_exact_parity(self):
        if shutil.which("gcc") is None:
            self.skipTest("gcc not installed")
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "bench_dcla64"
            subprocess.check_call(
                ["gcc", "-O2", "-Wall", "-Wextra", "-std=c99", str(here / "bench_dcla64.c"), "-o", str(bin_path)]
            )
            out_c = subprocess.check_output([str(bin_path)], text=True)
        matches = re.findall(
            r"mode=(\d+) tick=(\d+) z0=(0x[0-9a-f]+) z1=(0x[0-9a-f]+) act=(\d+)", out_c
        )
        self.assertEqual(len(matches), 8)
        W = [
            [0x0000e66600003333, 0xffffe6660000199a],
            [0x0000199a00000ccc, 0x0000ccccffffcccd],
        ]
        B = [
            [0x0000800000000000, 0x0000000000004000],
            [0x00000000ffffc000, 0x0000800000000000],
        ]
        U = [
            [0x00018000ffff0000, 0xffff40000000c000],
            [0x0000c00000014000, 0x00004000ffff8000],
            [0xfffe800000008000, 0x0001800000000000],
            [0x00000000fffec000, 0x0000c00000010000],
        ]
        for mode in (0, 1):
            ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2, nonlinear_mode=mode)
            ai.W, ai.B = W, B
            mode_rows = [m for m in matches if int(m[0]) == mode]
            for (_, t_s, z0_s, z1_s, act_s), u in zip(mode_rows, U):
                out = ai.step(u)
                self.assertEqual((out[0], out[1], ai.last_activity), (int(z0_s, 16), int(z1_s, 16), int(act_s)))


if __name__ == "__main__":
    unittest.main()

import csv
import json
import tempfile
import unittest
from pathlib import Path

import dcla_ai_64bit as d64


class TestDCLAAI64(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        cases = [
            (0, 0),
            (d64.ONE_Q16, -d64.ONE_Q16),
            (d64.INT32_MAX, d64.INT32_MIN),
            (-123456789, 987654321),
        ]
        for re_q, im_q in cases:
            w = d64.pack_c64(re_q, im_q)
            self.assertGreaterEqual(w, 0)
            self.assertLessEqual(w, d64.MASK64)
            self.assertEqual(d64.unpack_c64(w), (re_q, im_q))

    def test_complex_multiply_identity_and_j(self):
        # z * j should rotate (re, im) -> (-im, re)
        ai = d64.DiscreteComplexLinearAI64(n_state=1, n_input=1)
        ai.B[0][0] = d64.c64_from_float(0.0, 1.0)
        u = [d64.c64_from_float(1.5, -0.5)]
        out = ai.step(u)
        r, i = d64.c64_to_float(out[0])
        self.assertAlmostEqual(r, 0.5, places=4)
        self.assertAlmostEqual(i, 1.5, places=4)

    def test_zero_skip_activity(self):
        ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2)
        ai.B[0][0] = d64.c64_from_float(1.0, 0.0)
        ai.step([0, 0])
        self.assertEqual(ai.last_activity, 0)
        ai.step([d64.c64_from_float(1.0, 0.0), 0])
        self.assertEqual(ai.last_activity, 1)

    def test_crc32_frame_and_tamper(self):
        ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2)
        ai.state = [d64.c64_from_float(0.25, -0.75), d64.c64_from_float(-1.0, 0.5)]
        frame = ai.pack_frame()
        self.assertEqual(len(frame), 4 + 8 * 2 + 4)
        self.assertEqual(ai.unpack_frame(frame), ai.state)
        bad = bytearray(frame)
        bad[-1] ^= 0x01
        with self.assertRaises(ValueError):
            ai.unpack_frame(bytes(bad))

    def test_fit_save_load_forecast_and_verify(self):
        rows = d64.generate_coupled_wave(n_steps=160, dt=0.08)
        ai = d64.DiscreteComplexLinearAI64(n_state=2, n_input=2)
        report = ai.fit_csv_rows(rows, val_fraction=0.25, alpha=1e-4)
        self.assertGreater(report["val"]["vs_persistence_pct"], 50.0)

        ver = ai.verify(stress_ticks=500)
        self.assertTrue(ver["passed"])
        self.assertEqual(ver["overflow_saturated"], 0)

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "model64.json"
            ai.save(mpath)
            loaded = d64.DiscreteComplexLinearAI64.load(mpath)
            fc1 = ai.forecast_csv_rows(rows[-16:], steps=6)
            fc2 = loaded.forecast_csv_rows(rows[-16:], steps=6)
            self.assertEqual(fc1, fc2)

            # Verify JSON stores exact 64-bit hex strings
            raw = json.loads(mpath.read_text())
            self.assertTrue(raw["W_hex"][0][0].startswith("0x"))
            self.assertEqual(len(raw["W_hex"][0][0]), 18)


if __name__ == "__main__":
    unittest.main()

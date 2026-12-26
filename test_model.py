import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from cluster import MultiUnitCluster, UnitLink
from codec import (
    decode_iq,
    decode_scalar,
    encode_iq,
    encode_scalar,
    pack_delta_frame,
    unpack_delta_frame,
)
from make_example_params import build_example_parameters, demo_inputs, initial_state
from model import (
    IQ_LUT,
    UNIT_VECTORS,
    DiscreteComplexPhysicalAI,
    Parameters,
    Symbol,
    decode_weight,
    encode_weight,
    pack_state,
    pack_state_frame,
    quantize_vector,
    quantize_vector_int,
    unpack_state,
    unpack_state_frame,
)
from quantize import auto_gain_shift, build_parameters_from_matrices, quantize_matrix
from train import evaluate_model, generate_coupled_wave_dataset, train_coupled_wave_model
from verify import verify_model


class ModelTests(unittest.TestCase):
    def test_symbol_and_weight_encoding(self):
        self.assertEqual(Symbol(15, 3).code, 63)
        self.assertEqual(Symbol.from_code(63), Symbol(15, 3))
        self.assertEqual(Symbol(7, 0).normalized(), Symbol(0, 0))
        self.assertEqual(Symbol(7, 0).rotated(3), Symbol(0, 0))
        weight = encode_weight(9, 5, 1)
        self.assertEqual(decode_weight(weight), (9, 5, 1))

    def test_quantizer(self):
        self.assertEqual(quantize_vector(0, 0), Symbol(0, 0))
        self.assertEqual(quantize_vector(256, 0), Symbol(0, 1))
        self.assertEqual(quantize_vector(512, 0), Symbol(0, 2))
        self.assertEqual(quantize_vector(0, 768), Symbol(4, 3))

    def test_int_quantizer_parity_and_lut(self):
        for phase in range(16):
            for amp in range(4):
                code = (phase << 2) | amp
                ui, uq = UNIT_VECTORS[phase]
                self.assertEqual(IQ_LUT[code], (ui * amp, uq * amp))
        for shift in (0, 2, 4):
            for i_val in range(-1024, 1025, 128):
                for q_val in range(-1024, 1025, 128):
                    self.assertEqual(
                        quantize_vector_int(i_val, q_val, shift),
                        quantize_vector(i_val, q_val, shift),
                    )

    def test_parameter_round_trip(self):
        parameters = build_example_parameters()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.dcp"
            parameters.save(path)
            loaded = Parameters.load(path)
        self.assertEqual(loaded.sources, parameters.sources)
        self.assertEqual(loaded.weights, parameters.weights)
        self.assertEqual(loaded.input_map, parameters.input_map)
        self.assertEqual(loaded.output_map, parameters.output_map)
        self.assertEqual(loaded.gain_shift, parameters.gain_shift)

    def test_step_is_deterministic(self):
        parameters = build_example_parameters()
        first = DiscreteComplexPhysicalAI(parameters)
        second = DiscreteComplexPhysicalAI(parameters, use_int_quantizer=True)
        first.reset(initial_state())
        second.reset(initial_state())
        for tick in range(8):
            self.assertEqual(first.step(demo_inputs(tick)), second.step(demo_inputs(tick)))
            self.assertEqual(first.state_codes, second.state_codes)

    def test_bundled_test_vectors(self):
        root = Path(__file__).resolve().parent
        tv = json.loads((root / "test_vectors.json").read_text(encoding="utf-8"))
        model = DiscreteComplexPhysicalAI.load(root / "params" / "example.dcp", use_int_quantizer=True)
        model.reset(tv["initial_state"])
        for entry in tv["ticks"]:
            out = [s.code for s in model.step(entry["inputs"])]
            sha = hashlib.sha256(bytes(model.state_codes)).hexdigest()
            self.assertEqual(out, entry["outputs"])
            self.assertEqual(sha, entry["state_sha256"])

    def test_state_packing_and_frame(self):
        state = [Symbol(index % 16, index % 4) for index in range(256)]
        packed = pack_state(state)
        self.assertEqual(len(packed), 192)
        self.assertEqual(unpack_state(packed), state)
        frame = pack_state_frame(state, sequence=7, timestamp_ms=123456)
        sequence, timestamp, unpacked = unpack_state_frame(frame)
        self.assertEqual(sequence, 7)
        self.assertEqual(timestamp, 123456)
        self.assertEqual(unpacked, state)

    def test_codec_scalar_iq_and_delta_frame(self):
        self.assertEqual(encode_scalar(1.0, 1.0), Symbol(0, 3))
        self.assertEqual(encode_scalar(-1.0, 1.0), Symbol(8, 3))
        self.assertEqual(encode_scalar(0.0, 1.0), Symbol(0, 0))
        self.assertAlmostEqual(decode_scalar(Symbol(0, 3), 2.0), 2.0, places=5)
        self.assertAlmostEqual(decode_scalar(Symbol(8, 3), 2.0), -2.0, places=5)

        iq_sym = encode_iq(0.0, 1.0, 1.0)
        self.assertEqual(iq_sym, Symbol(4, 3))
        i_val, q_val = decode_iq(iq_sym, 1.0)
        self.assertAlmostEqual(i_val, 0.0, places=5)
        self.assertAlmostEqual(q_val, 1.0, places=5)

        prev = [Symbol(0, 1)] * 256
        curr = list(prev)
        curr[5] = Symbol(4, 2)
        curr[200] = Symbol(11, 3)
        delta = pack_delta_frame(prev, curr, sequence=9, timestamp_ms=500)
        self.assertLess(len(delta), 30)
        seq, ts, rebuilt = unpack_delta_frame(delta, prev)
        self.assertEqual((seq, ts), (9, 500))
        self.assertEqual(rebuilt, curr)

    def test_quantize_matrix(self):
        matrix = [[complex(1, 0), complex(0, 0.5), complex(-0.25, 0)]]
        sources, weights = quantize_matrix(matrix, fan_in=2, max_amplitude=1.0)
        self.assertEqual(sources, [[0, 1]])
        self.assertEqual(decode_weight(weights[0][0]), (0, 7, 0))
        self.assertEqual(decode_weight(weights[0][1]), (4, 4, 0))

    def test_build_parameters_from_matrices_and_auto_gain(self):
        w_curr = [[0j] * 256 for _ in range(256)]
        w_prev = [[0j] * 256 for _ in range(256)]
        for i in range(256):
            w_curr[i][i] = 1.0 + 0j
            w_prev[i][(i + 1) % 256] = 0.5j
        params = build_parameters_from_matrices(w_curr, w_prev)
        self.assertEqual(len(params.sources), 256)
        self.assertEqual(len(params.weights[0]), 32)
        sample_in = [[Symbol(ch % 16, 2) for ch in range(32)] for _ in range(6)]
        shift = auto_gain_shift(params, sample_in)
        self.assertTrue(0 <= shift <= 7)

    def test_multi_unit_cluster(self):
        p = build_example_parameters()
        cluster = MultiUnitCluster(
            {"a": DiscreteComplexPhysicalAI(p), "b": DiscreteComplexPhysicalAI(p)},
            links=[UnitLink("a", (0, 1, 2, 3), "b", (0, 1, 2, 3), phase_offset=1)],
        )
        cluster.units["a"].reset(initial_state())
        ext = {"a": [Symbol(ch % 16, 3) for ch in range(32)]}
        frames = {}
        outputs = {}
        for tick in range(8):
            outputs, frames = cluster.step(ext, timestamp_ms=tick * 10)
        self.assertEqual(len(frames["a"]), 205)
        self.assertEqual(len(outputs["a"]), 32)
        self.assertTrue(any(s.amplitude > 0 for s in cluster.units["b"].state))

    def test_training_and_verification_pipeline(self):
        params, metrics = train_coupled_wave_model(
            train_ticks=64, test_ticks=32, refine_rounds=0
        )
        self.assertGreater(metrics["refined_test"]["exact_symbol_acc"], 0.55)
        self.assertGreater(metrics["refined_test"]["exact_phase_acc"], 0.65)
        self.assertGreater(metrics["refined_test"]["phase_within_1bin_acc"], 0.95)
        with tempfile.TemporaryDirectory() as directory:
            p_path = Path(directory) / "trained.dcp"
            params.save(p_path)
            report = verify_model(p_path, test_vectors_path=None, zero_ticks=16, perturb_ticks=8)
            self.assertTrue(report["passed"])
            self.assertTrue(report["int_quantizer_parity"]["exact"])

        # Confirm held-out evaluation helper agrees with pure-integer inference
        inputs, targets = generate_coupled_wave_dataset(96, seed=42)
        m_int = DiscreteComplexPhysicalAI(params, use_int_quantizer=True)
        ev = evaluate_model(m_int, inputs[64:], targets[64:])
        self.assertGreater(ev["phase_within_1bin_acc"], 0.85)


if __name__ == "__main__":
    unittest.main()

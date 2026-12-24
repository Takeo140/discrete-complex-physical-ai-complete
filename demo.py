"""Run demos for the bundled example, trained wave predictor, and 2-unit cluster."""

from pathlib import Path

from cluster import MultiUnitCluster, UnitLink
from make_example_params import demo_inputs, initial_state
from model import DiscreteComplexPhysicalAI, Symbol
from train import evaluate_model, generate_coupled_wave_dataset


def run_example_demo(root: Path) -> None:
    print("=== 1. Example Local Phase-Coupled Model (32 ticks) ===")
    model = DiscreteComplexPhysicalAI.load(root / "params" / "example.dcp", use_int_quantizer=True)
    model.reset(initial_state())
    print("tick  output_phases(first8)  active  mean_amplitude")
    for tick in range(8):
        outputs = model.step(demo_inputs(tick))
        state = model.state
        active = sum(1 for symbol in state if symbol.amplitude > 0)
        mean_amplitude = sum(symbol.amplitude for symbol in state) / len(state)
        phases = " ".join(f"{symbol.phase:2d}" for symbol in outputs[:8])
        print(f"{tick:4d}  {phases}  {active:6d}  {mean_amplitude:.3f}")


def run_trained_demo(root: Path) -> None:
    trained_path = root / "params" / "trained.dcp"
    if not trained_path.exists():
        print("\n=== 2. Trained Model (skipped: run `python3 train.py` first) ===")
        return
    print("\n=== 2. Trained Coupled-Wave Predictor (pure-int inference, held-out test) ===")
    model = DiscreteComplexPhysicalAI.load(trained_path, use_int_quantizer=True)
    inputs, targets = generate_coupled_wave_dataset(192, seed=42)
    metrics = evaluate_model(model, inputs[128:], targets[128:])
    print(
        f"exact_symbol={metrics['exact_symbol_acc']*100:.1f}%  "
        f"exact_phase={metrics['exact_phase_acc']*100:.1f}%  "
        f"within_1bin={metrics['phase_within_1bin_acc']*100:.1f}%  "
        f"ang_err={metrics['mean_angular_error_deg']:.2f}deg  "
        f"amp_mae={metrics['amplitude_mae']:.3f}"
    )


def run_cluster_demo(root: Path) -> None:
    print("\n=== 3. Multi-Unit Cluster (2 x 256-state units via CRC16 DP frames) ===")
    u0 = DiscreteComplexPhysicalAI.load(root / "params" / "example.dcp", use_int_quantizer=True)
    u1 = DiscreteComplexPhysicalAI.load(root / "params" / "example.dcp", use_int_quantizer=True)
    link = UnitLink(
        src_unit="unit_a",
        src_channels=tuple(range(16)),
        dst_unit="unit_b",
        dst_channels=tuple(range(16)),
        phase_offset=1,
    )
    u0.reset(initial_state())
    cluster = MultiUnitCluster({"unit_a": u0, "unit_b": u1}, links=[link])
    for tick in range(4):
        ext = {"unit_a": [Symbol((tick + ch) % 16, 2) for ch in range(32)]}
        outputs, frames = cluster.step(ext, timestamp_ms=tick * 10)
        b_active = sum(1 for s in outputs["unit_b"] if s.amplitude > 0)
        print(
            f"tick={tick}  frame_sizes=({len(frames['unit_a'])},{len(frames['unit_b'])})B  "
            f"unit_b_active_outputs={b_active}/32"
        )


def main() -> None:
    root = Path(__file__).resolve().parent
    run_example_demo(root)
    run_trained_demo(root)
    run_cluster_demo(root)


if __name__ == "__main__":
    main()

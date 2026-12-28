# Discrete Complex Physical AI

An initial package containing the reference implementation of a discrete-complex linear-algebra physical AI model, including training, verification, communication, and multi-unit extension.

Learning is done externally. Standardized parameters (DCP1 format, about 16 KB) are loaded into the standard unit, which performs deterministic inference using integer arithmetic only.

## Core specification

| Item | Specification |
|---|---:|
| Phase | 16 levels, 4 bits |
| Amplitude | 4 levels, 2 bits |
| State | 256 elements |
| Connections | 32 per element |
| Input / output | 32 channels each |
| Weight | 1 byte per connection (delay 1 bit / amplitude 3 bits / phase 4 bits) |
| Parameters | 16,532 bytes (with CRC32 verification) |

Inference (`use_int_quantizer=True`) is completed with a 64-entry I/Q lookup table (`IQ_LUT`), integer addition, and phase determination by fixed-point tangent thresholds. No floating point, `atan2`, or division is needed at inference time.

## Running

- Inference, communication, verification, cluster: standard library only (Python 3.9+)
- Training (`train.py`): uses NumPy

```bash
python3 train.py          # externally train the coupled-wave prediction task and generate params/trained.dcp
python3 verify.py params/example.dcp --vectors test_vectors.json
python3 verify.py params/trained.dcp --vectors test_vectors_trained.json
python3 demo.py           # demo of the example model, trained model, and 2-unit cluster
python3 -m unittest -v    # run all unit tests
```

## Files

- `model.py`: reference implementation (`IQ_LUT`, pure-integer `quantize_vector_int`, DCP1 format, DP state frame)
- `quantize.py`: continuous complex matrices to sparse 32-connection quantization (`build_parameters_from_matrices`, `auto_gain_shift`)
- `train.py`: external training pipeline (discrete coordinate ascent against the exact integer quantizer + output alignment)
- `codec.py`: scalar / I-Q sensor encoding and decoding, differential state frame `DD` (SPEC §7)
- `cluster.py`: cluster execution connecting multiple 256-element units over CRC16-protected DP frames (SPEC §2, §7)
- `verify.py`: verification suite for CRC, test vectors, boundedness, perturbation response, and integer consistency (SPEC §8)
- `demo.py`: operation demo of the example model, trained model, and 2-unit connection
- `make_example_params.py`: generation of example order parameters and test vectors
- `test_model.py`: comprehensive unit tests
- `dcp_inference.h` / `bench_c99.c`: single-header pure-C99 inference
  engine and benchmark (trained model about 1.0 us/tick measured in
  the reference environment)
- `SPEC.md`: specification v1.0 (Normative)
- `params/example.dcp`, `params/example.json`, `test_vectors.json`: example model
- `params/trained.dcp`, `params/trained.json`, `test_vectors_trained.json`: trained model

## License

Apache-2.0

## Proof
Machine-checked invariants of the arithmetic core are in [proof/](proof/README.md). Learning and accuracy are measured, not proved.




## Maintenance Status & Disclaimer

This repository is published **as-is for archival and reference purposes only**. It is not actively maintained and will not receive future updates.

- **Issues & Pull Requests:** Not accepted. Bug reports, feature requests, and PRs will not be reviewed or merged.
- **Provenance & Verification:** Code and documentation in this repository include AI-generated content. Real-world physical behavior and safety constraints have not been verified.
- **Liability:** Provided "AS IS" without warranty of any kind. Use, modify, and redistribute at your own risk. You are free to fork this repository and continue development independently.
- **License:** Apache License 2.0

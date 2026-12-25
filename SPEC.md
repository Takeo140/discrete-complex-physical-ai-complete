# Discrete Complex Physical AI Specification v0.1

## 1. Purpose

This specification defines a discrete-complex linear-algebra physical AI model as a standard unit usable in manufacturing and control systems.

Learning is done externally. The standard unit receives standardized order parameters and executes deterministic inference only.

## 2. Basic symbol

One element is a 6-bit discrete complex symbol.

| Item | Bits | Value |
|---|---:|---|
| Phase | 4 | 0 to 15 |
| Amplitude | 2 | 0 to 3 |

The symbol code is `(phase << 2) | amplitude`.

Phase represents 16 directions on the complex plane. Amplitude 0 represents no signal, in which case the phase is normalized to 0.

## 3. Standard unit

| Item | Value |
|---|---:|
| State elements | 256 |
| Connections per element | 32 |
| Input channels | 32 |
| Output channels | 32 |
| Update | Synchronous update, 1 tick |
| State retention | Current state and state from 1 tick ago |

To scale up, connect multiple standard units and exchange state symbols by communication.

## 4. Weights

The weight of one connection is 1 byte.

| Bits | Meaning |
|---|---|
| 7 | Delay. 0 is the current state, 1 is the state from 1 tick ago |
| 6 to 4 | Amplitude. 0 to 7. 0 is disconnected |
| 3 to 0 | Phase rotation. 0 to 15 |

The connection destination is specified by 1 byte representing the state number.

## 5. Update rule

The next state of state element `i` is defined by the following equation.

```text
x_i(t+1) = Q(
    sum_j w_ij * x_j(t - d_ij)
  + sum_k v_ik * u_k(t)
)
```

Here `w_ij` is a state connection, `v_ik` is an input connection, `u_k` is an input symbol, and `Q` is quantization.

Complex rotation is calculated as the remainder of phase addition divided by 16. Rotated I/Q values are obtained from a 64-entry lookup table. Accumulation is done by integer addition.

## 6. Quantization

Let `r` be the magnitude of the I/Q accumulator. The magnitude of the unit vector is 256.

| Condition | Output amplitude |
|---|---:|
| `r < 128 << gain_shift` | 0 |
| `r < 384 << gain_shift` | 1 |
| `r < 640 << gain_shift` | 2 |
| Otherwise | 3 |

The output phase is the closest of the 16 phases to the angle of the accumulation vector. `gain_shift` is in the range 0 to 7 and is included in the order parameters.

By quantization, the state and output are structurally bounded.

## 7. Input and output

Input is symbols on 32 channels. Each channel is defined by an input map with a destination state and a 1-byte weight.

Output is symbols on 32 channels. Each channel is defined by an output map with a source state and a 1-byte weight. The phase of the output weight gives rotation, and amplitude 0 disables the output. The output amplitude retains the amplitude of the source state.

A scalar sensor value can be encoded with its sign as phase 0 or 8 and its magnitude as amplitude. An I/Q sensor value is quantized to the closest symbol.

## 8. Parameter format

Binary parameters consist of a 20-byte header and a payload. Numbers are little-endian.

| Item | Size |
|---|---:|
| Magic `DCP1` | 4 bytes |
| Version | 1 byte |
| State elements | 2 bytes |
| Connections | 1 byte |
| Input channels | 1 byte |
| Output channels | 1 byte |
| gain_shift | 1 byte |
| Reserved | 1 byte |
| Payload length | 4 bytes |
| Payload CRC32 | 4 bytes |

The payload is in the following order.

1. Connection destinations: 256 x 32 bytes
2. Weights: 256 x 32 bytes
3. Input map: 32 x 2 bytes
4. Output map: 32 x 2 bytes

The total payload is 16,512 bytes.

## 9. Communication format

State phases are packed 2 elements per byte, and amplitudes 4 elements per byte. A 256-element state is 192 bytes.

A state frame contains the following.

| Item | Size |
|---|---:|
| Magic `DP` | 2 bytes |
| Version | 1 byte |
| Sequence number | 2 bytes |
| Timestamp ms | 4 bytes |
| Payload length | 2 bytes |
| State payload | 192 bytes |
| CRC16-CCITT | 2 bytes |

In actual operation, only changed elements may be sent differentially. The differential format is defined according to the communication specification on the application side.

## 10. Learning and orders

Learning is done externally. When learning with a continuous complex model, select up to 32 strong connections per row and quantize phase and amplitude to this specification.

Order deliverables basically consist of the following.

- Binary parameters
- JSON-format parameters
- Bit-exact test vectors
- Verification results for stability and output range
- On-device verification results on the target equipment

## 11. Chip implementation

The operations required for inference are limited to the following.

- 4-bit phase addition
- 64-entry I/Q lookup
- Integer addition
- Quantization by angle-sector determination and comparison

No floating-point arithmetic, exponential functions, division, or general-purpose multipliers are needed. The processing time for 1 tick can be fixed, making it easy to match the deterministic response required in control systems.

## 12. Safety-side properties

- State amplitude is limited to a maximum of 3
- Output amplitude is limited to a maximum of 3
- Invalid input channels can be disconnected with weight amplitude 0
- Parameters detect corruption by CRC
- Communication frames detect corruption by CRC16

On the equipment side, separately provide a watchdog and transition to a safe state.

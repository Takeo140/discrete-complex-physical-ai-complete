# Discrete Complex Physical AI Specification v1.0 (Normative)

This specification is a normative specification whose purpose is to allow a **bit-exact inference and communication implementation to be built independently in another language or on other hardware, such as C / Rust / Go / Verilog / VHDL**, without reading the reference implementation (`model.py`).

- **Format identifier**: `DCP1` (Format Version: `1`)
- **Endianness**: All multi-byte integers are **little-endian**
- **License**: Apache-2.0

---

## 1. Discrete complex symbol (6 bits)

Each state element, input, and output is represented as an integer from 0 to 63 (6-bit unsigned).

| Bits | Name | Range | Meaning |
|---|---|---|---|
| `5:2` | `phase` | `0..15` | 16 phases on the complex plane ($2\pi \cdot \text{phase} / 16$) |
| `1:0` | `amplitude` | `0..3` | Discrete amplitude (`0` means no signal) |

```text
code = (phase << 2) | amplitude
phase = code >> 2
amplitude = code & 0x03
```

- **Normalization rule**: A symbol with `amplitude == 0` represents no signal, and any no-signal symbol produced by the quantizer, the output map, or `rotated()` must be **`code = 0` (`phase=0, amplitude=0`)**.
- **Note (state retention and packing)**: During communication packing (§6) and when loading via `reset()` / `set_state()`, the upper 4 bits of the input `code` may be retained as-is. However, in the inference accumulation (§4), elements with `amplitude == 0` must always be skipped.

---

## 2. Standard unit configuration

| Parameter | Fixed value |
|---|---:|
| `STATE_SIZE` (number of state elements) | `256` |
| `FAN_IN` (recurrent connections per element) | `32` |
| `INPUT_CHANNELS` | `32` |
| `OUTPUT_CHANNELS` | `32` |
| `PHASES` | `16` |
| `AMPLITUDES` | `4` |
| `UNIT_SCALE` | `256` |

The unit holds the following two state buffers.
- `current[256]`: state symbol codes at the current time $t$ (`uint8`)
- `previous[256]`: state symbol codes from 1 tick earlier, $t-1$ (`uint8`)

**Initialization (`reset`) rule**: When an initial state `initial_state` is given (if omitted, all elements are `0`), copy the same `initial_state` into **both** `current` and `previous`.

---

## 3. One-byte weight format

Every connection weight (recurrent connections, input map, output map) is one `uint8` byte.

| Bits | Name | Range | Meaning |
|---|---|---|---|
| `7` | `delay` | `0..1` | `0`: `current` (time $t$), `1`: `previous` (time $t-1$) |
| `6:4` | `weight_amp` | `0..7` | `0`: disconnected (no contribution), `1..7`: integer weight multiplier |
| `3:0` | `weight_phase` | `0..15` | Phase rotation amount (mod 16 addition) |

```text
weight = (delay << 7) | (weight_amp << 4) | weight_phase
weight_phase = weight & 0x0F
weight_amp   = (weight >> 4) & 0x07
delay        = (weight >> 7) & 0x01
```

---

## 4. Normative constant tables and bit-width requirements

### 4.1 Unit vector table `UNIT_VECTORS[16]` (fixed integer values)

To prevent rounding differences in other implementations, **embed the following 16 pairs of integer values `(I, Q)` as constants exactly as given**.

| `phase` | `I` | `Q` | `phase` | `I` | `Q` |
|---:|---:|---:|---:|---:|---:|
| `0` | `256` | `0` | `8` | `-256` | `0` |
| `1` | `237` | `98` | `9` | `-237` | `-98` |
| `2` | `181` | `181` | `10` | `-181` | `-181` |
| `3` | `98` | `237` | `11` | `-98` | `-237` |
| `4` | `0` | `256` | `12` | `0` | `-256` |
| `5` | `-98` | `237` | `13` | `98` | `-237` |
| `6` | `-181` | `181` | `14` | `181` | `-181` |
| `7` | `-237` | `98` | `15` | `237` | `-98` |

The 64-entry lookup table `IQ_LUT[64]` is defined for each `code = (phase << 2) | amplitude` as follows.

```text
IQ_LUT[code] = (UNIT_VECTORS[phase].I * amplitude, UNIT_VECTORS[phase].Q * amplitude)
```

### 4.2 Required bit widths to prevent integer overflow

The maximum contribution of one connection is `256 * 3 * 7 = 5,376`. If 32 recurrent connections and (in the worst case) all 32 input channels concentrate on a single state element, the accumulator bound is **`64 * 5,376 = 344,064`**.

| Variable | Recommended minimum type | Reason |
|---|---|---|
| `acc_i`, `acc_q` | **`int32_t`** | Maximum ±344,064 (ample margin against the `int32_t` limit of 2,147,483,647) |
| `mag_sq = acc_i^2 + acc_q^2` | **`int64_t` / `uint64_t`** | Maximum `236,760,072,192` (**overflows `int32_t`**) |
| `scaled_q = abs(acc_q) << 20` | **`int64_t` / `uint64_t`** | Maximum `360,777,252,864` (**overflows `int32_t`**) |
| `abs(acc_i) * TAN_BOUNDARIES[k]` | **`int64_t` / `uint64_t`** | Maximum `1,813,750,023,168` (**overflows `int32_t`**) |

---

## 5. Synchronous update rule and pure-integer quantization

### 5.1 One-tick inference procedure (strict order)

For the input symbol array `inputs[32]` at time $t$:

1. **State accumulation** (computed independently for each `target = 0..255`):
   - `acc_i = 0`, `acc_q = 0`
   - Recurrent connections `slot = 0..31`:
     - Skip if `weight_amp == 0`
     - `src_code = (delay ? previous : current)[sources[target][slot]]`
     - `sym_amp = src_code & 0x03`; skip if `sym_amp == 0`
     - `p = ((src_code >> 2) + weight_phase) & 0x0F`
     - `acc_i += UNIT_VECTORS[p].I * sym_amp * weight_amp` (or `IQ_LUT[(p << 2) | sym_amp]` × `weight_amp`)
     - `acc_q += UNIT_VECTORS[p].Q * sym_amp * weight_amp`
   - Input map `ch = 0..31` (**ignore the `delay` bit**):
     - Accumulate only if `input_map[ch].target == target` and `weight_amp != 0`
     - `in_code = inputs[ch]`
     - `sym_amp = in_code & 0x03`; skip if `sym_amp == 0`
     - `p = ((in_code >> 2) + weight_phase) & 0x0F`
     - Accumulate into `acc_i` and `acc_q` in the same way
   - `new_state[target] = quantize_vector_int(acc_i, acc_q, gain_shift)`
2. **Buffer swap** (performed synchronously after all 256 elements are computed):
   - `previous = current`
   - `current  = new_state`
3. **Output readout** (referencing **`current`** after the update, **ignoring the `delay` bit**):
   - For each `ch = 0..31`, read `(src, w_phase, w_amp) = output_map[ch]`.
   - `code = current[src]`, `amp = code & 0x03`
   - If `w_amp == 0` or `amp == 0`, `outputs[ch] = 0`
   - Otherwise, `outputs[ch] = (((code >> 2) + w_phase) & 0x0F) << 2 | amp`

### 5.2 Pure-integer quantization algorithm `quantize_vector_int(i, q, gain_shift)`

`gain_shift` ranges from `0..7`. The base amplitude thresholds are `AMP_THRESHOLDS = (128, 384, 640)`, and the fixed-point tangent thresholds (scale $2^{20}$) are the following constants.

```text
TAN_SHIFT = 20
TAN_BOUNDARIES = (208575, 700636, 1569305, 5271548)
```

1. **Amplitude determination** (`int64_t` comparison):
   ```text
   t0 = 128 << gain_shift
   t1 = 384 << gain_shift
   t2 = 640 << gain_shift
   mag_sq = (int64)i * i + (int64)q * q

   if      mag_sq < (int64)t0 * t0: return 0   // (phase=0, amplitude=0)
   else if mag_sq < (int64)t1 * t1: amp = 1
   else if mag_sq < (int64)t2 * t2: amp = 2
   else:                            amp = 3
   ```
2. **First-quadrant sector determination** (strictly using `<`):
   ```text
   ai = (i < 0) ? -(int64)i : (int64)i
   aq = (q < 0) ? -(int64)q : (int64)q
   sq = aq << 20

   if      sq < ai * 208575:  s = 0   // < 11.25 deg
   else if sq < ai * 700636:  s = 1   // < 33.75 deg
   else if sq < ai * 1569305: s = 2   // < 56.25 deg
   else if sq < ai * 5271548: s = 3   // < 78.75 deg
   else:                      s = 4   // >= 78.75 deg
   ```
3. **Quadrant expansion**:
   ```text
   if i >= 0 and q >= 0: phase = s
   if i >= 0 and q <  0: phase = (16 - s) & 0x0F
   if i <  0 and q >= 0: phase = (8 - s)  & 0x0F
   if i <  0 and q <  0: phase = (8 + s)  & 0x0F
   return (phase << 2) | amp
   ```

---

## 6. Binary parameter format (`DCP1`)

The total size is fixed at **`20 + 16,512 = 16,532` bytes**.

### 6.1 Header (20 bytes, struct `<4sBHBBBBBII`)

| Offset | Size | Type | Content |
|---:|---:|---|---|
| `0` | 4 | ASCII | Magic `DCP1` (`44 43 50 31`) |
| `4` | 1 | `uint8` | Version (`1`) |
| `5` | 2 | `uint16 LE` | `state_size` (`256`) |
| `7` | 1 | `uint8` | `fan_in` (`32`) |
| `8` | 1 | `uint8` | `input_channels` (`32`) |
| `9` | 1 | `uint8` | `output_channels` (`32`) |
| `10` | 1 | `uint8` | `gain_shift` (`0..7`) |
| `11` | 1 | `uint8` | Reserved (`0`) |
| `12` | 4 | `uint32 LE` | Payload length (`16512`) |
| `16` | 4 | `uint32 LE` | **IEEE CRC-32** of the payload (identical to `zlib.crc32`) |

### 6.2 Payload (16,512 bytes)

| Order | Region | Size | Layout |
|---:|---|---:|---|
| 1 | `sources` | `8,192 B` | `32 B` each in order `row = 0..255` (each element is a state index `0..255`) |
| 2 | `weights` | `8,192 B` | `32 B` each in order `row = 0..255` (one-byte weights of §3) |
| 3 | `input_map` | `64 B` | `(target_state_idx, weight)`, 2 bytes each, in order `ch = 0..31` |
| 4 | `output_map` | `64 B` | `(source_state_idx, weight)`, 2 bytes each, in order `ch = 0..31` |

---

## 7. Communication frame format (`DP` / `DD`)

### 7.1 Common header (11 bytes, struct `<2sBHIH`)

| Offset | Size | Type | Content |
|---:|---:|---|---|
| `0` | 2 | ASCII | Magic: `DP` (full state) or `DD` (differential state) |
| `2` | 1 | `uint8` | Version (`1`) |
| `3` | 2 | `uint16 LE` | Sequence number (0 to 65535, wraparound) |
| `5` | 4 | `uint32 LE` | Timestamp (milliseconds) |
| `9` | 2 | `uint16 LE` | Payload length (bytes) |

At the end of the frame, append a CRC-16 computed over the **entire header plus payload** as **2 bytes (`uint16 LE`)**.

### 7.2 `DP` full-state frame (fixed 205 bytes)

The payload length is `192` bytes.
- First `128` bytes (phase packing): for each pair of elements `k, k+1`, `((phase[k] << 4) | phase[k+1])`
- Last `64` bytes (amplitude packing): for each group of four elements `k..k+3`, `((amp[k] << 6) | (amp[k+1] << 4) | (amp[k+2] << 2) | amp[k+3])`

### 7.3 `DD` differential-state frame (variable length)

Store only the elements that changed from the previous state, in ascending order, as 2-byte pairs `(index: uint8, symbol_code: uint8)`. The payload length is even, with a maximum of `512` bytes (in practice, it is recommended to select `DD` only when `len(DD) < 205`).

### 7.4 CRC algorithm check values

| Scheme | Parameters | Expected value for `"123456789"` |
|---|---|---|
| **IEEE CRC-32** (for `DCP1`) | Polynomial `0x04C11DB7` (reversed `0xEDB88320`), init `0xFFFFFFFF`, xorout `0xFFFFFFFF` | **`0xCBF43926`** |
| **CRC-16/CCITT-FALSE** (for `DP`/`DD`) | Polynomial `0x1021`, init `0xFFFF`, refin=`false`, refout=`false`, xorout `0x0000` | **`0x29B1`** |

---

## 8. Conformance criteria

An independent implementation is proven to conform to this specification v1.0 by satisfying all of the following.

1. When loading a `DCP1` binary, verify the magic, version, size, and CRC-32, and reject invalid files.
2. For all 8 ticks of `test_vectors.json` (`example.dcp`, CRC32 `0xf290d018`) and `test_vectors_trained.json` (`trained.dcp`, CRC32 `0xd37eb05f`), the array of 32 output symbol codes and `SHA-256(bytes(current[0..255]))` match **exactly**.
3. Match the CRC test values of §7.4 (`0xCBF43926`, `0x29B1`), and reliably discard `DP` / `DD` frames with a single flipped bit.
4. For arbitrary inputs, every element of `current` and `outputs` stays within `0 <= code <= 63` (`amplitude <= 3`).

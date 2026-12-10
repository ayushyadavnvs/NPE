# NPE design change log

This log records every design change to the main IP. It starts at the original bird-vs-drone ShuffleNet IP and runs to the generic engine. Newest entries are at the bottom. Each entry gives:
- the commit,
- what changed in the hardware (HLS) and the compiler,
- why it changed,
- how it was verified,
- what it did to speed and resources.

Results are for the KV260 at a 5 ns target clock, from Vitis HLS 2022.2 csynth unless an entry says otherwise. "Model fps" comes from the cycle model (npe/compiler/cycles.py), which matched RTL co-sim within 0.3%.

Knob notation: a build is identified as PO/PI/PC/RQ/RQC.

| Knob | Meaning |
|---|---|
| PO | dense conv output words per cycle |
| PI | dense conv input words per cycle |
| PC | depthwise / pool channel words per cycle |
| RQ | depthwise words requantized per cycle |
| RQC | conv words requantized per cycle |

A word is P = 8 int8 channels.

---

## Part 1: History up to 2026-12-09

### 0. Starting point: bird-vs-drone IP (main, 59cab8a)
Location: `older_shufflnet_work/src`. Top level: `bird_drone_accel`.

The design was a fixed ShuffleNetV2 x0.5, 224x224, 3-class (other / bird / drone) accelerator.

- **Stem dataflow pipeline:** AXI-Stream RGB pixels go through conv1 (3x3, s2) with line buffers, then a 3x3 s2 maxpool, then the unit engine. The stem never stores a full map.
- **Unit engine:** a hard-coded program of ShuffleNet units (`unit_program.h`, made by `tools/gen_weights.py`) runs on these units:
  - one pointwise unit: 8 in x 16 out channels per cycle,
  - one 3x3 depthwise unit,
  - a separate concat + channel-shuffle "merge" pass,
  - a GAP + FC head.
- **Buffers:** X, T1, T2, B1, B2, all with ShuffleNet-specific roles.
- **Memories:** PW_W, DW_W, PW_Q, DW_Q, FC_W, FC_B, loaded over a 64-bit AXI-Stream.
- **Results:** 3.924 ns, so timing was missed by 0.27 ns in unit_pw. Worst case 5.43M cycles. LUT 48.5k, DSP 304, BRAM18 161, URAM 21.
- **Main limits:** MACs were busy only about 45% of the time, the merge pass cost an extra pass over every unit, and the design ran nothing but ShuffleNet.

### 1. CPU C-simulation harness (627b06a)
- **Change:** a g++ C-sim with the open-source ap_int headers, run against the 104 golden images.
- **Why:** to check every later change bit-exact without Vitis.
- **Verified:** 104/104 bit-exact.

### 2. Cycle model (1b26334)
- **Change:** `tools/ppa_model.py` estimates the cycles of an engine change before the RTL is written.

### 3. Merge folded into pw2 writes (6eedcd6)
- **Change:** each unit's pw2 now writes the concatenated, shuffled output straight into X, interleaved with branch 1. Output pairs are walked highest first, so the in-place write is safe.
- **Removed:** the separate merge pass and buffer B2.
- **Effect:** engine ideal cycles went from 347,653 to 305,317 (-12%), and the program from 72 to 56 layers.
- **Verified:** 104/104 bit-exact.

### 4. Explicit X banks (b55017e)
- **Change:** X became `X[2][N/2]` (even / odd words). Each bank gets exactly one read and one write statement per iteration. A downsample unit now runs pw1 before b1.pw, which removed buffer B1 from the pointwise path.
- **Why:** the cyclic ARRAY_PARTITION had pushed pw_loop to II=2.
- **Effect:**
  - pw_loop at II=1
  - 3.643 ns, timing met
  - 4.23M cycles worst case (-22%)
  - BRAM18 133 (-28)
  - LUT 47.7k
- **Lesson:** use explicit bank arrays, not cyclic partitioning with run-time addresses.

### 5. Generic ISA and NumPy reference (11358b4)
- **Change:** a layer-level instruction set (41 fields: op, buffers, shapes, strides, padding, signedness, epilogue) and a NumPy reference interpreter (`npe/ref/isa_ref.py`). ShuffleNet was lowered to it.
- **Why:** to run a set of models from ONNX instead of one hard-wired network.

### 6. Generic HLS engine, step by step
All of these run on the CPU test `npe.tests.test_engine`.

| Commit | Change |
|---|---|
| 9b93390 | Decoder and 1x1 conv unit: 8x8 MACs per cycle, any stride. Interleave (concat + shuffle) in place, as in fix 3. Banked buffers A/B/C. |
| 4293510 | Conv unit handles any KxK kernel, any stride and asymmetric padding. PAD_CONST word. IN image buffer and buffer S0. The stem is now an ordinary instruction. |
| 42758a0 | Depthwise unit (P MACs per cycle, any kernel and stride) with its own WD/QD memories. |
| 74b00d3 | Max pool, GAP and FC as separate units (ayush asked for GAP and FC to be separate). The OUT stream is int32. ShuffleNet runs end to end on the engine, 104/104 bit-exact. |
| 7c0b738 | AXI top level `npe_top`, `build.py` (writes npe_config.h and load.bin) and csynth.tcl. |

The top level `npe_top` has:
- an AXI-Lite control port: mode, count, n_out,
- `load_in`: 64-bit beats that fill PROG/W/WD/Q/QD,
- `img_in`: the image,
- `out`: the int32 results, with TLAST.

**7c0b738 csynth:** all loops II=1, 3.619 ns, LUT 41.6k (35%), DSP 194, BRAM18 59, URAM 47 (73%).

**Compared with the old IP:** fewer LUTs and DSPs, a faster clock, and any CNN built from the supported ops. The price is more URAM, because the whole program's weights and maps stay on chip.

### 7. Fused residual ADD and ReLU6 (624938a)
- **Change:** the conv epilogue computes `out = clamp((acc*M + b*Mb + rnd) >> S)`. Mb is stored in Q only when the build has ADD layers (NPE_HAS_ADD). The epilogue also supports ReLU6 (act_max).
- **Why:** MobileNetV2 and ResNet need residual adds.
- **Verified:** bit-exact on a MobileNetV2-shaped test net.
- **Effect:** the ShuffleNet build is unchanged at 41.7k LUT. The MNV2 x0.5@96 build is 42.7k LUT.

### 8. Parallelism knobs (40add83)
- **Change:**
  - PO/PI/PC set the MAC parallelism (P·P·PO·PI conv MACs).
  - Feature buffers are split into NB banks: a power of 2, at least max(2PO, PI, PC). Word w goes to bank w%NB.
  - `memplan.py` chooses URAM, BRAM or LUTRAM for each memory per board.
- **Why:** MACs were under-used, and each board needs its own size.

### 9. Shared requant: depthwise RQ (0aa96fe) and conv RQC (c9b4250)
- **Change:** a finished group's sums go to pending registers. They are requantized RQ (or RQC) words per cycle while the next group computes. Conv groups that are too short are stretched with idle cycles. Buffers a unit doesn't use are read at address 0.
- **Why:** requantizing every lane every cycle cost about 1.3k LUT and 3.6 DSP per lane. PC=8 builds were at 110-153% LUT.
- **Effect:** 4/1/8/1/1 fits: LUT 85%, 502 fps @200 MHz. The clock estimate went from 3.63 to 4.03 ns.

### 10. Conv loop order: output group outermost (b25a60b)
- **Change:** the conv loop order is now og, pixel, ky, kx, ig. Each group's weights are used for every pixel before moving on.
- **Why:** this is needed for DRAM weight streaming, since each weight is then fetched once per frame.
- **Effect:** model fps 4/1/8 619, 4/2/8 719. csynth 4/2/8: LUT 92%, BRAM 93%.

### 11. Faster image path, board files (575d545)
- **Change:**
  - IN is banked to PPB (4) pixels per AXI beat.
  - The stem packs P/IN_C pixels per conv word, which speeds up the 3-channel stem.
  - `board/bd_kv260.tcl` (block design: PS, 2 DMAs, engine) and `board/npe_driver.py` (PYNQ).
- **csynth:**

| Build | LUT | BRAM | URAM | DSP |
|---|---|---|---|---|
| 4/1/8 | 82% | 75% | 95% | 30% |
| 4/2/8 | 93% | 93% | 87% | 40% |

The clock estimate was 4.03 ns.

- **RTL co-sim PASS at 4/2/8/1/1:**
  - ShuffleNet: 278,435 cycles, 718 fps.
  - MNV2 x0.5: 150,392 cycles, 1,330 fps.

### 12. DRAM weight streaming (7b02604 to 5e36e88, merged in 8c3cfe6)
- **Change:**
  - New instruction field `w_stream`.
  - The streamed layers' W words live in DRAM (`weights_dram.bin`). Only their Q words stay on chip.
  - A separate `npe_wfetch` IP (m_axi, 4 KB bursts) feeds npe_top's new `w_in` AXI-Stream into a ring at the end of W.
  - The conv and depthwise loops take in one beat per cycle while the ring has room. A streamed conv waits until a group is in, then reuses it for every pixel.
  - Timing fixes in the conv unit: registered flags, constant-slice Q selection, and ring address = W address + a per-group offset.
  - `build.py --stream none|all|auto`.
- **Why:** MobileNetV2 1.0 and larger models do not fit on chip.
- **Co-sim PASS at 4/1/8/1/1 with all layers streamed (5ccff7b):**

| Model | Cycles | fps | LUT | BRAM | URAM | Clock |
|---|---|---|---|---|---|---|
| ShuffleNet | 323,615 | 618 | 85% | 95% | 100% | 4.163 ns |
| MNV2 1.0@128 | 566,669 | 353 | 94% | 81% | 87% | 4.163 ns |

  The wfetch IP alone is 2.9k LUT at 3.65 ns.
- **Open problem:** utilization is still high after streaming. The causes, which part 2 addresses:
  - All activations stay on chip.
  - URAM is used in whole 8-bank groups.
  - Q/QD are very wide and shallow.
  - The planner fills whatever URAM is freed.
  - Each unit has its own buffer read/write network.

---

## Part 2: Resource fixes (approved by ayush on 2026-12-09)
`npe/DESIGN_LOG.md` gets one entry per fix below, written as it lands.

### R1. Q and QD hold one requant cycle per word
- **HLS:**
  - `npe_qword_t` is RQC quant blocks wide (was PO blocks), and `npe_qdword_t` is RQ blocks wide (was PC blocks). These are defined in `npe_types.h`.
  - A conv output group takes `NPE_QG = ceil(PO/RQC)` consecutive Q words. A depthwise channel group takes `NPE_QDG = ceil(PC/RQ)` QD words.
  - The requant stage reads block j of word `pend_q` with a constant slice, and steps `pend_q` by one each time it moves on by RQC (or RQ) words.
  - The per-block select multiplexer in `npe_conv.h` and `npe_dwconv.h` is gone.
- **Compiler:**
  - `pack.py` writes Q and QD in the new layout and zero-pads past PO/PC.
  - FC Q words are padded to the new width.
  - `memplan.py` and `build.py` use the new widths.
- **Why:** each cycle reads only the blocks it requantizes. At 4/x/8/1/1, Q goes from 2304 to 576 bits wide and QD from 4608 to 576 bits. The memory is deeper and narrower and takes fewer RAM columns. The block-select multiplexers disappear.
- **Verified:** CPU bit-exact for ShuffleNet, MobileNetV2 and random layers, at 1/1/1/1/1, 4/1/8/1/1, 4/2/8/1/1, 2/1/8/2/2 and 4/1/8/3/3. Settings where RQ and RQC do not divide PO and PC are included. The resulting csynth numbers are in R2.

### R2. Balanced memory planner with margin
- **Compiler (`memplan.py`):** the planner used to pick the plan with the fewest LUTRAM LUTs. That filled URAM to 95-100%. It now picks the plan whose fuller RAM (URAM or BRAM, as a share of the board) is least full, then the fewest LUTRAM LUTs, then the fewest blocks. It tries three budgets in order:
  1. 15% of URAM and BRAM kept free, LUTRAM at most 5% of LUTs.
  2. Full RAM budgets, LUTRAM at most 5% of LUTs.
  3. LUTRAM at most 25% of LUTs.
- **R3 is part of this fix:** a feature buffer whose banks are shallow now goes to BRAM, instead of each bank taking a whole URAM. Before, the planner chose URAM for every buffer because it had room.
- **Memory estimates at x/x/8/1/1 (before → after):**

| Build | URAM | BRAM36 | LUTRAM LUTs |
|---|---|---|---|
| ShuffleNet resident 4/1/8 | 61 → 53 | 104 → 104 | 6.1k → 5.0k |
| ShuffleNet streamed 4/1/8 | 64 → 40 | 125 → 85 | 0 → 5.0k |
| ShuffleNet streamed 4/2/8 | 56 → 48 | 97 → 97 | 6.1k → 0 |
| MNV2 1.0@128 streamed 4/1/8 | 56 → 52 | 104 → 117 | 12.3k → 0 |
| MNV2 x0.5@96 resident 4/1/8 | 57 → 41 | 78 → 95 | 6.1k → 0 |

- **Verified:** CPU bit-exact as in R1. Top-level C sim also passed:
  - ShuffleNet streamed 4/1/8/1/1: 10/10.
  - ShuffleNet 4/2/8/2/3: 10/10.
  - MNV2 1.0@128 streamed with a 30%-starved weight stream: 2/2.
  - MNV2 x0.5 4/2/8/1/1: 2/2.
- csynth results are in "Results of R1–R4a" below.

### R4a. One window unit for depthwise, max pool and GAP
- **HLS:**
  - `npe_pool.h` and `npe_gap.h` are removed. Their instructions now run on the depthwise loop (`npe_dwconv.h`), which becomes the "window unit". It has one buffer read network, one write network and one address generator, shared by the three ops.
  - **Max pool:** the same loop, but each lane keeps a maximum instead of a sum of products. Padding taps are skipped. The PC words of a group are written in its last tap cycle without requant, through the same write network: the write port is muxed between the pending depthwise requant and the pool result.
  - **GAP:** the decoder (`npe_decode.h`) turns it into one a_h x a_w window with weight 1 and one channel word per group. The int32 sums go to V in the last tap cycle. It still processes one input word per cycle, as before.
  - Only depthwise runs the requant drain cycles. Pool and GAP also take in weight-stream beats now, which gives the fetcher more time.
- **Compiler:** none. `cycles.py` uses the window unit's pipeline depth for pool and GAP.
- **Why:** each unit had its own copy of the 4-buffer x NB-bank read and write rotators and its own address counters. Before this change, pool alone was about 10k LUT at PC 8.
- **Verified:**
  - CPU bit-exact for ShuffleNet, MobileNetV2 and random layers (pool and GAP of random shapes are included), at 1/1/1/1/1, 4/1/8/1/1, 4/2/8/1/1, 2/1/8/2/2 and 4/1/8/3/3.
  - Top-level C sim: ShuffleNet streamed 20/20, MNV2 x0.5 4/2/8 2/2, and MNV2 1.0@128 streamed with a 30%-starved stream 2/2.
  - csynth results are in "Results of R1–R4a" below.

### Results of R1–R4a (csynth on KV260 at 5 ns, Vitis HLS 2022.2)
LUT, BRAM_18K and URAM give the board share in brackets.

| Build | Commit | Clock | LUT | FF | DSP | BRAM_18K | URAM |
|---|---|---|---|---|---|---|---|
| ShuffleNet streamed 4/1/8/1/1 | 5ccff7b (before) | 4.163 | 99,575 (85%) | 60,918 | – | 276 (95%) | 64 (100%) |
| | 5f5b44b (R1–R3) | 4.163 | 94,201 (80%) | 55,680 | 381 | 196 (68%) | 40 (62%) |
| | 77f56f6 (+R4a) | 4.163 | 92,086 (78%) | 58,531 | 370 | 180 (62%) | 40 (62%) |
| MNV2 1.0@128 streamed 4/1/8/1/1 | 5ccff7b (before) | 4.163 | 110,171 (94%) | 80,213 | – | 234 (81%) | 56 (87%) |
| | 5f5b44b | 4.163 | 92,405 (78%) | 55,830 | 390 | 259 (89%) | 52 (81%) |
| | 77f56f6 | 4.163 | 90,166 (76%) | 58,672 | 379 | 259 (89%) | 52 (81%) |
| ShuffleNet resident 4/2/8/1/1 | 5f5b44b | 3.640 | 101,294 (86%) | 55,693 | 508 | 271 (94%) | 56 (87%) |
| | 77f56f6 | 3.640 | 99,211 (84%) | 58,621 | 497 | 271 (94%) | 56 (87%) |
| MNV2 x0.5@96 resident 4/2/8/1/1 | 5f5b44b | 3.640 | 98,847 (84%) | 55,877 | 518 | 279 (96%) | 61 (95%) |
| | 77f56f6 | 3.640 | 96,852 (82%) | 58,740 | 507 | 263 (91%) | 61 (95%) |

- **Loops:** every pipelined loop is II=1. The outer run_program and fc_out_word loops are not pipelined, by design, as before.
- **RTL co-sim** on 77f56f6, ShuffleNet streamed 4/1/8/1/1, 1 golden image: PASS. 323,597 cycles against 323,615 before, so fps is unchanged at 618 @200 MHz.
- **What each fix gave:**
  - R1–R3 give most of the saving: in the streamed builds, URAM 100% → 62% (ShuffleNet), LUT −5k to −18k, FF −5k to −24k.
  - R4a alone gives about −2.1k LUT and −11 DSP per build, but +2.9k FF.
- **Still open:**
  - In MNV2 streamed, BRAM rose from 81% to 89%, because the planner moved buffers from URAM into BRAM to balance them.
  - The resident 4/2/8 builds are still at 91–96% BRAM or URAM.
  - Resident builds report a harmless SYN 201-303 warning: W's bind_storage points at an array HLS had already removed.

---

## Part 3: YOLO support (started 2026-12-09)

### Y0. Merge the ONNX front end and the OUT op into the engine branch
- **HLS:** `npe_out.h` (op OUT, feature map of A to the OUT stream as int32, HWC order, only in builds whose program has an OUT: `NPE_HAS_OUT`) joins the engine. `npe_engine.h` dispatches it after FC. It reads through the shared `npe_read_ab` network, so it adds no new buffer ports. The separate pool and GAP units from the front-end branch stay removed (R4a window unit).
- **Compiler:** `npe/frontend/` (ONNX importer, PTQ, TFLite converter, FOMO model). `pack.py` sets `NPE_HAS_OUT`. `cycles.py` costs OUT at one cycle per lane. `test_onnx_import --hw` now links `npe_wfetch.cpp` and falls back to DRAM weight streaming when weights do not fit.
- **Why:** detection heads end in feature maps, not an FC.
- **Verified:** `test_engine` (ShuffleNet 59, MobileNetV2 54, random 110 instructions) bit-exact at 1/1/1. Top-level C sim: ShuffleNet golden 4/4 at 4/1/8, ShuffleNet via ONNX 2/2, FOMO (OUT) 2/2.
- **Resources:** unchanged for builds without OUT (the unit is compiled out).

### Y1. Activation table (act LUT), 2x nearest upsample, shared-buffer views
- **ISA:** act `LUT` (3) and op `UPSAMPLE` (6). LUT: the accumulator is requantized to a signed int8 pre-activation, a per-layer 256-entry table gives the output byte (already in the output's scale), and with the ADD epilogue the rounded `b * Mb >> S` is added after the table, then clamped. This covers SiLU, LeakyReLU, sigmoid, h-swish and the YOLO bottleneck `x + act(conv(x))` in one instruction. UPSAMPLE: `out(y, x) = A(y // 2, x // 2)`. No new instruction fields.
- **HLS:**
  - `npe_conv.h` (only with `NPE_HAS_LUT`): before the loop the table (stored after the layer's Q words) is copied into one 256 x 8 LUTRAM per requantized lane, RQC * P copies, 256 cycles. The requant stage then does requant to int8, table read, add of the rounded residual, clamp.
  - `npe_dwconv.h` (window unit, only with `NPE_HAS_UP`): upsample runs as a 1x1 max pool whose input pixel moves on every second output column and row. Two extra conditions on the address counters, no new ports.
  - `npe_decode.h`: `up`, `lut`, `o_signed`; upsample is decoded to a 1x1, stride 1 window.
- **Compiler:** `pack.py` packs the table after the Q words, sets `NPE_HAS_LUT` / `NPE_HAS_UP`, and now allows a pool, upsample or conv to read and write the same buffer when the two views share no element (needed when concat parts live in one buffer, e.g. SPPF and C2f). `cycles.py` costs the table copy and upsample.
- **Why:** SiLU / LeakyReLU and the neck upsample are what YOLOv3/4/5/7/8-tiny/n need beyond the existing ops.
- **Verified:** `test_engine` bit-exact (ShuffleNet 59, MNV2 54, random 120 incl. LUT convs with and without ADD and upsample) at 1/1/1/1/1, 4/1/8/1/1, 4/2/8/1/1, 2/1/8/2/2, 4/1/8/3/3. Mutating the table index or the upsample column step makes the random suite fail (checked).
- **Resources (estimate, not synthesized):** builds without LUT or upsample are unchanged (compiled out). With LUT: RQC * P LUTRAM copies of 256 x 8 (about 32 LUTs each, ~260 LUTs at RQC 1) plus one int8 requant clamp and a 12-bit add per lane.

### Y2. YOLOv8n end to end: importer, int16 tables, word-addressed bases, results out concurrently
- **ISA / reference:** act LUT tables hold 256 **int16** values (were bytes) in the output's scale, so with the ADD epilogue an activation value past the output range can still be brought back by the residual before the final clamp. `Machine.run` returns all OUT results in program order when there are several heads.
- **HLS:**
  - `npe_conv.h`: table copies are 256 x 16 (LUTRAM), loaded 16 bits per cycle from the Q words; sum is 18 bits before the clamp.
  - `npe_decode.h`: tensor bases (`a_base`, `b_base`, `o_base`) in the engine's program are now **word** addresses. The 16-bit fields used to be element addresses, which capped a buffer at 64 KB; YOLOv8n needs 152 KB in S0.
  - `npe_top.cpp`: a run is now `npe_exec` (image in + program) and `npe_send` (results out with TLAST) in a DATAFLOW region with a 64-deep FIFO. Before, all results waited in a FIFO `NPE_OUT_MAX` deep until the program ended: for YOLOv8n's heads that would be 108,864 int32 (~97 BRAM36).
- **Compiler:**
  - `pack.py` divides the bases by P in the hardware program and packs int16 tables. `memplan.py` raises ValueError when nothing fits.
  - `onnx_import.py`: SiLU (`x * sigmoid(x)`), LeakyReLU, HardSigmoid, HardSwish folded into the producing conv as act LUT; `x + act(conv)` (YOLO bottleneck) as LUT + ADD, with the table reproducing the model's own quantization of the activation; Resize 2x nearest as UPSAMPLE; concat parts can now be read by other layers, views that together form a whole tensor (C2f split) are stored once, and anything else gets a 1x1-pool copy; several graph outputs become several OUT instructions.
  - `ptq.py`: the pre-activation is quantized (table index), `sigmoid` inside SiLU is not; Resize shares its input's scale.
  - `frontend/yolo.py`: export of Ultralytics weights to ONNX with the 6 raw head maps (box DFL logits, class logits per stride), and the host side: DFL, anchor decode, sigmoid, NMS in NumPy. `models.py`: `yolov8n` (192 x 192, COCO weights).
- **Why:** first YOLO on the engine. Everything after the head convs is cheap and stays on the ARM.
- **Verified:**
  - YOLOv8n @192: 77 instructions (63 conv, 6 pool, 2 upsample, 6 OUT). Every instruction within 1 LSB of ONNX Runtime on its own inputs.
  - HLS top level C sim, weights streamed from DRAM: 2/2 images bit-exact vs the reference.
  - Detections (`tests/test_yolo.py`) vs the float model: bus.jpg 6/6 boxes matched (mean IoU 0.90), zidane.jpg 2/3 (the miss is a 0.34-score tie). Calibration used the 64 bird/drone board images, not COCO.
  - Regression: `test_engine` bit-exact at 1/1/1/1/1 and 4/2/8/3/3; `test_top` ShuffleNet golden (also streamed) and MNV2; ShuffleNet golden via ONNX 104/104; FOMO and ShuffleNet through the top level.
- **Estimates (cycle model + memplan, KV260 @200 MHz, all dense weights streamed, not synthesized):**

| Knobs | fps @192 | URAM | BRAM36 | LUTRAM LUTs |
|---|---|---|---|---|
| 1/1/1 | 31 | 24 | 53 | 0.8k |
| 2/1/4 | 60 | 35 | 83 | 3.4k |
| 4/1/8 | 103 | 44 | 95 | 28k |
| 4/2/8 | 178 | 44 | 114 | 29k |

  Weight traffic is 3.1 MB per frame (~320 MB/s at 103 fps). The 4/x/8 builds put a lot in LUTRAM; the plan will need checking against csynth.

---

## Part 4: Feature-map tiling to DRAM (approved by ayush on 2026-12-10: "make it generic")

### T1. DRAM feature memory, LOAD / STORE, generic tiling pass
- **ISA:** buffer `D` (the feature memory in DRAM) and ops `LOAD` (D view to on-chip view) and `STORE` (on-chip view to D view). Both sides are ordinary views (H x W x C, pixel stride, channel offset), so a row strip of a big tensor, a channel range of a concat, or a whole tensor are all one instruction. New field `d_page`: the high 16 bits of the D view's 32-bit word address (up to 32 GB). On a layer reading the image, `d_page` + `a_base` is the first pixel, so an image layer can run on a strip of the image too.
- **HLS:**
  - `npe_dma.h` (only with `NPE_HAS_DMA`): one word per cycle, pixel by pixel, through the existing on-chip read / write networks on one side and the new `FM` pointer on the other.
  - `npe_top`: new AXI master port `fm` (bundle `fmem`, depth `NPE_FM_WORDS`), address set once by the host over AXI-Lite. `FM` is passed with the feature buffers (`NPE_BUF_PARAMS`).
  - `npe_decode.h`: D views get `d_page << 16` added; the image base is a pixel address.
- **Compiler:**
  - `compiler/tiling.py`: `split(I, tiles)` takes **any** instruction whose A, B or output view is in D and returns the LOAD / strip / STORE sequence. It knows only how each op maps output rows to input rows (windowed ops: conv, depthwise, pool; upsample; row-for-row: OUT, copies) and fixes the top and bottom padding per strip. The strip height is the largest that fits the three tiles. GAP is never split (its input must fit a tile). No model or front-end knowledge in it, so later ops only need their row mapping.
  - `onnx_import.py`: `import_model(model, dram_kb=, tile_kb=)`. Storage groups larger than `dram_kb` go to D (own interval allocator with liveness reuse). Three tiles (`a`, `b`, `o`) are reserved on chip; tile `a` and tile `b` are kept in different buffers, and an on-chip operand read together with a tile avoids that tile's buffer.
  - `pack.py`: strips of a layer share one packed weight set (resident) or one set of Q words (streamed); bases of D views and of the image are split into `d_page` + low 16 bits.
  - `wstream.py`: a tiled layer's weights stay on chip if at most 16 KB, otherwise they stream again for every strip.
  - `cycles.py`: LOAD / STORE at one word per cycle plus 60 cycles of DDR latency.
- **Verified:**
  - The tiled reference program gives results identical to the untiled one: YOLOv8n @192 (`dram_kb` 32), YOLOv8n @320 (64), MobileNetV2 1.0 @224 (64).
  - HLS top level C sim, tiled, weights streamed: YOLOv8n @192 1/1, YOLOv8n @320 1/1, MobileNetV2 @224 1/1, bit-exact vs the reference.
  - `test_engine`: random LOAD / STORE cases at DRAM addresses above 64K words (mutating the page shift makes them fail), at 1/1/1/1/1 and 4/2/8/3/3. ShuffleNet golden 104/104 via ONNX; `test_top` ShuffleNet streamed and MNV2.
  - Detections, YOLOv8n @320 tiled (`tests/test_yolo.py yolov8n_320 64`): bus.jpg 5/5 boxes (mean IoU 0.96), zidane.jpg 2/2 (0.99) vs the float model.
- **Estimates (cycle model + memplan, KV260 @200 MHz, not synthesized):**

| Model | Build | dram_kb | fps | DMA share | Feature DDR traffic | Fits KV260 |
|---|---|---|---|---|---|---|
| YOLOv8n @320 | 1/1/1 | 64 | 10.6 | 5% | 7.6 MB/frame | yes |
| YOLOv8n @320 | 2/1/4 | 64 | 19.5 | 9% | 7.6 MB | yes |
| YOLOv8n @320 | 4/1/8 | 64 | 31.6 | 15% | 7.6 MB | yes |
| YOLOv8n @320 | 4/1/8 | 128 | 33.7 | 10% | 4.5 MB | yes |
| MobileNetV2 @224 | 1/1/1 | 64 | 22.8 | 19% | 12.9 MB | yes |
| MobileNetV2 @224 | 4/1/8 | 64 | 60.9 | 50% | 12.9 MB | no: the 1000-class fc |

- **Known limits, next steps:**
  - The DMA moves one 8-byte word per cycle and does not overlap with compute. That is the 15-50% DMA share above. Next: NB words per cycle (a 512-bit AXI port at NB 8) and double-buffered tiles (LOAD of the next strip during the current one).
  - Each layer goes to DRAM and back; fusing 2-3 layers per strip would cut the traffic.
  - The fc layer packs one P x P block per W word, so at PO x PI > 1 most of each W word is empty, and fc cannot stream: MobileNetV2's 1000-class fc alone is 5 MB of W at 4/1/8. Not a tiling issue, but it is what stops MNV2 @224 at 4/1/8.
  - The input image still sits whole in IN (307 KB at 320 x 320).
- **Board (T1 follow-up):** `bd_kv260.tcl` connects `npe_top`'s `m_axi_fmem` to S_AXI_HP2_FPD; `npe_driver.py` allocates the feature memory (`fm_words` in `board.json`) and writes its address once in `load()`. Not run on the board yet.

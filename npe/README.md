# NPE: general CNN engine (work in progress)

The generic successor of `older_shufflnet_work/`. Plan and instruction-format
rationale: the "Generalization plan" section of the project analysis doc.

| Path | What it is |
| --- | --- |
| `compiler/isa.py` | The instruction set: one 16-bit-field instruction per layer, semantics in its docstring. `python3 -m npe.compiler.isa` regenerates `isa/npe_isa.h` |
| `ref/isa_ref.py` | NumPy interpreter of the instruction set; the definition every other part is checked against |
| `frontend/onnx_import.py` | ONNX importer: a quantized (QDQ) ONNX model to the program, weights and buffer plan (layouts for channel counts that are not multiples of 8, concat + shuffle as INTERLEAVE, residual Add as the ADD epilogue) |
| `frontend/ptq.py` | Hardware-aware post-training quantizer: float ONNX to QDQ ONNX the importer takes (BN and input normalization folded, shared concat scales) |
| `frontend/tflite2onnx.py` | TFLite int8 model to QDQ ONNX, integers kept (MLPerf Tiny ResNet-8, DS-CNN, VWW, anomaly detection: an MLP becomes 1x1 convs on a 1 x 1 map) |
| `frontend/fomo.py` | FOMO-style detector: MobileNetV2 trunk cut at stride 8 + 1x1 conv head, a per-cell class map output (random head: an engine test, not a trained detector) |
| `frontend/export_golden.py` | The golden ShuffleNet x0.5 `weights.bin` as QDQ ONNX (exact requant integers in metadata) |
| `frontend/models.py` | The models: download and convert to QDQ ONNX in `npe/build/models/` (ShuffleNetV2 x0.5/x1.0, MobileNetV2, MLPerf Tiny ResNet-8, DS-CNN, VWW and AD, FOMO) |
| `tests/test_onnx_import.py` | Importer checks: golden 104 bit-exact, each model vs ONNX Runtime / TFLite, per instruction vs ONNX Runtime, `--hw` through the HLS top level |
| `compiler/lower_shufflenet.py` | Earlier hand-written front end for the old ShuffleNet `weights.bin` (kept as a cross-check) |
| `compiler/tiling.py` | Feature-map tiling: any layer whose tensors live in DRAM (buffer D) becomes row strips that LOAD their input rows (with the window's halo) into on-chip tiles, run, and STORE their output rows; front-end independent (`import_model(..., dram_kb=)` uses it) |
| `frontend/yolo.py` | YOLO export with raw head outputs, and the host side (DFL, box decode, NMS) |
| `compiler/pack.py` | Packs a program's weights and quant constants into the engine's word memories and writes `npe_config.h` |
| `hls/` | The HLS engine: `npe_decode.h` (instruction to datapath settings), `npe_conv.h` (dense KxK conv unit with padding), `npe_dwconv.h` (the window unit: depthwise conv, max pool, and global average pool into V), `npe_fc.h` (fully connected, int32 out to the OUT stream), `npe_out.h` (feature map out to the OUT stream, op OUT; only in builds that use it), `npe_dma.h` (LOAD / STORE between on-chip buffers and the DRAM feature memory, an AXI master; only in builds that use it), `npe_engine.h` (dispatch) |
| `tb/tb_engine.cpp`, `tests/test_engine.py` | Engine compiled with g++ vs the reference, instruction by instruction (ShuffleNet + random cases) |
| `hls/npe_top.h/.cpp` | Top level: AXI-Lite control, program/weight loading and image input over AXI-Stream, int32 results out over AXI-Stream |
| `compiler/build.py` | Writes `npe_config.h` and `load.bin` (the host's load stream) for a model |
| `hls/csynth.tcl` | Vitis HLS synthesis (`vitis_hls -f npe/hls/csynth.tcl` after `build.py`) |
| `tb/tb_top.cpp`, `tests/test_top.py` | ShuffleNet through `npe_top`'s ports only, vs the golden logits |
| `tb/tb_run.cpp`, `tests/test_engine_e2e.py` | Whole ShuffleNet on the engine, image in, logits out, vs the golden logits |
| `compiler/lower_mobilenetv2.py` | MobileNetV2-shaped test network (real layer structure, random calibrated int8 weights): exercises the fused ADD and ReLU6 |
| `tests/test_shufflenet_isa.py` | ShuffleNet on the generic instructions vs the 104 golden logits |
| `hls/npe_wstream.h`, `hls/npe_wfetch.cpp`, `compiler/wstream.py`, `compiler/wsim.py` | DRAM weight streaming: ring in W, fetcher IP (m_axi to AXI-Stream), which layers stream (`build.py --stream none\|all\|auto --w-budget KB`), and a wait-time estimate |

Run from the repo root:

```
python3 -m npe.frontend.models                  # fetch + quantize the target models (needs onnx, onnxruntime, tflite)
python3 -m npe.frontend.onnx_import npe/build/models/mobilenetv2.onnx --list
python3 -m npe.tests.test_onnx_import 20         # importer checks, ~1 min
python3 -m npe.tests.test_onnx_import 2 --hw     # every model through the HLS top level
python3 -m npe.tests.test_shufflenet_isa        # all golden images, ~15 s
python3 -m npe.compiler.lower_shufflenet --list # the 59-instruction program
python3 -m npe.tests.test_engine                # HLS engine vs reference, CPU only
python3 -m npe.tests.test_engine_e2e 5          # whole network on the engine, 5 images
python3 -m npe.tests.test_top 5                 # same, through the AXI top level
python3 -m npe.tests.test_top --model mobilenetv2  # MobileNetV2-shaped net vs the reference
python3 -m npe.tests.test_top 5 --stream all --starve 30   # weights from "DRAM", stream often empty
python3 -m npe.compiler.wsim --model mobilenetv2 --po 4 --pi 2 --pc 8   # waits for DRAM, estimate
python3 -m npe.compiler.build && vitis_hls -f npe/hls/csynth.tcl   # synthesis
```

Status: the HLS engine runs ShuffleNetV2 end to end (all 104 golden images
bit-exact through the AXI top level) and a MobileNetV2-shaped network with
residual blocks (fused ADD epilogue, ReLU6) bit-exact against the reference.
Synthesized for the KV260 (7c0b738, before ADD): 3.62 ns, every loop II=1.
The ADD epilogue is built only when the program uses it (NPE_HAS_ADD).

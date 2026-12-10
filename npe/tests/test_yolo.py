"""YOLOv8n on the engine end to end: the engine's heads (reference interpreter,
bit-exact with the HLS top level, see test_onnx_import --hw) decoded on the
host (npe/frontend/yolo.py), vs the float model's detections, on the two
Ultralytics sample images.

  python3 -m npe.tests.test_yolo [yolov8n_<img> [dram_kb]]   (needs ultralytics: images, class names)
"""
import os, numpy as np, onnxruntime as ort, ultralytics
from PIL import Image
from npe.frontend.onnx_import import import_model
from npe.frontend import models, yolo
from npe.ref.isa_ref import Machine
import sys
NAME = sys.argv[1] if len(sys.argv) > 1 else 'yolov8n'
IMG = models.spec(NAME)['img']
DRAM_KB = float(sys.argv[2]) if len(sys.argv) > 2 else None
p = import_model(models.prepare(NAME), dram_kb=DRAM_KB)
fl = ort.InferenceSession(f'npe/build/models/src/yolov8n_{IMG}_float.onnx', providers=["CPUExecutionProvider"])
shapes = {}                     # one head per name (a tiled head is several OUT strips)
for I, nm in zip(p.prog, p.names):
    if I.op == 5:
        h, w, c = shapes.get(nm, (0, I.o_w, I.o_c))
        shapes[nm] = (h + I.o_h, w, c)
shapes = list(shapes.values())
names = __import__('yaml').safe_load(open(os.path.dirname(ultralytics.__file__)+'/cfg/datasets/coco.yaml'))['names']
def iou(a, b):
    x1, y1 = np.maximum(a[0], b[0]), np.maximum(a[1], b[1]); x2, y2 = np.minimum(a[2], b[2]), np.minimum(a[3], b[3])
    i = max(x2-x1, 0)*max(y2-y1, 0); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def main():
  for f in ('bus.jpg', 'zidane.jpg'):
      im = np.asarray(Image.open(os.path.dirname(ultralytics.__file__)+'/assets/'+f).convert('RGB').resize((IMG, IMG), Image.BILINEAR)).astype(np.int64)
      res = Machine(p.params, p.peak).run(p.prog, im).reshape(-1) * p.out_scale
      he = yolo.split_results(res, shapes)
      hf = [o[0].transpose(1, 2, 0) for o in fl.run(None, {fl.get_inputs()[0].name: (im/255.0).astype(np.float32).transpose(2,0,1)[None]})]
      de, df = yolo.decode(he, IMG), yolo.decode(hf, IMG)
      print(f, "engine:", [(names[c], round(float(s),2)) for b,s,c in zip(*de)])
      print(f, "float :", [(names[c], round(float(s),2)) for b,s,c in zip(*df)])
      m = [max([iou(bf, be) for be, ce in zip(de[0], de[2]) if ce == cf], default=0) for bf, cf in zip(df[0], df[2])]
      print("  float boxes matched by engine (same class, IoU>0.5):", sum(x > 0.5 for x in m), "/", len(m), "mean IoU", np.round(np.mean(m), 3) if m else None)


if __name__ == '__main__':
    main()

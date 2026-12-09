"""YOLO detectors for the engine: export to ONNX with raw head outputs, and
the host side (box decode + NMS) that runs on the ARM.

  python3 -m npe.frontend.yolo export yolov8n.pt out.onnx [--img 192]

Export (needs torch and ultralytics, only on the machine that exports):
the network up to and including the detection head convolutions. The
outputs are the 2 x 3 raw head maps, in this order:
  box0, cls0, box1, cls1, box2, cls2      (strides 8, 16, 32)
  box: 4 x reg_max (16) DFL logits per cell, cls: class logits per cell.
Everything after them (DFL softmax, anchor decode, sigmoid, NMS) is cheap
and runs on the host: decode() below, in NumPy.
"""
import argparse

import numpy as np

STRIDES = (8, 16, 32)


def export(pt, out, img=192, simplify=True):
    import onnx
    import torch
    from ultralytics import YOLO
    m = YOLO(pt).model.float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    det = m.model[-1]

    class Raw(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, x):
            y = []
            for mod in self.m.model[:-1]:
                if mod.f != -1:
                    x = y[mod.f] if isinstance(mod.f, int) else [x if j == -1 else y[j] for j in mod.f]
                x = mod(x)
                y.append(x)
            outs = []
            for i, f in enumerate(det.f):
                outs += [det.cv2[i](y[f]), det.cv3[i](y[f])]
            return tuple(outs)

    names = [f"{k}{i}" for i in range(det.nl) for k in ("box", "cls")]
    torch.onnx.export(Raw().eval(), torch.zeros(1, 3, img, img), out, opset_version=13,
                      input_names=["images"], output_names=names, dynamo=False)
    if simplify:
        import onnxsim
        mm, ok = onnxsim.simplify(onnx.load(out))
        assert ok
        onnx.save(mm, out)
    return out


# ------------------------------------------------------------- host side --
def decode(heads, img, conf=0.25, iou=0.45, max_det=100, reg_max=16):
    """heads: [box0, cls0, box1, cls1, box2, cls2] as H x W x C float arrays
    (the engine's OUT results times their scales, HWC). Returns boxes
    [N, 4] (x1, y1, x2, y2 in input pixels), scores [N], classes [N]."""
    boxes, scores = [], []
    for i in range(len(heads) // 2):
        b, c = heads[2 * i], heads[2 * i + 1]
        h, w = b.shape[:2]
        s = img / h
        d = b.reshape(h, w, 4, reg_max)
        d = np.exp(d - d.max(-1, keepdims=True))
        d = (d / d.sum(-1, keepdims=True)) @ np.arange(reg_max)          # DFL: expected distance
        gy, gx = np.mgrid[0:h, 0:w] + 0.5
        x1, y1 = (gx - d[..., 0]) * s, (gy - d[..., 1]) * s
        x2, y2 = (gx + d[..., 2]) * s, (gy + d[..., 3]) * s
        boxes.append(np.stack([x1, y1, x2, y2], -1).reshape(-1, 4))
        scores.append((1 / (1 + np.exp(-c))).reshape(h * w, -1))
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    cls = scores.argmax(1)
    sc = scores[np.arange(len(cls)), cls]
    keep = sc >= conf
    boxes, sc, cls = boxes[keep], sc[keep], cls[keep]
    k = nms(boxes + cls[:, None] * 4096.0, sc, iou)[:max_det]       # per class
    return boxes[k], sc[k], cls[k]


def nms(b, s, thr):
    order = np.argsort(-s)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(b[i, 0], b[order[1:], 0])
        yy1 = np.maximum(b[i, 1], b[order[1:], 1])
        xx2 = np.minimum(b[i, 2], b[order[1:], 2])
        yy2 = np.minimum(b[i, 3], b[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) <= thr]
    return np.array(keep, np.int64)


def split_results(res, shapes):
    """The engine's flat OUT results (already times their scales) -> one
    H x W x C array per head, in program order."""
    out, k = [], 0
    for h, w, c in shapes:
        out.append(np.asarray(res[k:k + h * w * c]).reshape(h, w, c))
        k += h * w * c
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("pt")
    e.add_argument("out")
    e.add_argument("--img", type=int, default=192)
    a = ap.parse_args()
    print("wrote", export(a.pt, a.out, a.img))


if __name__ == "__main__":
    main()

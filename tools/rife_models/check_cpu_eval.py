# SPDX-License-Identifier: GPL-3.0-only
"""Check the Linux frame-generation CPU reference (linux/fg/OnnxEval.cpp)
against ONNX Runtime on a RIFE export.

  python check_cpu_eval.py <veyra_fg_eval> <model.onnx> [height width]

Feeds the same synthetic pair (a smooth pattern shifted by a few pixels,
timestep 0.5) to both and prints the largest absolute difference of the
interpolated picture. Requires: numpy, onnxruntime.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort


def pair(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    def picture(dx, dy):
        u, v = (x - dx) / w, (y - dy) / h
        return np.stack([0.5 + 0.4 * np.sin(6.0 * u + 3.0 * v),
                         0.5 + 0.4 * np.cos(5.0 * v - 2.0 * u),
                         0.5 + 0.4 * np.sin(9.0 * u * v + 1.0)])
    t = np.full((1, h, w), 0.5, np.float32)
    return np.concatenate([picture(0, 0), picture(5, 3), t])[None].astype(np.float32)


def main():
    if len(sys.argv) not in (3, 5):
        sys.exit(__doc__)
    tool, model = sys.argv[1], sys.argv[2]
    h, w = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) == 5 else (128, 192)
    x = pair(h, w)
    ref = ort.InferenceSession(model, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in.f32"), os.path.join(tmp, "out.f32")
        x.tofile(src)
        subprocess.run([tool, model, src, dst, str(h), str(w)], check=True)
        out = np.fromfile(dst, np.float32).reshape(ref.shape)
    diff = np.abs(out - ref)
    print(f"{os.path.basename(model)} {h}x{w}: shape {ref.shape}, max |diff| {diff.max():.3g}, "
          f"mean {diff.mean():.3g}, output range [{ref.min():.3f}, {ref.max():.3f}]")
    sys.exit(0 if diff.max() < 1e-3 else 1)


if __name__ == "__main__":
    main()

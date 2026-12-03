# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end quality check of Linux frame generation with a known answer.

Builds a 60 fps clip in which every frame is unique (a 1280x704 window
panning over a picture, plus a sprite moving faster across it), keeps every
other frame as a 30 fps clip, lets `veyra --export --fg 2` interpolate it back
to 60 fps and compares each generated picture with the dropped original (luma
PSNR). Two baselines show what interpolation must beat: blending the two
neighbours and repeating the previous frame.

  python check_interpolation.py <veyra> <background picture or video> <sprite picture> [workdir] [--scale S]

Requires: numpy, av (PyAV), pillow. Real video is a poor answer key: many
60 fps files repeat 30 fps frames, so the "dropped" frame equals its neighbour.
"""
import os
import subprocess
import sys
import tempfile

import av
import numpy as np
from PIL import Image

W, H, N = 1280, 704, 120


def background(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        c = av.open(path)
        frames = c.decode(c.streams.video[0])
        for i, f in enumerate(frames):
            if i == 250:
                return f.to_image()
        raise SystemExit("background video has fewer than 251 frames")


def frame(bg, sprite, i):
    t = i / 60.0
    x0, y0 = 40 + 300 * t, 30 + 120 * t * t            # pan, accelerating downwards
    im = bg.transform((W, H), Image.AFFINE, (1, 0, x0, 0, 1, y0), resample=Image.BICUBIC).convert("RGBA")
    im.alpha_composite(sprite, (int(round(100 + 9.5 * i)), int(round(420 - 2.5 * i))))
    return im.convert("RGB")


def write(path, frames, rate):
    o = av.open(path, "w")
    s = o.add_stream("ffv1", rate=rate)
    s.width, s.height, s.pix_fmt = W, H, "yuv444p"
    for k, im in enumerate(frames):
        vf = av.VideoFrame.from_image(im).reformat(format="yuv444p")
        vf.pts = k
        for p in s.encode(vf):
            o.mux(p)
    for p in s.encode():
        o.mux(p)
    o.close()


def luma(path):
    c = av.open(path)
    return [f.to_ndarray(format="gray") for f in c.decode(c.streams.video[0])]


def psnr(a, b):
    m = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def main():
    args = sys.argv[1:]
    scale = "1"
    if "--scale" in args:
        i = args.index("--scale")
        scale = args[i + 1]
        del args[i:i + 2]
    if len(args) not in (3, 4):
        sys.exit(__doc__)
    veyra, bgPath, spritePath = args[:3]
    work = args[3] if len(args) == 4 else tempfile.mkdtemp(prefix="veyra-fg-")
    bg = background(bgPath)
    sprite = Image.open(spritePath).convert("RGBA").resize((260, 260), Image.LANCZOS)
    frames = [frame(bg, sprite, i) for i in range(N)]
    truth, half, back = (os.path.join(work, n) for n in ("truth60.mkv", "half30.mkv", "back60.mkv"))
    write(truth, frames, 60)
    write(half, frames[::2], 30)
    subprocess.run([veyra, half, "--export", back, "--encoder", "ffv1", "--no-effects", "--no-audio", "--fg", "2", "--fg-scale", scale],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orig, out = luma(truth), luma(back)
    gen, blend, rep = [], [], []
    for k in range(0, min(len(orig) - 2, len(out) - 1), 2):
        gen.append(psnr(out[k + 1], orig[k + 1]))
        blend.append(psnr((orig[k].astype(np.float64) + orig[k + 2]) / 2, orig[k + 1]))
        rep.append(psnr(orig[k], orig[k + 1]))
    g, b, r = (np.array(v) for v in (gen, blend, rep))
    print(f"{len(g)} generated pictures (scale {scale}), luma PSNR against the dropped frames:")
    print(f"  RIFE    mean {g.mean():5.2f} dB  min {g.min():5.2f}")
    print(f"  blend   mean {b.mean():5.2f} dB  min {b.min():5.2f}")
    print(f"  repeat  mean {r.mean():5.2f} dB  min {r.min():5.2f}")
    print(f"  RIFE beats blend in {int((g > b).sum())} of {len(g)}   (files in {work})")
    sys.exit(0 if (g > b).all() else 1)


if __name__ == "__main__":
    main()

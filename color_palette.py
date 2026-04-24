#!/usr/bin/env python3
"""
color_palette.py
----------------
Extracts the top N dominant colours from a JPEG (or any image) using
ColorThief's median-cut algorithm, then:
  1. Saves a palette swatch image (sorted by hue).
  2. Remaps every pixel in the source image to its nearest palette colour
     and saves that as a separate posterised image.

Usage:
    python color_palette.py <input_image.jpg> [--colors N]

Outputs (same directory as input, or cwd):
    <stem>_palette.png     — horizontal colour swatches
    <stem>_remapped.png    — source image posterised to the palette

Options:
    --colors N   Number of colours to extract (default: 12)

Requirements:
    pip install colorthief Pillow numpy
"""

import sys
import colorsys
from pathlib import Path

import numpy as np

try:
    from colorthief import ColorThief
except ImportError:
    sys.exit("colorthief is required:  pip install colorthief")

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required:  pip install Pillow")


# ── palette swatch ────────────────────────────────────────────────────────────

def build_palette_image(
    colors: list[tuple[int, int, int]],
    swatch_w: int = 10,
    swatch_h: int = 120,
) -> Image.Image:
    """Return a horizontal strip of colour swatches."""
    n = len(colors)
    out = Image.new("RGB", (swatch_w * n, swatch_h))
    for i, rgb in enumerate(colors):
        out.paste(Image.new("RGB", (swatch_w, swatch_h), rgb), (i * swatch_w, 0))
    return out


# ── nearest-colour remapping ──────────────────────────────────────────────────

def remap_to_palette(img: Image.Image, palette: list[tuple[int, int, int]]) -> Image.Image:
    """
    Replace every pixel in *img* with the closest colour in *palette*
    using squared Euclidean distance in RGB space.

    Uses NumPy broadcasting for speed — no Python loop over pixels.
    """
    # pixels: (H, W, 3)  float32 to avoid overflow in distance calc
    pixels = np.array(img.convert("RGB"), dtype=np.float32)
    pal    = np.array(palette, dtype=np.float32)          # (N, 3)

    H, W, _ = pixels.shape

    # reshape to (H*W, 1, 3) − (1, N, 3)  →  (H*W, N, 3)
    flat   = pixels.reshape(-1, 1, 3)
    diffs  = flat - pal[np.newaxis, :, :]                 # broadcast
    dists  = (diffs ** 2).sum(axis=2)                     # (H*W, N)
    idxs   = dists.argmin(axis=1)                         # (H*W,)

    # map each pixel to its palette colour
    remapped = pal[idxs].reshape(H, W, 3).astype(np.uint8)
    return Image.fromarray(remapped, "RGB")


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    # parse --colors N
    top_n = 21
    if "--colors" in args:
        idx = args.index("--colors")
        top_n = int(args[idx + 1])
        args = [a for i, a in enumerate(args) if i not in (idx, idx + 1)]

    input_path  = args[0]
    stem        = Path(input_path).stem
    palette_out = stem + "_palette.png"
    remap_out   = stem + "_remapped.png"

    print(f"Analysing  {input_path} …")
    ct = ColorThief(input_path)

    # quality=1 → examine every pixel (slowest, most accurate); raise for speed
    palette = ct.get_palette(color_count=top_n, quality=1)

    # sort by hue, then saturation, then value
    palette.sort(key=lambda rgb: colorsys.rgb_to_hsv(rgb[0]/255, rgb[1]/255, rgb[2]/255))

    print(f"\nTop {len(palette)} dominant colours (median-cut, sorted by hue):")
    print(f"{'Rank':<6} {'RGB':<22} {'Hex':<10} Hue°")
    print("─" * 46)
    for rank, rgb in enumerate(palette, 1):
        hex_str = "#{:02X}{:02X}{:02X}".format(*rgb)
        h, _, _ = colorsys.rgb_to_hsv(rgb[0]/255, rgb[1]/255, rgb[2]/255)
        print(f"{rank:<6} {str(rgb):<22} {hex_str:<10} {h*360:.1f}°")

    # 1 — palette swatch
    palette_img = build_palette_image(palette, swatch_w=20, swatch_h=20)
    palette_img.save(palette_out)
    print(f"\nPalette saved  →  {palette_out}  ({palette_img.width}×{palette_img.height} px)")

    # 2 — remapped image
    print(f"Remapping pixels …")
    src_img    = Image.open(input_path)
    remap_img  = remap_to_palette(src_img, palette)
    remap_img.save(remap_out)
    print(f"Remapped saved →  {remap_out}  ({remap_img.width}×{remap_img.height} px)")


if __name__ == "__main__":
    main()
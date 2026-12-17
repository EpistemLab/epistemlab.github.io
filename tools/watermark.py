#!/usr/bin/env python3
"""Watermark every image under images/ with THREE layers at once:

  1. a visible corner label  ("shyandsy", bottom-right)
  2. a faint diagonal tiled pattern across the whole image (hard to crop out)
  3. an invisible DCT spread-spectrum signature (to prove ownership later)

Reversibility
-------------
Baked-in pixels cannot be un-baked, so the clean original of every image is
copied once into `images/.originals/` before anything is drawn, and NEVER
overwritten. That backup is the single source of truth:

  * every watermark is (re)applied from the backup, so changing the watermark
    style later just means `restore` then run again;
  * `restore` copies the backup back over the live file -> truly clean again.

Backups are protected on macOS with the user-immutable flag (`chflags uchg`)
right after they are created, so `git clean -fdx`, `rm`, and friends cannot
delete them (they error out loudly instead). Use `unlock` to lift that.

Commands
--------
    python3 tools/watermark.py            # watermark new images (idempotent)
    python3 tools/watermark.py restore    # revert all images to clean originals
    python3 tools/watermark.py verify     # check the invisible signature
    python3 tools/watermark.py check      # pre-commit guard (used by the hook)
    python3 tools/watermark.py unlock     # lift the immutable lock on backups

Only numpy + Pillow are required.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

# ----------------------------- configuration --------------------------------
TEXT = "shyandsy"
IMAGE_DIR = Path("images")
BACKUP_DIR = IMAGE_DIR / ".originals"
SUPPORTED = {".png", ".jpg", ".jpeg", ".webp"}

MARKER_KEY = "shyandsy-watermark"   # metadata flag -> "is the LIVE file watermarked?"
MARKER_VAL = "v1"
EXIF_DESC_TAG = 0x010E

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

# invisible-watermark (DCT spread-spectrum) params
DCT_ALPHA = 7.0                       # embedding strength on the Y channel
DCT_COEFS = [(4, 1), (3, 2), (2, 3), (1, 4)]  # mid-frequency band
DETECT_THRESHOLD = DCT_ALPHA * 0.35   # correlation above this => signature present


# ------------------------------- fonts --------------------------------------
# ----------------------- backup protection (defense) ------------------------
def _lock(p: Path) -> None:
    """Best-effort: make a backup immovable so `git clean -fdx` / rm can't nuke it.
    macOS user-immutable flag (no root needed); no-op elsewhere."""
    if sys.platform == "darwin":
        try:
            subprocess.run(["chflags", "uchg", str(p)], check=True,
                           capture_output=True)
        except Exception:
            pass


def _unlock(p: Path) -> None:
    if sys.platform == "darwin":
        try:
            subprocess.run(["chflags", "nouchg", str(p)], check=True,
                           capture_output=True)
        except Exception:
            pass


def warn_missing_backups() -> None:
    """Loud alarm if a watermarked live image has lost its backup (unrecoverable)."""
    lost = []
    for p in iter_images():
        try:
            with Image.open(p) as im:
                if is_watermarked(im) and not backup_path(p).exists():
                    lost.append(p)
        except Exception:
            pass
    if lost:
        print("\033[31m✗ WARNING: these images are watermarked but their backup is GONE")
        print("  (rollback is no longer possible for them):\033[0m")
        for p in lost:
            print(f"     {p}")
        print()


def load_font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# --------------------------- visible watermarks -----------------------------
def add_corner(base: Image.Image) -> Image.Image:
    w, h = base.size
    font_size = max(16, w // 22)
    font = load_font(font_size)
    margin = max(8, w // 60)
    stroke = max(1, font_size // 12)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    l, t, r, b = d.textbbox((0, 0), TEXT, font=font, stroke_width=stroke)
    tw, th = r - l, b - t
    x = w - tw - margin - l
    y = h - th - margin - t
    d.text((x, y), TEXT, font=font, fill=(255, 255, 255, 170),
           stroke_width=stroke, stroke_fill=(0, 0, 0, 130))
    return Image.alpha_composite(base, overlay)


def add_tiled(base: Image.Image) -> Image.Image:
    w, h = base.size
    font_size = max(14, w // 36)
    font = load_font(font_size)

    # one text stamp on a transparent tile, then rotate
    d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    l, t, r, b = d0.textbbox((0, 0), TEXT, font=font)
    tw, th = r - l, b - t
    stamp = Image.new("RGBA", (tw + 20, th + 20), (0, 0, 0, 0))
    ds = ImageDraw.Draw(stamp)
    ds.text((10 - l, 10 - t), TEXT, font=font, fill=(128, 128, 128, 46))
    stamp = stamp.rotate(30, expand=True, resample=Image.BICUBIC)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    step_x = int(stamp.width * 1.4)
    step_y = int(stamp.height * 1.9)
    for yy in range(-stamp.height, h + step_y, step_y):
        for xx in range(-stamp.width, w + step_x, step_x):
            overlay.alpha_composite(stamp, (xx, yy))
    return Image.alpha_composite(base, overlay)


# ---------------------- invisible DCT watermark -----------------------------
def _dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n).reshape(-1, 1)
    x = np.arange(n).reshape(1, -1)
    D = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    D *= np.sqrt(2.0 / n)
    D[0, :] *= 1 / np.sqrt(2)
    return D


_D = _dct_matrix(8)


def _signs_for(nby: int, nbx: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(TEXT.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0]), size=(nby, nbx))


def _blocks(y: np.ndarray):
    h, w = y.shape
    nby, nbx = h // 8, w // 8
    yc = y[: nby * 8, : nbx * 8]
    B = yc.reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3)  # (nby,nbx,8,8)
    return B, nby, nbx


def embed_invisible(img: Image.Image) -> Image.Image:
    ycbcr = img.convert("YCbCr")
    arr = np.asarray(ycbcr).astype(np.float64)
    y = arr[..., 0]
    B, nby, nbx = _blocks(y)
    if nby == 0 or nbx == 0:
        return img

    C = np.einsum("ij,byjk,lk->byil", _D, B, _D)  # forward DCT per block
    signs = _signs_for(nby, nbx)
    for (u, v) in DCT_COEFS:
        C[:, :, u, v] += DCT_ALPHA * signs
    Bw = np.einsum("ij,byil,lk->byjk", _D, C, _D)  # inverse DCT

    yc = Bw.transpose(0, 2, 1, 3).reshape(nby * 8, nbx * 8)
    y[: nby * 8, : nbx * 8] = np.clip(yc, 0, 255)
    arr[..., 0] = y
    out = Image.fromarray(arr.astype(np.uint8), mode="YCbCr").convert("RGBA")
    return out


def detect_invisible(img: Image.Image) -> float:
    arr = np.asarray(img.convert("YCbCr")).astype(np.float64)
    B, nby, nbx = _blocks(arr[..., 0])
    if nby == 0 or nbx == 0:
        return 0.0
    C = np.einsum("ij,byjk,lk->byil", _D, B, _D)
    signs = _signs_for(nby, nbx)
    vals = [signs * C[:, :, u, v] for (u, v) in DCT_COEFS]
    return float(np.mean(vals))


# ------------------------------- metadata -----------------------------------
def is_watermarked(img: Image.Image) -> bool:
    if img.info.get(MARKER_KEY) == MARKER_VAL:
        return True
    try:
        desc = img.getexif().get(EXIF_DESC_TAG)
        return bool(desc and f"{MARKER_KEY}={MARKER_VAL}" in str(desc))
    except Exception:
        return False


def save_with_marker(result: Image.Image, dst: Path) -> None:
    ext = dst.suffix.lower()
    if ext == ".png":
        info = PngImagePlugin.PngInfo()
        info.add_text(MARKER_KEY, MARKER_VAL)
        result.convert("RGBA").save(dst, format="PNG", pnginfo=info)
    else:
        rgb = result.convert("RGB")
        exif = rgb.getexif()
        exif[EXIF_DESC_TAG] = f"{MARKER_KEY}={MARKER_VAL}"
        fmt = "JPEG" if ext in (".jpg", ".jpeg") else "WEBP"
        rgb.save(dst, format=fmt, exif=exif, quality=95)


# ------------------------------- commands -----------------------------------
def iter_images():
    for p in sorted(IMAGE_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED and BACKUP_DIR not in p.parents:
            yield p


def backup_path(p: Path) -> Path:
    return BACKUP_DIR / p.relative_to(IMAGE_DIR)


def cmd_apply() -> int:
    warn_missing_backups()
    # self-heal: ensure every existing backup is locked (e.g. after `unlock`)
    if BACKUP_DIR.is_dir():
        for b in BACKUP_DIR.rglob("*"):
            if b.is_file():
                _lock(b)
    counts = {"added": 0, "skip": 0, "error": 0}
    for p in iter_images():
        try:
            with Image.open(p) as im:
                if is_watermarked(im):
                    counts["skip"] += 1
                    print(f"[     skip] {p}")
                    continue
            bak = backup_path(p)
            if not bak.exists():                      # first time: live file IS the original
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, bak)
                _lock(bak)                            # defense: block clean/rm from deleting it
            base = Image.open(bak).convert("RGBA")     # always build from the pristine backup
            result = add_tiled(add_corner(base))
            result = embed_invisible(result)
            _unlock(p)                                # the LIVE file must never be immutable
            save_with_marker(result, p)
            counts["added"] += 1
            print(f"[    added] {p}")
        except Exception as e:  # noqa: BLE001
            counts["error"] += 1
            print(f"[    error] {p}: {e}")
    print(f"\nDone. " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 1 if counts["error"] else 0


def cmd_restore() -> int:
    n = 0
    for p in iter_images():
        bak = backup_path(p)
        if bak.exists():
            shutil.copy2(bak, p)
            _unlock(p)              # copy2 propagates the backup's immutable flag; live must stay mutable
            n += 1
            print(f"[ restored] {p}")
    print(f"\nDone. restored={n} (backups kept in {BACKUP_DIR}/)")
    return 0


def cmd_verify() -> int:
    for p in iter_images():
        score = detect_invisible(Image.open(p))
        mark = "YES" if score >= DETECT_THRESHOLD else "no "
        print(f"[signature:{mark}] score={score:6.2f} (thr={DETECT_THRESHOLD:.2f})  {p}")
    return 0


def cmd_check() -> int:
    """Pre-commit guard: block the commit if any STAGED image is un-watermarked."""
    try:
        out = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            capture_output=True, text=True, check=True,
        ).stdout
    except Exception as e:  # noqa: BLE001
        print(f"watermark check skipped (git error: {e})", file=sys.stderr)
        return 0

    staged = []
    for line in out.splitlines():
        p = Path(line)
        if (
            p.suffix.lower() in SUPPORTED
            and IMAGE_DIR in p.parents
            and BACKUP_DIR not in p.parents
            and p.exists()
        ):
            staged.append(p)

    missing = []
    for p in staged:
        try:
            with Image.open(p) as im:
                if not is_watermarked(im):
                    missing.append(p)
        except Exception:
            pass  # unreadable -> don't block on it

    if not missing:
        return 0

    print("\n\033[33m⚠  These staged images are NOT watermarked:\033[0m")
    for p in missing:
        print(f"     {p}")
    print("\n  Run this, then `git add` them again and re-commit:\n")
    print("\033[36m     python3 tools/watermark.py && git add images\033[0m")
    print("\n  (To commit anyway without watermarking: git commit --no-verify)\n")
    return 1


def cmd_unlock() -> int:
    """Remove the immutable lock on all backups so they can be deleted/edited."""
    n = 0
    if BACKUP_DIR.is_dir():
        for p in BACKUP_DIR.rglob("*"):
            if p.is_file():
                _unlock(p)
                n += 1
    print(f"Unlocked {n} backup file(s) in {BACKUP_DIR}/. "
          "They are now deletable (and re-locked next `apply`).")
    return 0


def main() -> int:
    if not IMAGE_DIR.is_dir():
        print(f"error: {IMAGE_DIR}/ not found", file=sys.stderr)
        return 1
    cmd = sys.argv[1] if len(sys.argv) > 1 else "apply"
    return {
        "apply": cmd_apply,
        "restore": cmd_restore,
        "verify": cmd_verify,
        "check": cmd_check,
        "unlock": cmd_unlock,
    }.get(cmd, lambda: (print(f"unknown command: {cmd}"), 2)[1])()


if __name__ == "__main__":
    raise SystemExit(main())

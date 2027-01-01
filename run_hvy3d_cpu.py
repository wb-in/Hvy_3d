"""Hvy_3d — Heavy Tencent Hunyuan3D-2.1 (3.3B) CPU Runner for GitHub Actions.

Shape-only (no CUDA paint stage) single-view generator running the 6.86 GB
`tencent/Hunyuan3D-2.1` (`hunyuan3d-dit-v2-1/model.fp16.ckpt`) checkpoint on
native-BF16 CPU runners with 20 GB swap.

Supports:
  - Official 4x2 orthographic turnaround sheets (auto-crops clean FRONT panel
    with caption stripping and blank-gap detection).
  - Standard single-object PNG/JPG/WEBP images.
  - Isolated rembg subprocess so onnxruntime RAM is freed before loading PyTorch.
  - Atomic glTF 2.0 export with Tamal Mitra copyright metadata.
  - Incremental resume_state.json updated after every finished model.

License note: tencent/Hunyuan3D-2.1 weights are under the Tencent Hunyuan
Community License.
"""

from __future__ import annotations

import faulthandler
import gc
import json
import os
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
REPO_ID = "tencent/Hunyuan3D-2.1"
DIT_SUBFOLDER = "hunyuan3d-dit-v2-1"
REQUIRED_FILES = [
    f"{DIT_SUBFOLDER}/config.yaml",
    f"{DIT_SUBFOLDER}/model.fp16.ckpt",
]

OWNER_COPYRIGHT = "Copyright (c) 2027 Tamal Mitra (tamalmitra1@gmail.com) - All Rights Reserved"
OWNER_GENERATOR = "Hvy_3d by Tamal Mitra"


def parse_bool(raw: str | bool | None, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    val = str(raw).strip().lower()
    if val in {"1", "true", "yes", "y", "on"}:
        return True
    if val in {"0", "false", "no", "n", "off"}:
        return False
    return default


def parse_int(raw: str | None, default: int, min_val: int | None = None, max_val: int | None = None) -> int:
    try:
        val = int(str(raw).strip()) if raw not in (None, "") else default
    except ValueError:
        val = default
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def rss_gb() -> float:
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    except Exception:
        return 0.0


def cpu_has_native_bf16() -> bool:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        return ("avx512_bf16" in cpuinfo) or ("amx_bf16" in cpuinfo)
    except OSError:
        return False


def apply_cpu_compatibility_patches(torch_module) -> None:
    """Patch CUDA-only SDPA context managers and bfloat16->numpy conversion on CPU."""
    if not torch_module.cuda.is_available():
        from contextlib import nullcontext

        def _cpu_sdp_kernel(*_args, **_kwargs):
            return nullcontext()

        if hasattr(torch_module.backends, "cuda") and hasattr(torch_module.backends.cuda, "sdp_kernel"):
            torch_module.backends.cuda.sdp_kernel = _cpu_sdp_kernel

    orig_numpy = torch_module.Tensor.numpy

    def _safe_numpy(self, *args, **kwargs):
        if self.dtype == torch_module.bfloat16:
            return orig_numpy(self.float(), *args, **kwargs)
        return orig_numpy(self, *args, **kwargs)

    torch_module.Tensor.numpy = _safe_numpy


def _square_pad_rgb(panel: Image.Image, bg_rgb: tuple[int, int, int], pad_ratio: float = 0.06) -> Image.Image:
    w, h = panel.size
    side = int(max(w, h) * (1.0 + pad_ratio * 2.0))
    canvas = Image.new("RGB", (side, side), bg_rgb)
    canvas.paste(panel, ((side - w) // 2, (side - h) // 2))
    return canvas


def extract_front_from_4x2(img: Image.Image, image_name: str = "") -> tuple[Image.Image, bool]:
    """Detect a 4x2 orthographic turnaround sheet (FRONT | LEFT | RIGHT | BACK on top row)
    and return (square_padded_front_rgb, is_sheet).
    """
    w, h = img.size
    aspect = w / max(1, h)
    if aspect < 1.35 or aspect > 2.35 or w < 600 or h < 320:
        return img, False

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    border = np.concatenate([arr[:6, :, :].reshape(-1, 3), arr[h - 6 :, :, :].reshape(-1, 3)], axis=0)
    bg = np.median(border, axis=0)
    bg_rgb = (int(bg[0]), int(bg[1]), int(bg[2]))
    mean_bg = float(bg.mean())
    dark_fg = arr.mean(axis=2) < (mean_bg - 30.0)
    row_dark = dark_fg.sum(axis=1)

    # Locate widest blank horizontal gap between top row (with captions) and bottom row
    y_lo, y_hi = int(h * 0.42), int(h * 0.68)
    thresh = w * 0.01
    best_len, best_start = 0, y_lo
    cur_len, cur_start = 0, y_lo
    for y in range(y_lo, y_hi):
        if row_dark[y] < thresh:
            if cur_len == 0:
                cur_start = y
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0

    if best_len < 6:
        # Not clearly split into two rows — treat as single object image
        return img, False

    y_split = best_start + best_len // 2

    # Strip caption band immediately above y_split while preserving 100% of object silhouette
    cut_y = y_split
    in_text = False
    gap_count = 0
    for y in range(y_split - 1, int(h * 0.25), -1):
        if row_dark[y] > 4:
            if not in_text:
                in_text = True
            gap_count = 0
            cut_y = y - 1
        elif in_text:
            gap_count += 1
            if gap_count >= 10:
                break
    else:
        cut_y = y_split

    if cut_y < int(h * 0.28):
        cut_y = y_split

    col_w = w // 4
    front = img.convert("RGB").crop((0, 0, col_w, cut_y))
    print(
        f"  [4x2-front] '{image_name}' ({w}x{h}) -> y_split={y_split} cut_y={cut_y} "
        f"front=0..{col_w}x0..{cut_y}",
        flush=True,
    )
    return _square_pad_rgb(front, bg_rgb), True


def valid_glb(path: Path) -> bool:
    if not path.is_file():
        return False
    sz = path.stat().st_size
    if sz < 20:
        return False
    with path.open("rb") as f:
        header = f.read(12)
    if len(header) != 12:
        return False
    magic, version, length = struct.unpack("<4sII", header)
    return magic == b"glTF" and version == 2 and length == sz


def _embed_glb_copyright(glb_path: Path) -> None:
    """Embed Tamal Mitra copyright/generator metadata directly into GLB chunk 0 JSON."""
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        return
    magic, version, _total_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        return
    chunk0_len, chunk0_type = struct.unpack("<II", raw[12:20])
    if chunk0_type != 0x4E4F534A:  # 'JSON'
        return
    json_end = 20 + chunk0_len
    doc = json.loads(raw[20:json_end].decode("utf-8"))
    asset = doc.setdefault("asset", {})
    asset["copyright"] = OWNER_COPYRIGHT
    asset["generator"] = OWNER_GENERATOR
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(json_bytes) % 4)) % 4
    if pad:
        json_bytes += b" " * pad
    rest = raw[json_end:]
    new_total = 12 + 8 + len(json_bytes) + len(rest)
    out = struct.pack("<4sII", b"glTF", 2, new_total)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A)
    out += json_bytes
    out += rest
    glb_path.write_bytes(out)


def export_glb_atomic(mesh, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    try:
        mesh.export(str(tmp_path), file_type="glb")
        _embed_glb_copyright(tmp_path)
        if not valid_glb(tmp_path):
            raise RuntimeError(f"Exported GLB failed glTF 2.0 header validation: {tmp_path}")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def download_weights(cache_dir: Path, token: str | None) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_root = cache_dir / "Hunyuan3D-2.1"
    print(f"[hvy21] Verifying/downloading {REPO_ID} shape weights (~6.86 GB)...", flush=True)
    t0 = time.time()
    for rel in REQUIRED_FILES:
        dst = local_root / rel
        if dst.is_file() and dst.stat().st_size > 0:
            print(f"  [cache-hit] {rel} ({dst.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
            continue
        print(f"  [fetch] {rel}...", flush=True)
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=rel,
            local_dir=str(local_root),
            token=token or None,
        )
        print(f"  [ok] {rel} ({Path(path).stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    print(f"[hvy21] Weights ready in {time.time() - t0:.1f}s.", flush=True)
    return local_root


def remove_bg_isolated(src_rgb: Path, dst_rgba: Path) -> None:
    """Run rembg in a short-lived subprocess so onnxruntime RAM is returned before PyTorch."""
    code = (
        "import sys; from PIL import Image; from rembg import remove; "
        "im = Image.open(sys.argv[1]).convert('RGBA'); "
        "out = remove(im); "
        "out.save(sys.argv[2], format='PNG')"
    )
    subprocess.run([sys.executable, "-c", code, str(src_rgb), str(dst_rgba)], check=True)


def save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def main() -> int:
    input_dir = Path(os.environ.get("INPUT_DIR", "input").strip() or "input")
    output_dir = Path(os.environ.get("OUTPUT_DIR", "download").strip() or "download")
    hy21_src = Path(os.environ.get("HY21_SRC", ".hy3d21_src").strip() or ".hy3d21_src")
    cache_dir = Path(os.environ.get("HY21_CACHE", ".cache/hy3d21_models").strip() or ".cache/hy3d21_models")
    state_path = Path(os.environ.get("RESUME_STATE", "/tmp/hvy_worker_state.json").strip())
    steps = parse_int(os.environ.get("NUM_INFERENCE_STEPS"), 15, min_val=4, max_val=60)
    octree_resolution = parse_int(os.environ.get("OCTREE_RESOLUTION"), 320, min_val=128, max_val=512)
    num_chunks = parse_int(os.environ.get("NUM_CHUNKS"), 8000, min_val=1000, max_val=64000)
    seed = parse_int(os.environ.get("SEED"), 42, min_val=0)
    guidance_scale = float(os.environ.get("GUIDANCE_SCALE", "5.0").strip() or "5.0")
    dtype_name = os.environ.get("DTYPE", "bfloat16").strip().lower()
    crop_sheet = parse_bool(os.environ.get("CROP_SHEET_VIEWS"), default=True)
    remove_bg = parse_bool(os.environ.get("REMOVE_BG"), default=True)
    force_rebuild = parse_bool(os.environ.get("FORCE_REBUILD"), default=False)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    output_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ) if input_dir.exists() else []

    pending = []
    for p in images:
        out_p = output_dir / f"{p.stem}_hvy21.glb"
        if not force_rebuild and valid_glb(out_p):
            print(f"[skip] Already exists: {out_p.name}", flush=True)
            continue
        pending.append((p, out_p))

    state = {"completed": [], "failed": [], "planned": len(pending)}
    save_state(state_path, state)

    print("=== Hvy_3d — Hunyuan3D-2.1 Heavy (3.3B) CPU Runner ===", flush=True)
    print(
        f"Pending={len(pending)}/{len(images)} | steps={steps}, octree={octree_resolution}, "
        f"chunks={num_chunks}, guidance={guidance_scale}, dtype={dtype_name}, seed={seed}",
        flush=True,
    )
    if not pending:
        print("Nothing to generate. Exiting cleanly.", flush=True)
        return 0

    hy3dshape_root = hy21_src / "hy3dshape"
    if not hy3dshape_root.is_dir():
        print(f"ERROR: Missing hy3dshape source at {hy3dshape_root}", file=sys.stderr, flush=True)
        return 1
    sys.path.insert(0, str(hy3dshape_root.resolve()))

    # 1. Pre-crop FRONT views & remove backgrounds in isolated subprocesses BEFORE loading 6.86 GB model
    prep_dir = Path("/tmp/hvy21_prep")
    prep_dir.mkdir(parents=True, exist_ok=True)
    prepared: dict[Path, Path] = {}
    for img_path, _out_path in pending:
        raw = Image.open(img_path).convert("RGB")
        front = raw
        if crop_sheet:
            front, _is_sheet = extract_front_from_4x2(raw, image_name=img_path.name)
        rgb_tmp = prep_dir / f"{img_path.stem}_rgb.png"
        rgba_out = prep_dir / f"{img_path.stem}_rgba.png"
        front.save(rgb_tmp, format="PNG")
        if remove_bg:
            print(f"  [rembg] {img_path.name}...", flush=True)
            remove_bg_isolated(rgb_tmp, rgba_out)
            rgb_tmp.unlink(missing_ok=True)
        else:
            front.convert("RGBA").save(rgba_out, format="PNG")
            rgb_tmp.unlink(missing_ok=True)
        prepared[img_path] = rgba_out
    gc.collect()
    print(f"[prep] Prepared {len(prepared)} RGBA image(s) (RSS: {rss_gb():.2f} GB).", flush=True)

    # 2. Download/verify local model weights (~6.86 GB combined DiT+VAE+conditioner ckpt)
    local_root = download_weights(cache_dir, token=hf_token)

    # 3. Load heavy 3.3B model once for all models in this VM slot
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported DTYPE '{dtype_name}'.")
    dtype = dtype_map[dtype_name]

    cpu_threads = max(1, os.cpu_count() or 2)
    torch.set_num_threads(cpu_threads)
    apply_cpu_compatibility_patches(torch)

    has_bf16 = cpu_has_native_bf16()
    print(f"[init] CPU native BF16: {has_bf16} | threads={cpu_threads}", flush=True)
    cfg_path = local_root / DIT_SUBFOLDER / "config.yaml"
    ckpt_path = local_root / DIT_SUBFOLDER / "model.fp16.ckpt"
    print(f"[init] Loading {DIT_SUBFOLDER} (6.86 GB) on CPU ({dtype})...", flush=True)
    t_load = time.time()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        ckpt_path=str(ckpt_path),
        config_path=str(cfg_path),
        use_safetensors=False,
        device="cpu",
        dtype=dtype,
    )
    if dtype == torch.bfloat16 and not has_bf16:
        pipeline.conditioner.to(device="cpu", dtype=torch.float32)

        def _cast_cond_out(_m, _i, out):
            if isinstance(out, dict):
                return {k: (v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
            if torch.is_tensor(out) and out.is_floating_point():
                return out.to(dtype)
            return out

        pipeline.conditioner.register_forward_hook(_cast_cond_out)
    gc.collect()
    print(f"[init] Pipeline ready in {time.time() - t_load:.1f}s (peak RSS: {rss_gb():.2f} GB)", flush=True)

    # 4. Generate every assigned model sequentially in this slot
    failures = 0
    for idx, (img_path, out_path) in enumerate(pending, start=1):
        print(f"\n[{idx}/{len(pending)}] Generating {out_path.name} from {img_path.name}...", flush=True)
        t0 = time.time()
        try:
            rgba = Image.open(prepared[img_path]).convert("RGBA")
            generator = torch.Generator(device="cpu").manual_seed(seed)
            faulthandler.dump_traceback_later(600, repeat=True)
            try:
                mesh = pipeline(
                    image=rgba,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    octree_resolution=octree_resolution,
                    num_chunks=num_chunks,
                    generator=generator,
                    mc_algo="mc",
                    output_type="trimesh",
                )[0]
            finally:
                faulthandler.cancel_dump_traceback_later()

            if mesh is None or len(mesh.faces) == 0:
                raise RuntimeError("Hunyuan3D-2.1 returned an empty 3D mesh.")
            export_glb_atomic(mesh, out_path)
            sz_mb = out_path.stat().st_size / (1024 * 1024)
            dt = time.time() - t0
            print(
                f"  [DONE] {out_path.name} ({sz_mb:.2f} MB) | "
                f"verts={len(mesh.vertices):,} faces={len(mesh.faces):,} | "
                f"{dt:.1f}s | peak RSS={rss_gb():.2f} GB",
                flush=True,
            )
            state["completed"].append({
                "file": out_path.name,
                "source": img_path.name,
                "size_mb": round(sz_mb, 2),
                "verts": int(len(mesh.vertices)),
                "faces": int(len(mesh.faces)),
                "seconds": round(dt, 1),
            })
            save_state(state_path, state)
        except Exception as exc:
            failures += 1
            print(f"::error title=Hvy_3d failed on {img_path.name}::{exc}", flush=True)
            state["failed"].append({"source": img_path.name, "error": str(exc)[:300]})
            save_state(state_path, state)
        finally:
            gc.collect()

    print(f"\n=== Slot finished: {len(state['completed'])} saved, {failures} failed ===", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Hvy_3d — Stability AI SPAR3D (Textured PBR) CPU Runner.

Runs `stabilityai/stable-point-aware-3d` (single-image + point-cloud backside
reconstruction with baked albedo/roughness/metallic/normal PBR textures) on
free CPU runners (4 VMs x 6 slots = 24 models/wave).

Supports:
  - Official 4x2 orthographic turnaround sheets (auto-crops clean FRONT panel
    with caption stripping and blank-gap detection).
  - Standard single-object PNG/JPG/WEBP images.
  - Isolated transparent-background (InSPyReNet) subprocess so background
    removal RAM is completely freed before loading the ~7.33 GB model.
  - CPU dtype fix for ClipBasedHeadEstimator (upstream calls .half() whenever
    device != "mps", which crashes on CPU where alpha_clip loads float32).
  - Atomic glTF 2.0 export (with normals + Tamal Mitra copyright metadata).
  - Incremental slot_state.json updated after every finished model.

License note: stabilityai/stable-point-aware-3d weights are gated under the
Stability AI Community License. Users must accept terms on Hugging Face and
provide an HF_TOKEN secret with read access.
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
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
REPO_ID = "stabilityai/stable-point-aware-3d"
REQUIRED_FILES = [
    "config.yaml",
    "model.safetensors",
]

OWNER_COPYRIGHT = "Copyright (c) 2027 Tamal Mitra (tamalmitra1@gmail.com) - All Rights Reserved"
OWNER_GENERATOR = "Hvy_3d (SPAR3D) by Tamal Mitra"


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


def parse_float(raw: str | None, default: float, min_val: float | None = None, max_val: float | None = None) -> float:
    try:
        val = float(str(raw).strip()) if raw not in (None, "") else default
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
        return img, False

    y_split = best_start + best_len // 2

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
        mesh.export(str(tmp_path), file_type="glb", include_normals=True)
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


def remove_bg_batch_isolated(items: list[tuple[Path, Path]], crop_ratio: float, spar3d_src: Path) -> None:
    """Run transparent-background (InSPyReNet) + foreground_crop in a separate subprocess
    so its RAM is completely released before loading the ~7.33 GB SPAR3D model.
    """
    manifest = [{"src": str(src), "dst": str(dst)} for src, dst in items]
    code = r"""
import json, sys
import numpy as np
from PIL import Image
from transparent_background import Remover
from spar3d.utils import foreground_crop, remove_background

items = json.loads(sys.argv[1])
crop_ratio = float(sys.argv[2])
bg_remover = Remover(device="cpu")
for entry in items:
    im = Image.open(entry["src"]).convert("RGBA")
    rgba = remove_background(im, bg_remover)
    alpha = np.asarray(rgba)[:, :, -1]
    if (alpha >= 1).any():
        rgba = foreground_crop(rgba, crop_ratio=crop_ratio)
    else:
        print(f"  [rembg-warn] Empty alpha mask for {entry['src']}; keeping full frame.", flush=True)
        rgba = im
    rgba.save(entry["dst"], format="PNG")
    print(f"  [rembg] OK -> {entry['dst']} ({rgba.size[0]}x{rgba.size[1]})", flush=True)
"""
    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{spar3d_src.resolve()}:{prev_pp}" if prev_pp else str(spar3d_src.resolve())
    subprocess.run([sys.executable, "-c", code, json.dumps(manifest), str(crop_ratio)], check=True, env=env)


def download_weights(cache_dir: Path, token: str | None) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_root = cache_dir / "stable-point-aware-3d"
    print(f"[spar3d] Verifying/downloading {REPO_ID} (~7.33 GB)...", flush=True)
    t0 = time.time()
    try:
        for rel in REQUIRED_FILES:
            dst = local_root / rel
            if dst.is_file() and dst.stat().st_size > 0:
                print(f"  [cache-hit] {rel} ({dst.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
                continue
            if not token:
                raise RuntimeError(
                    f"Missing HF_TOKEN secret. {REPO_ID} is gated on Hugging Face. "
                    "Accept the license at https://huggingface.co/stabilityai/stable-point-aware-3d "
                    "and add a read HF_TOKEN secret in GitHub repo Settings -> Secrets and variables -> Actions."
                )
            print(f"  [fetch] {rel}...", flush=True)
            hf_hub_download(
                repo_id=REPO_ID,
                filename=rel,
                local_dir=str(local_root),
                token=token,
            )
            print(f"  [fetched] {rel} ({dst.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    except (GatedRepoError, HfHubHTTPError) as exc:
        raise RuntimeError(
            f"Hugging Face access failed for gated repo {REPO_ID}: {exc}. "
            "Ensure you accepted the Stability AI Community License at "
            "https://huggingface.co/stabilityai/stable-point-aware-3d and that your "
            "HF_TOKEN secret has Read permission."
        ) from exc

    print(f"[spar3d] Weights ready in {time.time() - t0:.1f}s -> {local_root}", flush=True)
    return local_root


def patch_clip_estimator_cpu_dtype() -> None:
    """Fix upstream SPAR3D CPU crash in ClipBasedHeadEstimator.forward.

    alpha_clip.load() converts the model to float32 on CPU, but upstream SPAR3D
    only skips .half() when get_device() == "mps", causing a dtype mismatch on CPU.
    """
    import torch
    import torch.nn as nn
    from torchvision.transforms import Normalize

    from spar3d.models.image_estimator.clip_based_estimator import (
        OPENAI_DATASET_MEAN,
        OPENAI_DATASET_STD,
        ClipBasedHeadEstimator,
    )
    from spar3d.models.network import get_activation

    def _safe_forward(self, cond_image, sample: bool = True):
        cond_image = cond_image.flatten(0, 1)
        cond_image = nn.functional.interpolate(
            cond_image.permute(0, 3, 1, 2),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        mask = cond_image[:, 3:4]
        cond_image = cond_image[:, :3] * mask
        cond_image = Normalize(
            mean=OPENAI_DATASET_MEAN,
            std=OPENAI_DATASET_STD,
        )(cond_image)
        mask = Normalize(0.5, 0.26)(mask)

        visual_dtype = next(self.model.visual.parameters()).dtype
        if visual_dtype == torch.float16:
            image_features = self.model.visual(cond_image.half(), mask.half()).float()
        elif visual_dtype == torch.bfloat16:
            image_features = self.model.visual(cond_image.bfloat16(), mask.bfloat16()).float()
        else:
            image_features = self.model.visual(cond_image.float(), mask.float()).float()

        outputs = {}
        for head_dict in self.cfg.heads:
            head_name = head_dict.name
            shared_head, d1_h, d2_h = self.heads[head_name]
            shared_features = shared_head(image_features)
            d1, d2 = [head(shared_features).squeeze(-1) for head in [d1_h, d2_h]]
            if self.cfg.distribution == "normal":
                mean = d1
                var = d2
                if mean.shape[-1] == 1:
                    outputs[head_name] = torch.distributions.Normal(
                        mean + head_dict.output_bias,
                        torch.nn.functional.softplus(var),
                    )
                else:
                    outputs[head_name] = torch.distributions.MultivariateNormal(
                        mean + head_dict.output_bias,
                        torch.nn.functional.softplus(var).diag_embed(),
                    )
            elif self.cfg.distribution == "beta":
                outputs[head_name] = torch.distributions.Beta(
                    torch.nn.functional.softplus(d1 + head_dict.output_bias),
                    torch.nn.functional.softplus(d2 + head_dict.output_bias),
                )
            else:
                raise NotImplementedError

        if sample:
            for head_dict in self.cfg.heads:
                head_name = head_dict.name
                dist = outputs[head_name]
                if head_dict.distribution_eval == "mean":
                    out = dist.mean
                elif head_dict.distribution_eval == "mode":
                    out = dist.mode
                elif head_dict.distribution_eval == "sample_mean":
                    out = dist.sample([10]).mean(-1)
                else:
                    out = dist.rsample() if self.training else dist.sample()
                outputs[head_name] = get_activation(head_dict.output_activation)(out)
                outputs[f"{head_name}_dist"] = dist

        for head in self.cfg.heads:
            if head.shape:
                if not sample:
                    raise ValueError("Cannot reshape non-sampled probabilistic outputs")
                outputs[head.name] = outputs[head.name].reshape(*head.shape)
            if head.add_to_decoder_features:
                outputs[f"decoder_{head.name}"] = outputs[head.name]
                del outputs[head.name]
        return outputs

    ClipBasedHeadEstimator.forward = _safe_forward
    print("[patch] Applied CPU dtype-safe patch to ClipBasedHeadEstimator.forward", flush=True)


def save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def main() -> int:
    os.environ["SPAR3D_USE_CPU"] = "1"

    input_dir = Path(os.environ.get("INPUT_DIR", "input").strip() or "input")
    output_dir = Path(os.environ.get("OUTPUT_DIR", "download").strip() or "download")
    spar3d_src = Path(os.environ.get("SPAR3D_SRC", ".spar3d_src").strip() or ".spar3d_src")
    cache_dir = Path(os.environ.get("SPAR3D_CACHE", ".cache/spar3d_models").strip() or ".cache/spar3d_models")
    state_path = Path(os.environ.get("RESUME_STATE", "/tmp/hvy_worker_state.json").strip())

    texture_resolution = parse_int(os.environ.get("TEXTURE_RESOLUTION"), 1024, min_val=256, max_val=2048)
    foreground_ratio = parse_float(os.environ.get("FOREGROUND_RATIO"), 1.3, min_val=1.0, max_val=2.0)
    crop_sheet = parse_bool(os.environ.get("CROP_SHEET_VIEWS"), default=True)
    remove_bg = parse_bool(os.environ.get("REMOVE_BG"), default=True)
    force_rebuild = parse_bool(os.environ.get("FORCE_REBUILD"), default=False)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ) if input_dir.exists() else []

    pending: list[tuple[Path, Path]] = []
    for p in images:
        out_p = output_dir / f"{p.stem}_spar3d.glb"
        if not force_rebuild and valid_glb(out_p):
            print(f"[skip] Already exists: {out_p.name}", flush=True)
            continue
        pending.append((p, out_p))

    state = {"completed": [], "failed": [], "planned": len(pending)}
    save_state(state_path, state)

    print("=== Hvy_3d — Stability AI SPAR3D (Textured PBR) CPU Runner ===", flush=True)
    print(
        f"Pending={len(pending)}/{len(images)} | texture_res={texture_resolution} | "
        f"foreground_ratio={foreground_ratio} | crop_sheet={crop_sheet} | remove_bg={remove_bg}",
        flush=True,
    )
    if not pending:
        print("Nothing to generate. Exiting cleanly.", flush=True)
        return 0

    if not spar3d_src.is_dir() or not (spar3d_src / "spar3d").is_dir():
        print(f"ERROR: Missing SPAR3D source at {spar3d_src}", file=sys.stderr, flush=True)
        return 1
    sys.path.insert(0, str(spar3d_src.resolve()))

    # 1. Pre-crop FRONT views & run background removal in isolated subprocess BEFORE loading 7.33 GB model
    prep_dir = Path("/tmp/spar3d_prep")
    prep_dir.mkdir(parents=True, exist_ok=True)
    rgb_items: list[tuple[Path, Path]] = []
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
            rgb_items.append((rgb_tmp, rgba_out))
        else:
            front.convert("RGBA").save(rgba_out, format="PNG")
            rgb_tmp.unlink(missing_ok=True)
        prepared[img_path] = rgba_out

    if rgb_items:
        print(f"[prep] Running isolated InSPyReNet background removal for {len(rgb_items)} image(s)...", flush=True)
        t_rm = time.time()
        remove_bg_batch_isolated(rgb_items, crop_ratio=foreground_ratio, spar3d_src=spar3d_src)
        for rgb_tmp, _ in rgb_items:
            rgb_tmp.unlink(missing_ok=True)
        print(f"[prep] Background removal finished in {time.time() - t_rm:.1f}s (RSS: {rss_gb():.2f} GB).", flush=True)
    gc.collect()

    # 2. Download/verify gated SPAR3D weights into local cache
    local_root = download_weights(cache_dir, token=hf_token)

    # 3. Load SPAR3D on CPU once for all images in this VM slot
    import torch
    from spar3d.system import SPAR3D

    patch_clip_estimator_cpu_dtype()

    cpu_threads = max(1, os.cpu_count() or 2)
    torch.set_num_threads(cpu_threads)
    has_bf16 = cpu_has_native_bf16()
    print(f"[init] CPU native BF16: {has_bf16} | threads={cpu_threads} | torch={torch.__version__}", flush=True)

    # Load from local directory inside spar3d_src? Wait: system.py only treats pretrained_model_name_or_path
    # as local when it is inside base_dir, so download via hf_hub_download with local_dir and pass
    # relative symlink OR direct load via OmegaConf + safetensors. Let's load cleanly using a symlink
    # inside spar3d_src/.weights_link so upstream SPAR3D.from_pretrained() runs verbatim.
    weights_link = spar3d_src / ".weights_link"
    if weights_link.is_symlink() or weights_link.exists():
        weights_link.unlink()
    weights_link.symlink_to(local_root.resolve())

    print(f"[init] Loading SPAR3D on CPU (7.33 GB checkpoint)...", flush=True)
    t_load = time.time()
    prev_cwd = Path.cwd()
    try:
        os.chdir(spar3d_src)
        model = SPAR3D.from_pretrained(
            ".weights_link",
            config_name="config.yaml",
            weight_name="model.safetensors",
            low_vram_mode=False,
        )
        model.to("cpu")
        model.eval()
    finally:
        os.chdir(prev_cwd)

    dtypes: dict[str, int] = {}
    total_params = 0
    for p in model.parameters():
        total_params += p.numel()
        key = str(p.dtype)
        dtypes[key] = dtypes.get(key, 0) + 1
    gc.collect()
    print(
        f"[init] SPAR3D ready in {time.time() - t_load:.1f}s | "
        f"params={total_params / 1e6:.1f}M | dtypes={dtypes} | peak RSS={rss_gb():.2f} GB",
        flush=True,
    )

    # 4. Generate every assigned textured PBR GLB sequentially
    failures = 0
    for idx, (img_path, out_path) in enumerate(pending, start=1):
        print(f"\n[{idx}/{len(pending)}] Generating {out_path.name} from {img_path.name}...", flush=True)
        t0 = time.time()
        try:
            rgba = Image.open(prepared[img_path]).convert("RGBA")
            faulthandler.dump_traceback_later(600, repeat=True)
            try:
                with torch.no_grad():
                    mesh, _glob_dict = model.run_image(
                        rgba,
                        bake_resolution=texture_resolution,
                        remesh="none",
                        vertex_count=-1,
                        return_points=False,
                    )
            finally:
                faulthandler.cancel_dump_traceback_later()

            if mesh is None or len(mesh.faces) == 0:
                raise RuntimeError("SPAR3D returned an empty 3D mesh.")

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
            print(f"::error title=Hvy_3d SPAR3D failed on {img_path.name}::{exc}", flush=True)
            state["failed"].append({"source": img_path.name, "error": str(exc)[:300]})
            save_state(state_path, state)
        finally:
            gc.collect()

    print(f"\n=== Slot finished: {len(state['completed'])} saved, {failures} failed ===", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

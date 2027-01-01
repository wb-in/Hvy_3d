# Hvy_3d — Stability AI SPAR3D (Textured PBR) CPU Factory

Experimental 4 VMs × 6 slots (24 models/wave) CPU pipeline running **Stability AI's SPAR3D** (`stabilityai/stable-point-aware-3d`) — a single-image feedforward 3D reconstruction model with internal point-cloud backside conditioning and **baked PBR textures** (albedo, roughness, metallic, normal maps).

Replaced `tencent/Hunyuan3D-2.1` after live testing proved `2.1` starved free 16 GB GitHub Actions CPUs (`0/24` completed).

## Required Setup (One-Time)

SPAR3D model weights are **gated** on Hugging Face under the **Stability AI Community License**:

1. Log in to Hugging Face and accept the license at:
   `https://huggingface.co/stabilityai/stable-point-aware-3d`
2. Create a **Read** access token at:
   `https://huggingface.co/settings/tokens`
3. Add it to this GitHub repository as an Actions secret:
   `Settings` → `Secrets and variables` → `Actions` → `New repository secret`
   - Name: `HF_TOKEN`
   - Value: *(your Hugging Face read token)*

## How It Works

- Drops images (or `4×2` turnaround sheets) into `input/`.
- Automatically extracts the clean `FRONT` panel from `4×2` sheets.
- Removes backgrounds with `transparent-background` (InSPyReNet) in an isolated subprocess before loading the ~7.33 GB model.
- Patches upstream `ClipBasedHeadEstimator.forward` so CPU float32 inference does not crash on `.half()`.
- Exports validated glTF 2.0 `.glb` files with normals, PBR textures, and Tamal Mitra metadata to `download/<stem>_spar3d.glb`.
- Splits up to 24 images/wave across 4 parallel VMs × 6 slots with 20 GB swap, portable x86-64 C++ extensions (`texture_baker` & `uv_unwrapper` with `USE_NATIVE_ARCH=0`), incremental rescue, and auto-chained waves.

## Credit

Pipeline & exported asset metadata by **Tamal Mitra** (`tamalmitra1@gmail.com`).

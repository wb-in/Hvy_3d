# Hvy_3d — Heavy Hunyuan3D-2.1 (3.3B) CPU Factory

Separate experimental 3D factory running the heavy **`tencent/Hunyuan3D-2.1`** (`3.3B`, `6.86 GB` checkpoint) shape-only model on GitHub Actions CPU runners (**4 parallel VMs × 6 slots = 24 models/wave**).

## How it works
1. Upload `4×2` turnaround sheets (or single-object images) into `input/`.
2. The workflow (`Local CPU Heavy 3D (Hunyuan3D-2.1 3.3B)`) starts automatically on push:
   - Splits pending images evenly across **4 parallel VMs × 6 slots**.
   - Checks each VM in 2 seconds for **native BF16 CPU** support (exits immediately on slow AMD EPYC 7763 runners and auto-rerolls).
   - Creates **20 GB swap** (critical for the 6.86 GB `3.3B` model on 16 GB RAM runners).
   - Auto-crops the clean **`FRONT`** panel from `4×2` sheets (`Hunyuan3D-2.1` is single-view) and removes the background in an isolated subprocess.
   - Exports verified glTF 2.0 `.glb` files to `download/<name>_hvy21.glb` with **Tamal Mitra** copyright metadata and auto-chains Wave 2+ until `input/` is finished.

## Important notes
- **Shape only** (no color/PBR texture — `2.1`'s paint model requires NVIDIA CUDA GPU).
- **Single-view (`FRONT` only)** — rear geometry is inferred by the model.
- **Much slower than `Hy_3d` (`2mv-turbo`)** — `3.3B` parameters with CFG runs several times slower per model.
- **Owner & Credits:** All automated commits and exported `.glb` metadata are credited to **Tamal Mitra (`tamalmitra1@gmail.com`)**.
- **License notice:** Model weights from `tencent/Hunyuan3D-2.1` are governed by the **Tencent Hunyuan Community License**.

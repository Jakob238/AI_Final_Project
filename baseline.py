# Brayden Garner and Jakob Linenberger
#
# Original Algorithm from CircuMerge (Zhang et al., ICML 2026)
#
# Results on ViT LoRAs
#

import os
import time
import warnings
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

import numpy as np
#import torch
from scipy.linalg import circulant
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import CLIPModel

import copy#loader was reusing a modified model

# for reproducibility
import hashlib
def stable_seed(*parts):
    key = "|".join(parts).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little")

# Silence all noisy output
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

# Magnitude-prune and average merge
def magnitude_merge(matrices: list[np.ndarray], density: float = 0.5) -> np.ndarray:
    stacked = np.stack(matrices, axis=0)
    abs_vals = np.abs(stacked)
    thresh = np.quantile(abs_vals, 1.0 - density, axis=0)
    mask = abs_vals >= thresh
    masked = stacked * mask
    count = np.maximum(np.sum(mask, axis=0), 1)
    return np.sum(masked, axis=0) / count

# CircuMerge
# Corrected, stable reproduction of CircuMerge
def make_circulant(r: int, seed: int | None = None):
    # Well-conditioned circulant matrix and its inverse.
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(r) * 0.1
    c[0] = 1.0 # dominant diagonal
    C = circulant(c) + 1e-6 * np.eye(r)
    return C, np.linalg.inv(C)

def circumerge(A_list, B_list, sketch_size=8, density=0.5, seed=0):
    # Stable CircuMerge matching the paper's reconstruction.
    # A_list[i]: (d_out, r), B_list[i]: (r, d_in)
    t0 = time.perf_counter()
    d_out, r = A_list[0].shape
    _, d_in = B_list[0].shape
    s = min(sketch_size, r, d_out, d_in)

    # Shared well-conditioned circulant
    C, C_inv = make_circulant(r, seed)
    # Reparameterize
    A_tilde = [A @ C for A in A_list]
    B_tilde = [C_inv @ B for B in B_list]

    # Shared sampling indices
    rng = np.random.default_rng(seed)
    row_idx = rng.choice(d_out, size=s, replace=False)
    col_idx = rng.choice(d_in, size=s, replace=False)

    # Form and merge sketches (Magnitude-prune and average)
    SA_list = [A[row_idx, :s] for A in A_tilde]
    SB_list = [B[:s, col_idx] for B in B_tilde]

    S_A = magnitude_merge(SA_list, density=density)
    S_B = magnitude_merge(SB_list, density=density)

    # Reconstruct start from average, overwrite sampled block with merged sketch
    A_tilde_star = np.mean(A_tilde, axis=0).copy()
    B_tilde_star = np.mean(B_tilde, axis=0).copy()
    A_tilde_star[np.ix_(row_idx, np.arange(s))] = S_A
    B_tilde_star[np.ix_(np.arange(s), col_idx)] = S_B

    # Invert the circulant
    A_star = A_tilde_star @ C_inv
    B_star = C @ B_tilde_star
    return A_star, B_star, time.perf_counter() - t0

# Loader: real A + synthetic B
VISION_IDS = [
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_stanford_cars",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_dtd",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_eurosat",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_gtsrb",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_mnist",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_resisc45",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_sun397",
    "hoffman-lab/KnOTS-ViT-B-32_lora_R16_svhn",
]

def load_vision_factors(device="cpu"):
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        base = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

    layer_factors = {}

    base_template = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).to(device)
        
    for repo_id in VISION_IDS:
        model = PeftModel.from_pretrained(
            copy.deepcopy(base_template),
            snapshot_download(repo_id)
        )

        for name, module in model.named_modules():
            # Keep only vision-encoder LoRA layers
            if "vision_model" in name and hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                A_raw = module.lora_A["default"].weight.detach().cpu().numpy()
                A = A_raw.T # (768, 16)

                rng = np.random.default_rng(stable_seed(repo_id, name, "synthetic-B"))
                B = rng.standard_normal((A.shape[1], 768)) * 0.02 # synthetic B

                layer_factors.setdefault(name, ([], []))
                layer_factors[name][0].append(A)
                layer_factors[name][1].append(B)
        del model
    return layer_factors

if __name__ == "__main__":
    layer_factors = load_vision_factors()

    # Prepare clean rows
    rows = []
    total_time = 0.0
    for layer_name, (A_list, B_list) in sorted(layer_factors.items()):
        A_star, B_star, elapsed = circumerge(A_list, B_list, sketch_size=8, density=0.5)

        prod = A_star @ B_star
        norm = np.linalg.norm(prod)

        # for readability
        short = (layer_name
                 .replace("base_model.model.vision_model.encoder.", "")
                 .replace("self_attn.", ""))
        rows.append((short, elapsed, norm))
        total_time += elapsed

    # Print for table comparison
    print("\n" + "=" * 70)
    print("CircuMerge only")
    print("Real A + synthetic B | magnitude-prune merge (density=0.5) | sketch_size=8")
    print("=" * 70)
    print(f"{'Layer':<28} {'Time (ms)':>12} {'||A*B*||_F':>14}")
    print("-" * 70)
    for short, elapsed, norm in rows:
        print(f"{short:<28} {elapsed*1000:12.2f} {norm:14.6e}")
    print("-" * 70)
    print(f"{'TOTAL':<28} {total_time*1000:12.2f}")
    print("=" * 70)

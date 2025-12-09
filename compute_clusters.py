#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from types import SimpleNamespace

from datasets.dataset import LoadDataset

# ===========================
# 多线程优化
# ===========================
N_JOBS = 150  # ← 你要用 50 核 CPU

os.environ["OMP_NUM_THREADS"] = str(N_JOBS)
os.environ["MKL_NUM_THREADS"] = str(N_JOBS)
os.environ["OPENBLAS_NUM_THREADS"] = str(N_JOBS)
os.environ["NUMEXPR_NUM_THREADS"] = str(N_JOBS)


# ===========================
# PSD 相关（你的原逻辑）
# ===========================
try:
    from original.models.psdnorm import _hann_window, _segment_indices
except:
    def _hann_window(F_len, device, dtype):
        w = torch.hann_window(F_len, periodic=True, dtype=dtype, device=device)
        w = w / torch.linalg.vector_norm(w)
        return w

    def _segment_indices(L, F_len, hop=None):
        if hop is None: hop = max(1, F_len // 2)
        if L < F_len: return torch.tensor([0]), 1
        num = 1 + (L - F_len) // hop
        starts = torch.arange(0, num * hop, hop)
        return starts, hop


def compute_psd_features(loader, F_len=5, device="cuda"):
    psd_list = []

    w = _hann_window(F_len, device, torch.float32)

    print(f"[Info] Extracting PSD features (F_len={F_len}) ...")
    for batch in tqdm(loader):
        if len(batch) == 0:
            continue

        x = batch[0]  # (B, 20, 2, 3000)
        x = x.to(device)

        B, T, C, L = x.shape
        x_flat = x.view(B*T, C, L)

        # 去均值
        mu = x_flat.mean(dim=-1, keepdim=True)
        x_centered = x_flat - mu

        starts, hop = _segment_indices(L, F_len, hop=None)

        if starts.numel() == 1 and L < F_len:
            x_centered = F.pad(x_centered, (0, F_len - L))

        seg_list = []
        for s in starts.tolist():
            seg = x_centered[..., s:s+F_len]
            if seg.shape[-1] < F_len:
                seg = F.pad(seg, (0, F_len - seg.shape[-1]))
            seg = seg * w
            Xf = torch.fft.rfft(seg, n=F_len, dim=-1)
            P = (Xf.abs() ** 2)
            seg_list.append(P)

        P_stack = torch.stack(seg_list, dim=0)
        spectral_repr = P_stack.mean(dim=0)  # (N, C, Fr)

        feature = spectral_repr.reshape(spectral_repr.shape[0], -1)
        psd_list.append(feature.cpu().numpy())

    if len(psd_list) == 0:
        return np.empty((0, 0))

    return np.concatenate(psd_list, axis=0)


# ===========================
# 主程序
# ===========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--datasets", type=str, nargs="+", required=True)
    parser.add_argument("--n_clusters", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="./clusters_output")
    parser.add_argument("--prefix", type=str, default="ours-5")

    args = parser.parse_args()

    # 加载配置（datasets_dir）
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    datasets_root = cfg.get("datasets_dir")

    print(f"[Info] Dataset Root = {datasets_root}")

    all_features = []

    # ========= 遍历数据集 =========
    for ds in args.datasets:
        print(f"\n[Info] Processing dataset: {ds}")

        params = SimpleNamespace(
            datasets_dir=datasets_root,
            batch_size=64,
            num_workers=N_JOBS,       # ← 50 核并行 DataLoader
            test_dataset=ds,
            max_samples_per_dataset=999999999999999
        )

        params.target_domains = "None"

        loader_dict, _ = LoadDataset(params).get_data_loader()
        loader = loader_dict["test"]

        features = compute_psd_features(loader, F_len=5, device="cuda")

        if features.shape[0] > 0:
            print(f"[Info] Collected {features.shape[0]} samples.")
            all_features.append(features)
        else:
            print(f"[Warning] Dataset {ds} produced NO samples.")

    if len(all_features) == 0:
        print("[Error] No features collected. Abort.")
        return

    X = np.concatenate(all_features, axis=0)

    print(f"\n=== Start Clustering with {N_JOBS} CPU cores ===")
    print(f"Total samples = {X.shape[0]}")

    # ========= 高性能 MiniBatchKMeans =========
    kmeans = MiniBatchKMeans(
        n_clusters=args.n_clusters,
        batch_size=4096,
        max_iter=300,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    centers = kmeans.cluster_centers_

    # reshape 尝试
    EXPECTED_DIM = 64 * 3
    if centers.shape[1] == EXPECTED_DIM:
        centers = centers.reshape(args.n_clusters, 64, 3)

    os.makedirs(args.output_dir, exist_ok=True)

    center_path = os.path.join(args.output_dir, f"{args.prefix}_centers.npy")
    map_path = os.path.join(args.output_dir, f"{args.prefix}_map.json")

    np.save(center_path, centers)

    with open(map_path, "w") as f:
        json.dump({
            "datasets": args.datasets,
            "n_clusters": args.n_clusters,
            "feature_dim": X.shape[1],
            "center_shape": list(centers.shape),
            "description": "Multi-core accelerated clustering"
        }, f, indent=2)

    print(f"\n[Done] Saved: {center_path}")
    print("[Done] Clustering finished.")


if __name__ == "__main__":
    main()

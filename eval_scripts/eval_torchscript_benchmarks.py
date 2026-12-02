#!/usr/bin/env python3
"""
Standalone Reproducibility Evaluation Script for MDPI Sensors Revision v4.0
============================================================================
Loads executable TorchScript checkpoints (.pt) WITHOUT requiring internal model
definition source files or training scripts.

Supports:
  - DSBI Clean-Recto Test Split (997 patches, 22,627 dots)
  - Angelina Printed-Book Validation Set (43 photos, 986 patches, 53,905 dots)
  - Angelina Independent User-Uploaded Set (50 photos, 1,041 patches, 49,352 patch dots)
  - Batch-1 CPU Latency Benchmarking (4-thread standardized CPU execution)
"""

import os
import io
import sys
import json
import time
import argparse
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def safe_cv2_read(img_path):
    data = np.fromfile(img_path, dtype=np.uint8)
    if len(data) == 0:
        raise FileNotFoundError(f"Missing image: {img_path}")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def apply_linear_norm(crop_bgr):
    x = crop_bgr.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


def apply_adaptive_4stage_prep(crop_bgr):
    L = float(np.mean(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)))
    img_f = crop_bgr.astype(np.float32)
    if L <= 50.0:
        ic = np.clip(1.2 * (img_f + 0.3 * (50.0 - L)), 0, 255).astype(np.uint8)
    elif L >= 200.0:
        ic = np.clip(1.2 * (img_f - 0.2 * (L - 200.0)), 0, 255).astype(np.uint8)
    else:
        ic = crop_bgr
    ig = cv2.GaussianBlur(ic, (5, 5), sigmaX=1.5, sigmaY=1.5).astype(np.float32)
    lap_k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    il = cv2.filter2D(ig, -1, lap_k)
    if_u8 = np.clip(ig + 0.7 * il, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ic_ch = cv2.merge([clahe.apply(ch) for ch in cv2.split(if_u8)])
    norm = ic_ch.astype(np.float32) / 255.0
    std_img = (norm - np.mean(norm)) / (np.std(norm) + 1e-7)
    return torch.from_numpy(std_img.transpose(2, 0, 1)).float()


def decode_peaks(cls_logits, reg_preds, conf_thresh=0.45, anchor_idx=1, scale=4.0, anchor_size=20.0):
    probs = torch.sigmoid(cls_logits[:, anchor_idx])
    max_p = F.max_pool2d(probs.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    peaks = (probs == max_p) & (probs >= conf_thresh)
    out = []
    for b in range(cls_logits.size(0)):
        yi, xi = torch.where(peaks[b])
        if len(xi) == 0:
            out.append(np.zeros((0, 2), dtype=np.float32))
            continue
        dx = reg_preds[b, anchor_idx * 4 + 0, yi, xi]
        dy = reg_preds[b, anchor_idx * 4 + 1, yi, xi]
        px = (xi.float() + 0.5) * scale + dx * anchor_size
        py = (yi.float() + 0.5) * scale + dy * anchor_size
        out.append(torch.stack([px, py], dim=1).cpu().numpy())
    return out


def greedy_bipartite_match(pred_pts, gt_pts, match_dist=12.0):
    if len(pred_pts) == 0:
        return 0, 0, len(gt_pts)
    if len(gt_pts) == 0:
        return 0, len(pred_pts), 0
    diff = pred_pts[:, None, :] - gt_pts[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    pi, gi = np.where(dists <= match_dist)
    if len(pi) == 0:
        return 0, len(pred_pts), len(gt_pts)
    order = np.argsort(dists[pi, gi])
    mp, mg, tp = set(), set(), 0
    for idx in order:
        i, j = int(pi[idx]), int(gi[idx])
        if i not in mp and j not in mg:
            mp.add(i); mg.add(j); tp += 1
    return tp, len(pred_pts) - tp, len(gt_pts) - tp


def load_ts_model(pt_path, device):
    if "int8" in os.path.basename(pt_path).lower():
        torch.backends.quantized.engine = "x86"
    raw_bytes = open(pt_path, "rb").read()
    m = torch.jit.load(io.BytesIO(raw_bytes), map_location=device)
    m.eval()
    return m


def evaluate_patch_list(model, tensors, gts, pids, anchor_idx, conf_thresh, device):
    per_photo = defaultdict(lambda: [0, 0, 0])
    tp_t, fp_t, fn_t = 0, 0, 0
    with torch.no_grad():
        for i in range(0, len(tensors), 64):
            xb = torch.stack(tensors[i:i+64]).to(device)
            cl, rg = model(xb)
            dets = decode_peaks(cl, rg, conf_thresh=conf_thresh, anchor_idx=anchor_idx)
            for j, pts in enumerate(dets):
                gt = np.array(gts[i + j], dtype=np.float32)
                tp, fp, fn = greedy_bipartite_match(pts, gt, match_dist=12.0)
                tp_t += tp; fp_t += fp; fn_t += fn
                per_photo[pids[i + j]][0] += tp
                per_photo[pids[i + j]][1] += fp
                per_photo[pids[i + j]][2] += fn
    p = 100.0 * tp_t / max(1, tp_t + fp_t)
    r = 100.0 * tp_t / max(1, tp_t + fn_t)
    f1 = 2 * p * r / max(1e-9, p + r)
    return {"precision": round(p, 2), "recall": round(r, 2), "f1": round(f1, 2), "tp": tp_t, "fp": fp_t, "fn": fn_t}


def load_benchmark_crops(bundle_root, data_root):
    datasets = {}
    # 1. DSBI Test Set (from raw data/dsbi sheets)
    dsbi_man = json.load(open(os.path.join(bundle_root, "manifests", "dsbi_clean_recto_manifest.json"), encoding="utf-8"))
    dsbi_dir = os.path.join(data_root, "dsbi")
    if os.path.isdir(dsbi_dir):
        img_cache = {}
        crops, gts, pids = [], [], []
        for p in dsbi_man["patches"]["test"]:
            simg = p["source_img"]
            if simg not in img_cache:
                img_cache[simg] = safe_cv2_read(os.path.join(dsbi_dir, simg))
            cx, cy = p["crop_x"], p["crop_y"]
            crops.append(img_cache[simg][cy:cy+256, cx:cx+256].copy())
            gts.append(p["dots"])
            pids.append(p["sheet_id"])
        datasets["DSBI Clean-Recto (997 patches)"] = (crops, gts, pids)

    # 2. Angelina 43 Books (from data/angelina/books/val.txt)
    books_dir = os.path.join(data_root, "angelina", "books")
    if os.path.isfile(os.path.join(books_dir, "val.txt")):
        val_lines = [l.strip() for l in open(os.path.join(books_dir, "val.txt"), encoding="utf-8") if l.strip()]
        ang_man = json.load(open(os.path.join(bundle_root, "manifests", "angelina_photo_manifest.json"), encoding="utf-8"))
        b_cache = {i: safe_cv2_read(os.path.join(books_dir, r.replace("/", os.sep).replace("\\", os.sep))) for i, r in enumerate(val_lines)}
        crops, gts, pids = [], [], []
        for p in ang_man["patches"]["val"] + ang_man["patches"]["test"]:
            parts = p["file"][:-4].split("_")
            idx, y, x = int(parts[1]), int(parts[2]), int(parts[3])
            crops.append(b_cache[idx][y:y+256, x:x+256].copy())
            gts.append(p["dots"])
            pids.append(f"val_{idx:04d}")
        datasets["Angelina Books-43 (986 patches)"] = (crops, gts, pids)

    # 3. Angelina 50 Uploaded (from data/angelina/uploaded/test.txt)
    up_dir = os.path.join(data_root, "angelina", "uploaded")
    if os.path.isfile(os.path.join(up_dir, "test.txt")):
        up_man = json.load(open(os.path.join(bundle_root, "manifests", "angelina_uploaded_50photos_manifest.json"), encoding="utf-8"))
        u_cache = {}
        crops, gts, pids = [], [], []
        for p in up_man["patches"]:
            pid = p["pid"]
            if pid not in u_cache:
                u_cache[pid] = safe_cv2_read(os.path.join(up_dir, p["rel_path"].replace("/", os.sep).replace("\\", os.sep)))
            y, x = p["y"], p["x"]
            crops.append(u_cache[pid][y:y+256, x:x+256].copy())
            gts.append(p["dots"])
            pids.append(pid)
        datasets["Angelina Uploaded-50 (1,041 patches)"] = (crops, gts, pids)

    return datasets


def run_one(ckpt_name, meta, bundle_root, raw_datasets, tensor_cache, req_device):
    pt_path = os.path.join(bundle_root, "checkpoints_torchscript", ckpt_name)
    is_int8 = ("int8" in ckpt_name.lower())
    dev_str = "cpu" if is_int8 else (req_device if (req_device == "cpu" or torch.cuda.is_available()) else "cpu")
    dev = torch.device(dev_str)
    model = load_ts_model(pt_path, dev)

    print(f"\nLoaded standalone TorchScript model: {ckpt_name} ({meta['kb']} KB) on {dev}", flush=True)
    if dev.type == "cpu":
        torch.set_num_threads(4)
    dummy = torch.randn(1, 3, 256, 256, device=dev)
    with torch.no_grad():
        for _ in range(30):
            _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(150):
            _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    b1_ms = (t1 - t0) * 1000.0 / 150.0
    print(f"  Batch-1 latency ({dev.type}): {b1_ms:.2f} ms", flush=True)

    prep_mode = meta["input_prep"]
    if prep_mode not in tensor_cache:
        prep_fn = apply_linear_norm if prep_mode == "linear_neg1_pos1" else apply_adaptive_4stage_prep
        tensor_cache[prep_mode] = {
            dname: ([prep_fn(c) for c in crops], gts, pids)
            for dname, (crops, gts, pids) in raw_datasets.items()
        }

    row = {"checkpoint": ckpt_name, "device": dev.type, "b1_ms": round(b1_ms, 2)}
    for dname, (tens, gts, pids) in tensor_cache[prep_mode].items():
        res = evaluate_patch_list(model, tens, gts, pids, meta["anchor_idx"], meta["conf_thresh"], dev)
        print(f"  {dname}: P={res['precision']}%, R={res['recall']}%, F1={res['f1']}%", flush=True)
        row[dname] = res["f1"]
    return row


def main():
    parser = argparse.ArgumentParser(description="Standalone TorchScript Braille Evaluation")
    parser.add_argument("--data-root", type=str, required=True, help="Path to workspace data/ directory")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--checkpoint", type=str, default="Streamlined_HDSC_FPN_0.184M_fp32.pt")
    parser.add_argument("--all", action="store_true", help="Evaluate all checkpoints in checkpoint_registry.json")
    args = parser.parse_args()

    bundle_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    reg = json.load(open(os.path.join(bundle_root, "checkpoints_torchscript", "checkpoint_registry.json"), encoding="utf-8"))

    raw_datasets = load_benchmark_crops(bundle_root, args.data_root)
    tensor_cache = {}
    targets = list(reg.keys()) if args.all else [args.checkpoint]
    summary = []
    for ck in targets:
        summary.append(run_one(ck, reg[ck], bundle_root, raw_datasets, tensor_cache, args.device))

    if len(summary) > 1:
        print("\n" + "=" * 92)
        print(f"{'Checkpoint':42s} | {'Dev':4s} | {'B1(ms)':6s} | {'DSBI':6s} | {'Books43':7s} | {'Up50':6s}")
        print("-" * 92)
        for s in summary:
            print(
                f"{s['checkpoint']:42s} | {s['device']:4s} | {s['b1_ms']:6.2f} | "
                f"{s.get('DSBI Clean-Recto (997 patches)', 0.0):6.2f} | "
                f"{s.get('Angelina Books-43 (986 patches)', 0.0):7.2f} | "
                f"{s.get('Angelina Uploaded-50 (1,041 patches)', 0.0):6.2f}"
            )
        print("=" * 92)


if __name__ == "__main__":
    main()

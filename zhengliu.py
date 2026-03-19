#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate CMSFA and CMSFA-MD under missing-modality settings on BraTS2017.

Outputs:
    Full
    w/o T1
    w/o T1ce
    w/o T2
    w/o Flair
    w/o T1+T2
"""

import os
import sys
import csv
from collections import OrderedDict

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference

PROJECT = "/root/autodl-tmp/SEGFORMER3D_HOME"
sys.path.insert(0, PROJECT)

from architectures.segformer3d import SegFormer3D


# ============================================================
# 配置
# ============================================================
DATA_ROOT   = f"{PROJECT}/data/brats2017_seg"
VAL_CSV     = f"{DATA_ROOT}/validation.csv"

CMSFA_CKPT  = f"{PROJECT}/experiments/brats_2017/cmsfa_v2/best_cmsfa_v2.bin"
CMSFAMD_CKPT = f"{PROJECT}/experiments/brats_2017/cmsfa_md/best_cmsfa_md.bin"

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4

ROI_SIZE    = (128, 128, 128)
SW_BATCH    = 4
OVERLAP     = 0.5

CH_TC, CH_WT, CH_ET = 0, 1, 2

# 模态顺序默认:
# 0=T1, 1=T1ce, 2=T2, 3=Flair
DROP_SETTINGS = [
    ("Full", []),
    ("w/o Flair", [0]),
    ("w/o T1", [1]),
    ("w/o T1ce", [2]),
    ("w/o T2", [3]),
    ("w/o T1+T2", [1, 3]),
]


# ============================================================
# 数据集
# ============================================================
class BraTSDataset(Dataset):
    def __init__(self, csv_path, data_root):
        self.data_root = data_root
        self.cases = []

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw  = row["data_path"].strip()
                name = row["case_name"].strip()

                if "brats2017_seg/" in raw:
                    rel = raw.split("brats2017_seg/")[-1]
                    d = os.path.join(data_root, rel)
                else:
                    d = os.path.join(PROJECT, raw)

                self.cases.append((d, name))

        print(f"验证集: {len(self.cases)} 例")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        d, name = self.cases[idx]

        img = torch.load(
            os.path.join(d, f"{name}_modalities.pt"),
            map_location="cpu",
            weights_only=False,
        )
        lbl = torch.load(
            os.path.join(d, f"{name}_label.pt"),
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img)
        if isinstance(lbl, np.ndarray):
            lbl = torch.from_numpy(lbl)

        return img.float(), lbl.float()


# ============================================================
# 模型
# ============================================================
def build_model():
    return SegFormer3D(
        in_channels=4,
        num_classes=3,
        sr_ratios=[4, 2, 1, 1],
        embed_dims=[32, 64, 160, 256],
        patch_kernel_size=[7, 3, 3, 3],
        patch_stride=[4, 2, 2, 2],
        patch_padding=[3, 1, 1, 1],
        mlp_ratios=[4, 4, 4, 4],
        num_heads=[1, 2, 5, 8],
        depths=[2, 2, 2, 2],
        decoder_dropout=0.0,
        decoder_head_embedding_dim=256,
    )


def load_ckpt(model, ckpt_path):
    print(f"加载权重: {ckpt_path}")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(sd, dict):
        for key in ["model_state_dict", "state_dict", "module"]:
            if key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break

    clean = OrderedDict()
    for k, v in sd.items():
        clean[k.replace("module.", "")] = v

    missing, unexpected = model.load_state_dict(clean, strict=False)
    print(f"  missing={len(missing)}, unexpected={len(unexpected)}")
    return model


# ============================================================
# Dice
# ============================================================
def dice_one(p, g, eps=1e-5):
    return ((2 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)).item()


# ============================================================
# 评估
# ============================================================
@torch.no_grad()
def evaluate_one_setting(model, val_dl, drop_idx):
    model.eval()
    results = []

    for img, lbl in val_dl:
        img = img.to(DEVICE, non_blocking=True)
        lbl = lbl.float()

        if len(drop_idx) > 0:
            img = img.clone()
            for i in drop_idx:
                img[:, i] = 0.0

        logits = sliding_window_inference(
            img,
            roi_size=ROI_SIZE,
            sw_batch_size=SW_BATCH,
            predictor=model,
            overlap=OVERLAP,
            mode="gaussian",
        )

        pred = (torch.sigmoid(logits) > 0.5).float().cpu()

        for b in range(pred.shape[0]):
            et = dice_one(pred[b, CH_ET], lbl[b, CH_ET])
            tc = dice_one(pred[b, CH_TC], lbl[b, CH_TC])
            wt = dice_one(pred[b, CH_WT], lbl[b, CH_WT])
            results.append({"ET": et, "TC": tc, "WT": wt})

    me = np.mean([r["ET"] for r in results]) * 100
    mt = np.mean([r["TC"] for r in results]) * 100
    mw = np.mean([r["WT"] for r in results]) * 100
    mm = (me + mt + mw) / 3.0

    return me, mt, mw, mm


def evaluate_model(model_name, ckpt_path, val_dl):
    print("\n" + "=" * 80)
    print(f"{model_name}")
    print("=" * 80)

    model = build_model()
    model = load_ckpt(model, ckpt_path)
    model.to(DEVICE)
    model.eval()

    all_results = {}

    for setting_name, drop_idx in DROP_SETTINGS:
        me, mt, mw, mm = evaluate_one_setting(model, val_dl, drop_idx)
        all_results[setting_name] = {
            "ET": me,
            "TC": mt,
            "WT": mw,
            "Mean": mm,
        }
        print(
            f"{setting_name:>10s} | "
            f"ET={me:5.2f}%  "
            f"TC={mt:5.2f}%  "
            f"WT={mw:5.2f}%  "
            f"Mean={mm:5.2f}%"
        )

    return all_results


def print_compare_table(res_a_name, res_a, res_b_name, res_b):
    print("\n" + "=" * 100)
    print("对比表")
    print("=" * 100)
    header = (
        f"{'Setting':<12}"
        f"{res_a_name+'_Mean':>14}"
        f"{res_b_name+'_Mean':>14}"
        f"{'Delta':>12}"
    )
    print(header)
    print("-" * len(header))

    for setting_name, _ in DROP_SETTINGS:
        a = res_a[setting_name]["Mean"]
        b = res_b[setting_name]["Mean"]
        d = b - a
        print(f"{setting_name:<12}{a:>14.2f}{b:>14.2f}{d:>12.2f}")


# ============================================================
# main
# ============================================================
def main():
    print("=" * 80)
    print("BraTS2017 缺失模态评估")
    print("=" * 80)
    print(f"DEVICE = {DEVICE}")

    val_ds = BraTSDataset(VAL_CSV, DATA_ROOT)
    val_dl = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    cmsfa_res = evaluate_model("CMSFA", CMSFA_CKPT, val_dl)
    cmsfamd_res = evaluate_model("CMSFA-MD", CMSFAMD_CKPT, val_dl)

    print_compare_table("CMSFA", cmsfa_res, "CMSFA-MD", cmsfamd_res)


if __name__ == "__main__":
    main()
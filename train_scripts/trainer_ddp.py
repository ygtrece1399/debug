#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import csv
import time
import random
import math
from typing import Tuple, Union

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from monai.inferers import sliding_window_inference

PROJECT = "/root/autodl-tmp/SEGFORMER3D_HOME"
sys.path.insert(0, PROJECT)

from architectures.segformer3d import SegFormer3D
from architectures.arwl import AdaptiveRegionWeightedLoss


# ============================================================
# 配置
# ============================================================
DATA_ROOT     = f"{PROJECT}/data/brats2017_seg"
TRAIN_CSV     = f"{DATA_ROOT}/train.csv"
VAL_CSV       = f"{DATA_ROOT}/validation.csv"
BASELINE_CKPT = f"{PROJECT}/experiments/brats_2017/template_experiment/1biaozhun/best_dice_checkpoint/best_dice_model_post_cutoff/pytorch_model.bin"
SAVE_DIR      = f"{PROJECT}/experiments/brats_2017/cmsfa_arwl_no_fga"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED   = 42

S1_EPOCHS = 50
S1_LR     = 1e-3
S1_WD     = 0.01

S2_EPOCHS = 250
S2_LR     = 5e-5
S2_WD     = 0.01

BATCH_SIZE  = 2
GRAD_ACCUM  = 2
NUM_WORKERS = 8
VAL_EVERY   = 10

ARWL_ALPHA  = 0.5
BCE_WEIGHT  = 1.0

ROI_SIZE    = (128, 128, 128)
SW_BATCH    = 2
OVERLAP     = 0.5

CH_TC, CH_WT, CH_ET = 0, 1, 2


# ============================================================
# 数据集
# ============================================================
class BraTSDataset(Dataset):
    def __init__(self, csv_path, data_root, train=True):
        self.data_root = data_root
        self.train = train
        self.cases = []

        with open(csv_path, "r", newline="") as f:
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

        print(f"  {'训练' if train else '验证'}集: {len(self.cases)} 例")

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

        img = img.float()
        lbl = lbl.float()

        if img.ndim != 4:
            raise ValueError(f"[Dataset] img shape 异常: {img.shape}, case={name}")
        if lbl.ndim != 4:
            raise ValueError(f"[Dataset] lbl shape 异常: {lbl.shape}, case={name}")
        if img.shape[0] != 4:
            raise ValueError(f"[Dataset] img 通道数不是4: {img.shape}, case={name}")
        if lbl.shape[0] != 3:
            raise ValueError(f"[Dataset] lbl 通道数不是3: {lbl.shape}, case={name}")

        if self.train:
            for dim in [1, 2, 3]:
                if random.random() > 0.5:
                    img = torch.flip(img, dims=[dim])
                    lbl = torch.flip(lbl, dims=[dim])

        return img, lbl


# ============================================================
# Dice
# ============================================================
def compute_dice_3ch(pred_logits, targets, threshold=0.5, smooth=1e-5):
    if pred_logits.shape != targets.shape:
        raise ValueError(
            f"[Dice] pred/target shape 不一致: pred={pred_logits.shape}, target={targets.shape}"
        )

    probs = torch.sigmoid(pred_logits)
    preds = (probs > threshold).float()

    dices = []
    for c in range(3):
        p = preds[:, c].contiguous().view(-1)
        t = targets[:, c].contiguous().view(-1)

        inter = (p * t).sum()
        union = p.sum() + t.sum()
        dice = (2 * inter + smooth) / (union + smooth)
        dices.append(dice.item())

    return dices[CH_TC], dices[CH_WT], dices[CH_ET]


# ============================================================
# 工具
# ============================================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cosine_lr(optimizer, epoch, total_epochs, base_lr, min_lr=1e-6):
    lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * epoch / total_epochs))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def get_model_outputs(output: Union[torch.Tensor, Tuple, list]):
    if isinstance(output, torch.Tensor):
        return output, None, None

    if isinstance(output, (tuple, list)):
        if len(output) == 3:
            logits, fg_logits, stage_shapes = output
            return logits, fg_logits, stage_shapes
        elif len(output) == 2:
            logits, fg_logits = output
            return logits, fg_logits, None
        elif len(output) == 1:
            return output[0], None, None

    raise TypeError(f"[Model Output] 无法解析 forward 输出类型: {type(output)}")


def sanity_check_logits_and_labels(logits, labels, prefix=""):
    if logits.ndim != 5:
        raise ValueError(f"{prefix} logits 维度错误: {logits.shape}, 期望 [B,C,D,H,W]")
    if labels.ndim != 5:
        raise ValueError(f"{prefix} labels 维度错误: {labels.shape}, 期望 [B,C,D,H,W]")
    if logits.shape[1] != 3:
        raise ValueError(f"{prefix} logits 通道数错误: {logits.shape}")
    if labels.shape[1] != 3:
        raise ValueError(f"{prefix} labels 通道数错误: {labels.shape}")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(f"{prefix} batch 不一致: logits={logits.shape}, labels={labels.shape}")
    if logits.shape[2:] != labels.shape[2:]:
        raise ValueError(f"{prefix} 空间尺寸不一致: logits={logits.shape}, labels={labels.shape}")

    if not torch.isfinite(logits).all():
        raise ValueError(f"{prefix} logits 中存在 NaN/Inf")
    if not torch.isfinite(labels).all():
        raise ValueError(f"{prefix} labels 中存在 NaN/Inf")


# ============================================================
# 权重加载
# ============================================================
def load_baseline_weights(model, ckpt_path):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(state, dict):
        for key in ["model_state_dict", "state_dict", "module"]:
            if key in state:
                state = state[key]
                break

    def map_key(k: str) -> str:
        if k.startswith("consformer_encoder"):
            k = k.replace("consformer_encoder", "segformer_encoder")

        for i in range(1, 5):
            k = k.replace(f"segformer_encoder.tf_block{i}.", f"segformer_encoder.block_{i}.")
            k = k.replace(f"segformer_encoder.patch_embed{i}.", f"segformer_encoder.embed_{i}.")
            k = k.replace(f"segformer_encoder.block{i}.", f"segformer_encoder.block_{i}.")
            k = k.replace(f"segformer_encoder.norm{i}.", f"segformer_encoder.norm_{i}.")

        k = k.replace(".attention.query.", ".attn.q.")
        k = k.replace(".attention.key_value.", ".attn.kv.")
        k = k.replace(".attention.proj.", ".attn.proj.")
        k = k.replace(".attention.sr.", ".attn.sr.")
        k = k.replace(".attention.sr_norm.", ".attn.sr_norm.")
        k = k.replace(".attn.norm.", ".attn.sr_norm.")
        k = k.replace(".patch_embeddings.", ".proj.")
        return k

    model_sd = model.state_dict()
    mapped = {}
    skipped = []

    for old_k, v in state.items():
        new_k = map_key(old_k)
        if new_k in model_sd:
            if model_sd[new_k].shape == v.shape:
                mapped[new_k] = v
            else:
                skipped.append((old_k, new_k, list(v.shape), list(model_sd[new_k].shape)))
        else:
            skipped.append((old_k, new_k, list(v.shape), "NOT_FOUND"))

    missing_in_ckpt = set(model_sd.keys()) - set(mapped.keys())
    model.load_state_dict(mapped, strict=False)

    print(f"  ✅ Baseline权重加载: {len(mapped)}/{len(model_sd)} keys匹配")

    if skipped:
        print(f"  ⚠️  跳过({len(skipped)}):")
        for item in skipped[:20]:
            print(f"       {item[0]} -> {item[1]} | ckpt={item[2]} | model={item[3]}")

    if missing_in_ckpt:
        print(f"  ℹ️  新参数/未加载参数: {len(missing_in_ckpt)}")
        for name in list(sorted(missing_in_ckpt))[:20]:
            print(f"       {name}")

    return missing_in_ckpt


# ============================================================
# 冻结/解冻
# ============================================================
def freeze_backbone(model):
    for p in model.parameters():
        p.requires_grad = False

    # CMSFA
    for p in model.segformer_encoder.embed_1.parameters():
        p.requires_grad = True

    # Decoder
    for p in model.segformer_decoder.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    print(f"  冻结: {frozen/1e3:.1f}K  |  可训练: {trainable/1e3:.1f}K")


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  解冻后可训练: {trainable/1e3:.1f}K")


# ============================================================
# 训练一个 epoch
# ============================================================
def train_one_epoch(model, loader, optimizer, scaler, criterion,
                    grad_accum=1, epoch=0):
    model.train()
    total_loss, total_seg, total_fg = 0.0, 0.0, 0.0
    n_batch = 0

    optimizer.zero_grad(set_to_none=True)

    for step, (img, lbl) in enumerate(loader):
        img = img.to(DEVICE, non_blocking=True)
        lbl = lbl.to(DEVICE, non_blocking=True)

        with autocast(enabled=(DEVICE == "cuda")):
            output = model(img)
            logits, fg_logits, stage_shapes = get_model_outputs(output)

            sanity_check_logits_and_labels(
                logits, lbl,
                prefix=f"[Train][Epoch {epoch}][Step {step}]"
            )

            loss_seg, dice_l, bce_l = criterion(logits, lbl)

            # 当前实验：FGA 已关闭，因此 fg 仅作为统计占位
            loss_fg = torch.zeros((), device=logits.device, dtype=logits.dtype)

            loss = loss_seg
            loss_scaled = loss / grad_accum

        if not torch.isfinite(loss_scaled):
            raise ValueError(
                f"[Train] loss 非法: total={float(loss)}, seg={float(loss_seg)}, fg={float(loss_fg)}"
            )

        scaler.scale(loss_scaled).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().item() if torch.is_tensor(loss) else loss)
        total_seg  += float(loss_seg.detach().item() if torch.is_tensor(loss_seg) else loss_seg)
        total_fg   += float(loss_fg.detach().item() if torch.is_tensor(loss_fg) else loss_fg)
        n_batch += 1

        if step == 0:
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                print(
                    f"    [Train Debug] logits={tuple(logits.shape)} "
                    f"lbl={tuple(lbl.shape)} "
                    f"logit_range=({logits.min().item():.4f},{logits.max().item():.4f}) "
                    f"prob_mean={probs.mean().item():.4f} "
                    f"lbl_sum={[lbl[:, i].sum().item() for i in range(3)]}"
                )

    return total_loss / max(n_batch, 1), total_seg / max(n_batch, 1), total_fg / max(n_batch, 1)


# ============================================================
# 验证
# ============================================================
@torch.no_grad()
def validate(model, loader, debug=False):
    model.eval()
    tc_all, wt_all, et_all = 0.0, 0.0, 0.0
    n = 0

    def infer_fn(x):
        output = model(x)
        logits, _, _ = get_model_outputs(output)
        return logits

    for idx, (img, lbl) in enumerate(loader):
        img = img.to(DEVICE, non_blocking=True)
        lbl = lbl.to(DEVICE, non_blocking=True)

        with autocast(enabled=(DEVICE == "cuda")):
            logits = sliding_window_inference(
                inputs=img,
                roi_size=ROI_SIZE,
                sw_batch_size=SW_BATCH,
                predictor=infer_fn,
                overlap=OVERLAP,
                mode="gaussian",
            )

        sanity_check_logits_and_labels(
            logits, lbl,
            prefix=f"[Val][Case {idx}]"
        )

        tc, wt, et = compute_dice_3ch(logits, lbl)
        tc_all += tc
        wt_all += wt
        et_all += et
        n += 1

        if debug and idx < 3:
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            print(
                f"    [Val Debug {idx}] logits={tuple(logits.shape)} "
                f"lbl={tuple(lbl.shape)} "
                f"logit_range=({logits.min().item():.4f},{logits.max().item():.4f}) "
                f"prob_mean={probs.mean().item():.4f} "
                f"pred_sum={[preds[:, i].sum().item() for i in range(3)]} "
                f"lbl_sum={[lbl[:, i].sum().item() for i in range(3)]} "
                f"dice(TC,WT,ET)=({tc*100:.2f},{wt*100:.2f},{et*100:.2f})"
            )

    tc_avg = tc_all / max(n, 1) * 100.0
    wt_avg = wt_all / max(n, 1) * 100.0
    et_avg = et_all / max(n, 1) * 100.0
    mean_d = (tc_avg + wt_avg + et_avg) / 3.0

    return et_avg, tc_avg, wt_avg, mean_d


# ============================================================
# checkpoint
# ============================================================
def save_checkpoint(model, path, epoch, best_dice, stage_name):
    ckpt = {
        "epoch": epoch,
        "best_dice": best_dice,
        "stage": stage_name,
        "model_state_dict": model.state_dict(),
    }
    torch.save(ckpt, path)


def load_checkpoint_to_model(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        model.load_state_dict(ckpt, strict=False)


# ============================================================
# 主函数
# ============================================================
def main():
    seed_everything(SEED)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 70)
    print("CMSFA + ARWL 两阶段训练（FGA关闭）")
    print("=" * 70)
    print(f"DEVICE = {DEVICE}")

    train_ds = BraTSDataset(TRAIN_CSV, DATA_ROOT, train=True)
    val_ds   = BraTSDataset(VAL_CSV, DATA_ROOT, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    model = SegFormer3D(
        in_channels=4,
        num_classes=3,
        embed_dims=(32, 64, 160, 256),
        num_heads=(1, 2, 5, 8),
        depths=(2, 2, 2, 2),
        sr_ratios=(4, 2, 1, 1),
        mlp_ratios=(4, 4, 4, 4),
        decoder_dim=256,
        use_fga=False,
    ).to(DEVICE)

    total_p = count_params(model)
    print(f"模型总参数: {total_p/1e6:.2f}M")

    missing_keys = load_baseline_weights(model, BASELINE_CKPT)

    new_p  = sum(p.numel() for n, p in model.named_parameters() if n in missing_keys)
    base_p = total_p - new_p
    print(f"CMSFA 新参数: {new_p/1e3:.1f}K")
    print(f"Backbone 已加载:  {base_p/1e3:.1f}K")

    criterion = AdaptiveRegionWeightedLoss(
        alpha=ARWL_ALPHA,
        bce_weight=BCE_WEIGHT,
    ).to(DEVICE)

    scaler = GradScaler(enabled=(DEVICE == "cuda"))
    best_dice = 0.0
    best_path = os.path.join(SAVE_DIR, "best_cmsfa_arwl_no_fga.pth")

    print()
    print("=" * 70)
    print(f"STAGE 1: 冻结 Backbone，只训练 CMSFA + Decoder ({S1_EPOCHS} epochs)")
    print("=" * 70)

    freeze_backbone(model)

    if hasattr(model.segformer_encoder.embed_1, "alpha"):
        alpha_v = torch.sigmoid(model.segformer_encoder.embed_1.alpha).item()
        print(f"alpha 初始: {alpha_v:.4f}")

    opt_s1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=S1_LR,
        weight_decay=S1_WD,
    )

    t0 = time.time()
    for ep in range(1, S1_EPOCHS + 1):
        lr = cosine_lr(opt_s1, ep, S1_EPOCHS, S1_LR)

        loss_all, loss_seg, loss_fg = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=opt_s1,
            scaler=scaler,
            criterion=criterion,
            grad_accum=GRAD_ACCUM,
            epoch=ep,
        )

        alpha_msg = ""
        if hasattr(model.segformer_encoder.embed_1, "alpha"):
            alpha_v = torch.sigmoid(model.segformer_encoder.embed_1.alpha).item()
            alpha_msg = f" α={alpha_v:.4f}"

        mins = (time.time() - t0) / 60.0

        print(
            f"S1 [{ep:03d}/{S1_EPOCHS}] "
            f"loss={loss_all:.4f} (seg={loss_seg:.4f}, fg={loss_fg:.4f})"
            f"{alpha_msg} lr={lr:.6f} ({mins:.1f} min)"
        )

        if ep % VAL_EVERY == 0:
            et, tc, wt, mean_d = validate(model, val_loader, debug=True)
            print(f"  -> Val: ET={et:.2f}% TC={tc:.2f}% WT={wt:.2f}% Mean={mean_d:.2f}%")

            if mean_d > best_dice:
                best_dice = mean_d
                save_checkpoint(model, best_path, ep, best_dice, "stage1")
                print(f"  ★ New best: {best_dice:.2f}%")

    print(f"Stage 1 完成, best = {best_dice:.2f}%")

    print()
    print("=" * 70)
    print(f"STAGE 2: 全参数联合微调 ({S2_EPOCHS} epochs)")
    print("=" * 70)

    load_checkpoint_to_model(model, best_path, DEVICE)
    unfreeze_all(model)

    opt_s2 = torch.optim.AdamW(
        model.parameters(),
        lr=S2_LR,
        weight_decay=S2_WD,
    )

    t0 = time.time()
    for ep in range(1, S2_EPOCHS + 1):
        lr = cosine_lr(opt_s2, ep, S2_EPOCHS, S2_LR)

        loss_all, loss_seg, loss_fg = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=opt_s2,
            scaler=scaler,
            criterion=criterion,
            grad_accum=GRAD_ACCUM,
            epoch=ep,
        )

        alpha_msg = ""
        if hasattr(model.segformer_encoder.embed_1, "alpha"):
            alpha_v = torch.sigmoid(model.segformer_encoder.embed_1.alpha).item()
            alpha_msg = f" α={alpha_v:.4f}"

        mins = (time.time() - t0) / 60.0

        print(
            f"S2 [{ep:03d}/{S2_EPOCHS}] "
            f"loss={loss_all:.4f} (seg={loss_seg:.4f}, fg={loss_fg:.4f})"
            f"{alpha_msg} lr={lr:.8f} ({mins:.1f} min)"
        )

        if ep % VAL_EVERY == 0:
            et, tc, wt, mean_d = validate(model, val_loader, debug=True)
            print(f"  -> Val: ET={et:.2f}% TC={tc:.2f}% WT={wt:.2f}% Mean={mean_d:.2f}%")

            if mean_d > best_dice:
                best_dice = mean_d
                save_checkpoint(model, best_path, ep, best_dice, "stage2")
                print(f"  ★ New best: {best_dice:.2f}%")

    print()
    print("=" * 70)
    print(f"训练完成! Best Mean Dice: {best_dice:.2f}%")
    print(f"模型保存路径: {best_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
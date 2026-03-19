#!/usr/bin/env python3
"""
两阶段 CMSFA 训练 — BraTS2017
Stage 1: 冻结backbone，只训CMSFA新参数 (50 epochs, lr=1e-3)
Stage 2: 全部解冻，联合微调 (250 epochs, lr=5e-5, PolyLR)
Loss: Dice + BCE (论文用的)
"""

import os, sys, csv, time, random, math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from collections import OrderedDict
from monai.inferers import sliding_window_inference

PROJECT = "/root/autodl-tmp/SEGFORMER3D_HOME"
sys.path.insert(0, PROJECT)
from architectures.segformer3d import SegFormer3D

# ============================================================
# 路径配置
# ============================================================
DATA_ROOT    = f"{PROJECT}/data/brats2017_seg"
TRAIN_CSV    = f"{DATA_ROOT}/train.csv"
VAL_CSV      = f"{DATA_ROOT}/validation.csv"
BASELINE_CKPT = f"{PROJECT}/experiments/brats_2017/template_experiment/1biaozhun/best_dice_checkpoint/best_dice_model_post_cutoff/pytorch_model.bin"
SAVE_DIR     = f"{PROJECT}/experiments/brats_2017/cmsfa_v2"

DEVICE = "cuda"
SEED   = 42

# Stage 1: 只训练 CMSFA 新参数
S1_EPOCHS = 50
S1_LR     = 1e-3
S1_WD     = 0.01

# Stage 2: 全参数微调
S2_EPOCHS = 250
S2_LR     = 5e-5
S2_WD     = 0.01

BATCH_SIZE  = 2
GRAD_ACCUM  = 2    # 等效 batch_size=4 (和论文一致)
NUM_WORKERS = 8
VAL_EVERY   = 10   # 每 N 个 epoch 验证一次

# 通道映射 (已验证: ch0=TC, ch1=WT, ch2=ET)
CH_TC, CH_WT, CH_ET = 0, 1, 2


# ============================================================
# 数据集
# ============================================================
class BraTSDataset(Dataset):
    def __init__(self, csv_path, data_root, train=True):
        self.data_root = data_root
        self.train = train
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

        print(f"  {'训练' if train else '验证'}集: {len(self.cases)} 例")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        d, name = self.cases[idx]
        img = torch.load(os.path.join(d, f"{name}_modalities.pt"),
                         map_location="cpu", weights_only=False)
        lbl = torch.load(os.path.join(d, f"{name}_label.pt"),
                         map_location="cpu", weights_only=False)

        if isinstance(img, np.ndarray): img = torch.from_numpy(img)
        if isinstance(lbl, np.ndarray): lbl = torch.from_numpy(lbl)
        img, lbl = img.float(), lbl.float()

        # 训练时随机翻转 (3 个轴)
        if self.train:
            for dim in [1, 2, 3]:
                if random.random() > 0.5:
                    img = torch.flip(img, [dim])
                    lbl = torch.flip(lbl, [dim])

        return img, lbl


# ============================================================
# Dice + BCE Loss (论文用的)
# ============================================================
class DiceCELoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """logits, targets: (B, 3, D, H, W)"""
        probs = torch.sigmoid(logits)

        # Dice loss (per-channel, 取均值)
        inter = (probs * targets).sum(dim=(2, 3, 4))
        union = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        dice  = (2 * inter + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()

        # BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets)

        return dice_loss + bce_loss


# ============================================================
# 模型构建
# ============================================================
def build_model():
    return SegFormer3D(
        in_channels=4, num_classes=3,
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


# ============================================================
# 加载 baseline 权重到 CMSFA 模型
# ============================================================
def load_baseline_weights(model):
    print(f"  初始化: 从 baseline 权重加载")
    sd = torch.load(BASELINE_CKPT, map_location="cpu", weights_only=False)

    clean = OrderedDict()
    for k, v in sd.items():
        nk = k.replace("module.", "")
        # baseline 的 embed_1.patch_embeddings → CMSFA 的 embed_1.joint_embed
        if "embed_1.patch_embeddings" in nk:
            nk = nk.replace("patch_embeddings", "joint_embed")
        clean[nk] = v

    missing, unexpected = model.load_state_dict(clean, strict=False)
    print(f"  ✅ Backbone 权重加载完毕")
    print(f"  CMSFA 新参数 ({len(missing)} keys) 将从头训练:")
    for k in missing:
        print(f"      {k}")
    return model


# ============================================================
# 分离 CMSFA 参数和 Backbone 参数
# ============================================================
def split_params(model):
    cmsfa_keywords = ["modal_embeds", "freq_cross", "spatial_gate", "blend", "alpha"]
    cmsfa_params  = []
    backbone_params = []

    for name, param in model.named_parameters():
        if any(kw in name for kw in cmsfa_keywords):
            cmsfa_params.append(param)
        else:
            backbone_params.append(param)

    c_count = sum(p.numel() for p in cmsfa_params)
    b_count = sum(p.numel() for p in backbone_params)
    print(f"  CMSFA 参数: {c_count/1e3:.1f}K  |  Backbone 参数: {b_count/1e3:.1f}K")
    return cmsfa_params, backbone_params


# ============================================================
# Dice 计算
# ============================================================
def dice_one(p, g, eps=1e-5):
    return ((2 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)).item()


@torch.no_grad()
def validate(model, val_dl):
    model.eval()
    results = []

    for img, lbl in val_dl:
        img = img.to(DEVICE)
        logits = sliding_window_inference(
            img, (128, 128, 128), 4, model, overlap=0.5, mode="gaussian")
        pred = (torch.sigmoid(logits) > 0.5).float().cpu()
        lbl = lbl.float()

        for b in range(pred.shape[0]):
            et = dice_one(pred[b, CH_ET], lbl[b, CH_ET])
            tc = dice_one(pred[b, CH_TC], lbl[b, CH_TC])
            wt = dice_one(pred[b, CH_WT], lbl[b, CH_WT])
            results.append({"ET": et, "TC": tc, "WT": wt})

    me = np.mean([r["ET"] for r in results]) * 100
    mt = np.mean([r["TC"] for r in results]) * 100
    mw = np.mean([r["WT"] for r in results]) * 100
    mm = (me + mt + mw) / 3
    model.train()
    return me, mt, mw, mm


# ============================================================
# 训练主循环
# ============================================================
def train_one_epoch(model, train_dl, optimizer, criterion, scaler, epoch_str):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for step, (img, lbl) in enumerate(train_dl):
        img, lbl = img.to(DEVICE), lbl.to(DEVICE)

        with torch.cuda.amp.autocast():
            out = model(img)
            loss = criterion(out, lbl) / GRAD_ACCUM

        scaler.scale(loss).backward()

        if (step + 1) % GRAD_ACCUM == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACCUM

    return total_loss / max(len(train_dl), 1)


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 60)
    print("  CMSFA v2 两阶段训练")
    print("=" * 60)

    # 数据
    train_ds = BraTSDataset(TRAIN_CSV, DATA_ROOT, train=True)
    val_ds   = BraTSDataset(VAL_CSV,   DATA_ROOT, train=False)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, drop_last=True, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                          num_workers=4, pin_memory=True)

    # 模型
    model = build_model()
    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  模型参数: {total_p:.2f}M")
    model = load_baseline_weights(model)
    model.to(DEVICE)

    cmsfa_params, backbone_params = split_params(model)
    criterion = DiceCELoss()
    scaler = torch.cuda.amp.GradScaler()
    best_dice = 0.0
    best_path = os.path.join(SAVE_DIR, "best_cmsfa_v2.bin")

    # ==========================================================
    # STAGE 1: 冻结 Backbone, 只训练 CMSFA 新参数
    # ==========================================================
    print(f"\n{'=' * 60}")
    print(f"  STAGE 1: 冻结 Backbone, 只训练 CMSFA ({S1_EPOCHS} epochs)")
    print(f"  LR={S1_LR}, Loss=Dice+CE")
    print(f"{'=' * 60}")

    for p in backbone_params:
        p.requires_grad = False

    # 初始化 alpha = 0.0 → sigmoid(0)=0.5, 让 CMSFA 有 50% 话语权
    with torch.no_grad():
        model.segformer_encoder.embed_1.alpha.fill_(0.0)
    print(f"  alpha 初始化: sigmoid(0.0) = 0.5000")

    opt1 = torch.optim.AdamW(
        [p for p in cmsfa_params if p.requires_grad],
        lr=S1_LR, weight_decay=S1_WD
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt1, T_max=S1_EPOCHS, eta_min=1e-5
    )

    t0 = time.time()
    for epoch in range(1, S1_EPOCHS + 1):
        loss = train_one_epoch(model, train_dl, opt1, criterion, scaler,
                               f"S1 {epoch}/{S1_EPOCHS}")
        sched1.step()
        a = torch.sigmoid(model.segformer_encoder.embed_1.alpha).item()
        lr = sched1.get_last_lr()[0]
        elapsed = time.time() - t0
        print(f"  S1 [{epoch:3d}/{S1_EPOCHS}]  "
              f"loss={loss:.4f}  alpha={a:.4f}  lr={lr:.6f}  "
              f"({elapsed/60:.1f}min)")

        if epoch % VAL_EVERY == 0:
            me, mt, mw, mm = validate(model, val_dl)
            print(f"    -> Val: ET={me:.1f}% TC={mt:.1f}% WT={mw:.1f}% Mean={mm:.2f}%")
            if mm > best_dice:
                best_dice = mm
                torch.save(model.state_dict(), best_path)
                print(f"    * New best: {mm:.2f}%")

    print(f"  Stage 1 完成, alpha = {a:.4f}, best = {best_dice:.2f}%")

    # ==========================================================
    # STAGE 2: 全参数微调 + PolyLR (和论文一致)
    # ==========================================================
    print(f"\n{'=' * 60}")
    print(f"  STAGE 2: 全参数联合微调 ({S2_EPOCHS} epochs)")
    print(f"  LR={S2_LR}, PolyLR decay^0.9, Loss=Dice+CE")
    print(f"{'=' * 60}")

    for p in backbone_params:
        p.requires_grad = True

    # CMSFA 参数用正常 lr, backbone 用 0.5x lr (已训好, 不要破坏)
    opt2 = torch.optim.AdamW([
        {"params": [p for p in cmsfa_params if p.requires_grad], "lr": S2_LR},
        {"params": [p for p in backbone_params if p.requires_grad], "lr": S2_LR * 0.5},
    ], weight_decay=S2_WD)

    # PolyLR: lr = base_lr * (1 - epoch/total)^0.9
    poly_fn = lambda ep: max((1.0 - ep / S2_EPOCHS) ** 0.9, 1e-6)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda=poly_fn)

    t0 = time.time()
    for epoch in range(1, S2_EPOCHS + 1):
        loss = train_one_epoch(model, train_dl, opt2, criterion, scaler,
                               f"S2 {epoch}/{S2_EPOCHS}")
        sched2.step()
        a = torch.sigmoid(model.segformer_encoder.embed_1.alpha).item()
        lr = sched2.get_last_lr()[0]
        elapsed = time.time() - t0
        print(f"  S2 [{epoch:3d}/{S2_EPOCHS}]  "
              f"loss={loss:.4f}  alpha={a:.4f}  lr={lr:.8f}  "
              f"({elapsed/60:.1f}min)")

        if epoch % VAL_EVERY == 0:
            me, mt, mw, mm = validate(model, val_dl)
            print(f"    -> Val: ET={me:.1f}% TC={mt:.1f}% WT={mw:.1f}% Mean={mm:.2f}%")
            if mm > best_dice:
                best_dice = mm
                torch.save(model.state_dict(), best_path)
                print(f"    * New best: {mm:.2f}% (vs baseline={mm-82.92:+.2f}%)")

        # 每50 epoch 保存一次备份
        if epoch % 50 == 0:
            bk = os.path.join(SAVE_DIR, f"s2_epoch{epoch}.bin")
            torch.save(model.state_dict(), bk)

    # ==========================================================
    # 最终结果
    # ==========================================================
    print(f"\n{'=' * 60}")
    print(f"  训练完成!")
    print(f"  最佳 Mean Dice = {best_dice:.2f}%")
    print(f"  Baseline       = 82.92%")
    print(f"  差距           = {best_dice - 82.92:+.2f}%")
    print(f"  权重: {best_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

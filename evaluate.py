#!/usr/bin/env python3
# /root/autodl-tmp/SEGFORMER3D_HOME/evaluate.py
"""
BraTS2017 公平对比验证 — Baseline vs CMSFA
用法:
  python evaluate.py --mode both              # baseline + CMSFA 对比 (无TTA)
  python evaluate.py --mode both --tta        # baseline + CMSFA 对比 (有TTA)
  python evaluate.py --mode cmsfa             # 只跑 CMSFA
  python evaluate.py --mode baseline          # 只跑 Baseline
"""

import os, sys, csv, argparse, torch, numpy as np
from tqdm import tqdm
from collections import OrderedDict
from monai.inferers import sliding_window_inference

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = "/root/autodl-tmp/SEGFORMER3D_HOME"
sys.path.insert(0, PROJECT_ROOT)

from architectures.segformer3d import SegFormer3D

CHECKPOINT_CMSFA    = "/root/autodl-tmp/SEGFORMER3D_HOME/experiments/brats_2017/cmsfa_v2/best_cmsfa_v2.bin"
CHECKPOINT_BASELINE = "/root/autodl-tmp/SEGFORMER3D_HOME/experiments/brats_2017/template_experiment/1biaozhun/best_dice_checkpoint/best_dice_model_post_cutoff/pytorch_model.bin"
DATA_ROOT           = "/root/autodl-tmp/SEGFORMER3D_HOME/data/brats2017_seg"
VAL_CSV             = "/root/autodl-tmp/SEGFORMER3D_HOME/data/brats2017_seg/validation.csv"
SAVE_DIR            = "/root/autodl-tmp/SEGFORMER3D_HOME/experiments/brats_2017/template_experiment"

ROI_SIZE       = (128, 128, 128)
SW_BATCH_SIZE  = 4
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 通道映射 (已通过数据验证)
# ch0: sum=10558 → TC (肿瘤核心, 中等大小)
# ch1: sum=73657 → WT (整体肿瘤, 最大)
# ch2: sum=7167  → ET (增强肿瘤, 最小)
# ============================================================
CH_TC, CH_WT, CH_ET = 0, 1, 2


# ============================================================
# 参数解析
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cmsfa", "baseline", "both"], default="both")
    p.add_argument("--tta", action="store_true", help="启用 TTA (三轴翻转)")
    return p.parse_args()


# ============================================================
# 建模型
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
# 加载权重
# ============================================================
def load_checkpoint(model, mode):
    ckpt = CHECKPOINT_CMSFA if mode == "cmsfa" else CHECKPOINT_BASELINE
    print(f"  权重: {ckpt}")
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)

    clean = OrderedDict()
    for k, v in sd.items():
        nk = k.replace("module.", "")
        # baseline 权重的 embed_1 还叫 patch_embeddings，
        # 但当前模型(CMSFA版)的 embed_1 改名叫 joint_embed
        if mode == "baseline" and "embed_1.patch_embeddings" in nk:
            nk = nk.replace("patch_embeddings", "joint_embed")
        clean[nk] = v

    missing, unexpected = model.load_state_dict(clean, strict=False)
    if missing:
        print(f"  ⚠ Missing: {len(missing)} keys (CMSFA新增参数，baseline模式不影响)")
        for k in missing[:5]:
            print(f"      {k}")
    if unexpected:
        print(f"  ⚠ Unexpected: {len(unexpected)} keys")
        for k in unexpected[:5]:
            print(f"      {k}")
    if not missing and not unexpected:
        print("  ✅ 权重完美加载")

    # baseline 模式: 强制禁用 CMSFA (alpha→-100, sigmoid≈0, 100%用原始embed)
    if mode == "baseline":
        try:
            cmsfa = model.segformer_encoder.embed_1
            if hasattr(cmsfa, "alpha"):
                with torch.no_grad():
                    cmsfa.alpha.fill_(-100.0)
                print("  [Baseline] CMSFA 已禁用 (alpha=-100 → sigmoid≈0 → 100%原始embed)")
        except Exception:
            pass
    else:
        try:
            cmsfa = model.segformer_encoder.embed_1
            if hasattr(cmsfa, "alpha"):
                print(f"  [CMSFA] alpha(sigmoid) = {torch.sigmoid(cmsfa.alpha).item():.4f}")
        except Exception:
            pass

    return model


# ============================================================
# 数据加载
# ============================================================
def load_val_cases():
    cases = []
    with open(VAL_CSV) as f:
        for row in csv.DictReader(f):
            raw = row["data_path"].strip()
            name = row["case_name"].strip()
            if "brats2017_seg/" in raw:
                rel = raw.split("brats2017_seg/")[-1]
                d = os.path.join(DATA_ROOT, rel)
            else:
                d = os.path.join(SAVE_DIR, raw)
            cases.append((d, name))
    print(f"  验证集: {len(cases)} 例")
    return cases


def load_case(case_dir, case_name):
    img = torch.load(os.path.join(case_dir, f"{case_name}_modalities.pt"),
                     map_location="cpu", weights_only=False)
    lbl = torch.load(os.path.join(case_dir, f"{case_name}_label.pt"),
                     map_location="cpu", weights_only=False)
    if isinstance(img, np.ndarray): img = torch.from_numpy(img)
    if isinstance(lbl, np.ndarray): lbl = torch.from_numpy(lbl)
    return img.float(), lbl.float()


# ============================================================
# Dice 计算 — 通道映射已修正
# ============================================================
def dice_single(p, g, eps=1e-5):
    return ((2.0 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)).item()


def compute_dice(pred_probs, label):
    """
    pred_probs: (3, D, H, W)  sigmoid 概率
    label:      (3, D, H, W)  三通道二值  或  (D,H,W) 整数
    返回 {"ET": x, "TC": x, "WT": x}
    """
    pred = (pred_probs > 0.5).float()

    if label.dim() == 4 and label.shape[0] == 3:
        gt = label.float()
        # 修正后: ch0=TC, ch1=WT, ch2=ET
        tc = dice_single(pred[CH_TC], gt[CH_TC])
        wt = dice_single(pred[CH_WT], gt[CH_WT])
        et = dice_single(pred[CH_ET], gt[CH_ET])
    else:
        # 整数标签 {0,1,2,4}
        if label.dim() == 4:
            label = label.squeeze(0)
        g = label.long()
        gt_wt = ((g == 1) | (g == 2) | (g == 4)).float()
        gt_tc = ((g == 1) | (g == 4)).float()
        gt_et = (g == 4).float()
        wt = dice_single(pred[CH_WT], gt_wt)
        tc = dice_single(pred[CH_TC], gt_tc)
        et = dice_single(pred[CH_ET], gt_et)

    return {"ET": et, "TC": tc, "WT": wt}


# ============================================================
# 推理
# ============================================================
@torch.no_grad()
def infer(model, x, use_tta=False):
    def _sw(inp):
        return sliding_window_inference(
            inp, ROI_SIZE, SW_BATCH_SIZE, model, overlap=0.5, mode="gaussian")

    logits = _sw(x)
    if use_tta:
        for dim in [2, 3, 4]:
            logits = logits + torch.flip(_sw(torch.flip(x, [dim])), [dim])
        logits = logits / 4.0
    return torch.sigmoid(logits)


# ============================================================
# 验证循环
# ============================================================
def validate(model, cases, use_tta=False):
    model.eval().to(DEVICE)
    tag = "TTA" if use_tta else "No-TTA"
    results = []

    for case_dir, name in tqdm(cases, desc=f"验证({tag})"):
        img, lbl = load_case(case_dir, name)
        x = img.unsqueeze(0).to(DEVICE)
        probs = infer(model, x, use_tta).squeeze(0).cpu()
        d = compute_dice(probs, lbl)
        d["case"] = name
        results.append(d)
        m = (d["ET"] + d["TC"] + d["WT"]) / 3
        tqdm.write(
            f"  {name:12s}  "
            f"ET={d['ET']*100:6.2f}%  "
            f"TC={d['TC']*100:6.2f}%  "
            f"WT={d['WT']*100:6.2f}%  "
            f"Mean={m*100:6.2f}%"
        )
        del x, probs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


# ============================================================
# 汇总 & 保存
# ============================================================
def summarize(results, label, tag):
    et = [r["ET"] for r in results]
    tc = [r["TC"] for r in results]
    wt = [r["WT"] for r in results]
    me, mt, mw = np.mean(et) * 100, np.mean(tc) * 100, np.mean(wt) * 100
    mm = (me + mt + mw) / 3

    print()
    print("=" * 65)
    print(f"  {label}  [{tag}]")
    print("=" * 65)
    print(f"  {'':8s}  {'ET':>10s}  {'TC':>10s}  {'WT':>10s}")
    print(f"  {'─' * 44}")
    print(f"  {'Mean':8s}  {me:9.2f}%  {mt:9.2f}%  {mw:9.2f}%")
    print(f"  {'Std':8s}  {np.std(et)*100:9.2f}%  {np.std(tc)*100:9.2f}%  {np.std(wt)*100:9.2f}%")
    print(f"  {'Median':8s}  {np.median(et)*100:9.2f}%  {np.median(tc)*100:9.2f}%  {np.median(wt)*100:9.2f}%")
    print(f"\n  ★ Mean Dice = {mm:.2f}%")
    print("=" * 65)

    # 最差/最好 5 个
    ranked = sorted(results, key=lambda r: (r["ET"] + r["TC"] + r["WT"]) / 3)
    print("\n  最差 5 例:")
    for r in ranked[:5]:
        print(f"    {r['case']:12s}  Mean={(r['ET']+r['TC']+r['WT'])/3*100:.2f}%")
    print("\n  最好 5 例:")
    for r in ranked[-5:]:
        print(f"    {r['case']:12s}  Mean={(r['ET']+r['TC']+r['WT'])/3*100:.2f}%")

    # 保存 CSV
    safe_label = label.lower().replace(" ", "_").replace("+", "")
    csv_path = os.path.join(SAVE_DIR, f"val_{safe_label}_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "ET", "TC", "WT", "Mean"])
        for r in results:
            m = (r["ET"] + r["TC"] + r["WT"]) / 3
            w.writerow([r["case"], f"{r['ET']:.6f}", f"{r['TC']:.6f}",
                        f"{r['WT']:.6f}", f"{m:.6f}"])
        w.writerow(["MEAN", f"{np.mean(et):.6f}", f"{np.mean(tc):.6f}",
                     f"{np.mean(wt):.6f}", f"{mm/100:.6f}"])
    print(f"\n  保存: {csv_path}")

    return me, mt, mw, mm


# ============================================================
# 对比表
# ============================================================
def print_comparison(baseline_scores, cmsfa_scores, tag):
    be, bt, bw, bm = baseline_scores
    ce, ct, cw, cm = cmsfa_scores
    print()
    print("=" * 65)
    print(f"  ★★★  公平对比 ({tag})  ★★★")
    print("=" * 65)
    print(f"  {'Model':15s}  {'ET':>8s}  {'TC':>8s}  {'WT':>8s}  {'Mean':>8s}")
    print(f"  {'─' * 52}")
    print(f"  {'Baseline':15s}  {be:7.2f}%  {bt:7.2f}%  {bw:7.2f}%  {bm:7.2f}%")
    print(f"  {'CMSFA (Ours)':15s}  {ce:7.2f}%  {ct:7.2f}%  {cw:7.2f}%  {cm:7.2f}%")
    print(f"  {'─' * 52}")
    de, dt, dw, dm = ce - be, ct - bt, cw - bw, cm - bm
    print(f"  {'Δ (Ours-Base)':15s}  {de:+7.2f}%  {dt:+7.2f}%  {dw:+7.2f}%  {dm:+7.2f}%")
    print("=" * 65)
    if dm > 0:
        print(f"\n  ✅ CMSFA 超过 Baseline {dm:+.2f}%")
    else:
        print(f"\n  ⚠  CMSFA 低于 Baseline {dm:.2f}%，需要继续优化训练")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    args = parse_args()
    tta = args.tta
    tag = "tta" if tta else "no_tta"

    print("=" * 65)
    print(f"  BraTS2017 验证  |  模式: {args.mode}  |  TTA: {tta}")
    print(f"  通道: ch0=TC  ch1=WT  ch2=ET")
    print("=" * 65)

    cases = load_val_cases()

    baseline_scores = None
    cmsfa_scores = None

    # --- Baseline ---
    if args.mode in ("baseline", "both"):
        print(f"\n{'=' * 65}")
        print("  >>> Baseline SegFormer3D")
        print(f"{'=' * 65}")
        model_b = build_model()
        print(f"  参数量: {sum(p.numel() for p in model_b.parameters()) / 1e6:.2f}M")
        model_b = load_checkpoint(model_b, "baseline")
        res_b = validate(model_b, cases, use_tta=tta)
        baseline_scores = summarize(res_b, "Baseline", tag)
        del model_b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- CMSFA ---
    if args.mode in ("cmsfa", "both"):
        print(f"\n{'=' * 65}")
        print("  >>> CMSFA + SegFormer3D")
        print(f"{'=' * 65}")
        model_c = build_model()
        print(f"  参数量: {sum(p.numel() for p in model_c.parameters()) / 1e6:.2f}M")
        model_c = load_checkpoint(model_c, "cmsfa")
        res_c = validate(model_c, cases, use_tta=tta)
        cmsfa_scores = summarize(res_c, "CMSFA", tag)
        del model_c
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- 对比表 ---
    if baseline_scores and cmsfa_scores:
        print_comparison(baseline_scores, cmsfa_scores, tag)
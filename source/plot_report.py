#!/usr/bin/env python
"""학습 로그 → 리포트용 그래프 생성 (report/ 에 저장)."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "outputs/train_finetune_v1.log"
REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spszine" if False else "axes.axisbelow": True})

ITERS_PER_EPOCH = 599
BASELINE_MAP = 0.745
BASELINE_AP50 = 0.778

# --- 검증된 평가 수치 (ppdet eval, 동일 val 39장) ---
PER_CLASS = {  # class: (baseline, finetuned)  -- gt 있는 클래스만
    "figure_title": (0.178, 0.355), "doc_title": (0.687, 0.807),
    "chart": (0.745, 0.832), "algorithm": (0.789, 0.859),
    "image": (0.450, 0.495), "paragraph_title": (0.778, 0.788),
    "header": (0.836, 0.833), "text": (0.730, 0.720),
    "footer": (1.000, 0.987), "number": (1.000, 0.923),
    "table": (0.956, 0.810), "formula": (0.791, 0.633),
}
OVERALL = {"mAP@[.5:.95]": (0.745, 0.754), "AP@.50": (0.778, 0.809), "AP@.75": (0.750, 0.780)}


def parse_log():
    losses = []   # (global_iter, loss)
    lrs = []
    map_pts = []  # per-eval mAP
    ap50_pts = []
    txt = LOG.read_text(errors="ignore")
    for m in re.finditer(r"Epoch: \[(\d+)\] \[\s*(\d+)/(\d+)\].*?learning_rate: ([\d.eE+-]+).*?loss: ([\d.]+)", txt):
        ep, it, tot, lr, loss = int(m[1]), int(m[2]), int(m[3]), float(m[4]), float(m[5])
        losses.append((ep * tot + it, loss)); lrs.append((ep * tot + it, lr))
    for m in re.finditer(r"Average Precision  \(AP\) @\[ IoU=0\.50:0\.95 \| area=   all \| maxDets=100 \] = ([\d.]+)", txt):
        map_pts.append(float(m[1]))
    for m in re.finditer(r"Average Precision  \(AP\) @\[ IoU=0\.50      \| area=   all \| maxDets=100 \] = ([\d.]+)", txt):
        ap50_pts.append(float(m[1]))
    return losses, lrs, map_pts, ap50_pts


def fig_loss(losses):
    xs = [a for a, _ in losses]; ys = [b for _, b in losses]
    # 이동평균 스무딩
    k = 5; sm = [sum(ys[max(0,i-k):i+1])/len(ys[max(0,i-k):i+1]) for i in range(len(ys))]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, ys, color="#9ec5fe", lw=1, alpha=0.6, label="train loss (raw)")
    ax.plot(xs, sm, color="#1f4eb8", lw=2, label="train loss (smoothed)")
    ax.set_xlabel("iteration"); ax.set_ylabel("total loss")
    ax.set_title("Fine-tuning Training Loss (RT-DETR / PP-DocLayout_plus-L)")
    ax.legend()
    fig.tight_layout(); fig.savefig(REPORT / "01_training_loss.png"); plt.close(fig)


def fig_val_map(map_pts, ap50_pts):
    epochs = [(i + 1) * 2 for i in range(len(map_pts))]  # snapshot_epoch=2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(BASELINE_MAP, color="#888", ls="--", lw=1.5, label=f"baseline mAP {BASELINE_MAP}")
    ax.axhline(BASELINE_AP50, color="#bbb", ls=":", lw=1.5, label=f"baseline AP@.50 {BASELINE_AP50}")
    ax.plot(epochs, map_pts, "-o", color="#1f9d55", lw=2, label="val mAP@[.5:.95]")
    ax.plot(epochs, ap50_pts, "-s", color="#e8590c", lw=2, label="val AP@.50")
    best = max(map_pts); bi = epochs[map_pts.index(best)]
    ax.annotate(f"best {best}", (bi, best), textcoords="offset points", xytext=(-10, 8),
                color="#1f9d55", fontweight="bold")
    ax.set_xlabel("epoch"); ax.set_ylabel("AP"); ax.set_ylim(0.65, 0.85)
    ax.set_title("Validation mAP over Fine-tuning (held-out 39 pages)")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(REPORT / "02_val_map_curve.png"); plt.close(fig)


def fig_overall():
    keys = list(OVERALL); base = [OVERALL[k][0] for k in keys]; ft = [OVERALL[k][1] for k in keys]
    import numpy as np
    x = np.arange(len(keys)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 4.5))
    b1 = ax.bar(x - w/2, base, w, label="baseline", color="#adb5bd")
    b2 = ax.bar(x + w/2, ft, w, label="fine-tuned", color="#1f9d55")
    for b in list(b1) + list(b2):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005, f"{b.get_height():.3f}",
                ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(keys); ax.set_ylim(0.6, 0.88)
    ax.set_ylabel("AP"); ax.set_title("Overall Metrics: Baseline vs Fine-tuned (same val)")
    ax.legend()
    fig.tight_layout(); fig.savefig(REPORT / "03_overall_metrics.png"); plt.close(fig)


def fig_per_class():
    import numpy as np
    items = sorted(PER_CLASS.items(), key=lambda kv: kv[1][1] - kv[1][0], reverse=True)
    names = [k for k, _ in items]
    base = [v[0] for _, v in items]; ft = [v[1] for _, v in items]
    y = np.arange(len(names)); h = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(y - h/2, base, h, label="baseline", color="#adb5bd")
    ax.barh(y + h/2, ft, h, label="fine-tuned", color="#1f6fd6")
    for i, (b, f) in enumerate(zip(base, ft)):
        d = f - b; c = "#2b8a3e" if d >= 0 else "#c92a2a"
        ax.text(max(b, f) + 0.01, i, f"{d:+.3f}", va="center", color=c, fontsize=9, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 1.15); ax.set_xlabel("AP@[.5:.95]")
    ax.set_title("Per-class AP: Baseline vs Fine-tuned (sorted by gain)")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(REPORT / "04_per_class_ap.png"); plt.close(fig)


def main():
    losses, lrs, map_pts, ap50_pts = parse_log()
    print(f"loss points: {len(losses)}, eval points: mAP {len(map_pts)}, AP50 {len(ap50_pts)}")
    fig_loss(losses)
    fig_val_map(map_pts, ap50_pts)
    fig_overall()
    fig_per_class()
    print("saved:", [p.name for p in sorted(REPORT.glob('*.png'))])


if __name__ == "__main__":
    main()

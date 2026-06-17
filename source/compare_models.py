#!/usr/bin/env python
"""원본 vs 파인튜닝 모델 예측 비교.
  - 두 모델을 동일 ppdet 파이프라인(800입력)으로 전 이미지 추론
  - 예측이 많이 바뀐 상위 N장 선정 (IoU+class 매칭 기반 divergence)
  - 좌(원본)/우(파인튜닝) 나란히 합성 이미지 저장
사용: python compare_models.py --topk 50 --score 0.5 [--limit 0]
"""
import argparse, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
REPO = Path(os.path.expanduser("~/miniconda3/envs/ocr/lib/python3.12/site-packages/paddlex/repo_manager/repos/PaddleDetection"))
CFG = ROOT / "source/configs/rtdetr_finetune_v1.yml"
W_BASE = ROOT / "pretrained/PP-DocLayout_plus-L_pretrained.pdparams"
W_FT = ROOT / "output/finetune_v1/best_model.pdparams"
IMG_DIR = ROOT / "dataset/layout_lecture/images"
OUTV = ROOT / "outputs/compare_before_after"

LABELS = ["paragraph_title","image","text","number","abstract","content","figure_title",
          "formula","table","reference","doc_title","footnote","header","algorithm",
          "footer","seal","chart","formula_number","aside_text","reference_content"]
COLORS = ["#e6194B","#3cb44b","#4363d8","#f58231","#911eb4","#42d4f4","#f032e6",
          "#bfef45","#fabed4","#469990","#dcbeff","#9A6324","#808000","#800000",
          "#000075","#a9a9a9","#ffd8b1","#aaffc3","#e6beff","#fffac8"]


def font(sz):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def predict_all(weights, images, score):
    """{path: [(clsid,score,x1,y1,x2,y2),...]} 반환"""
    from ppdet.core.workspace import load_config, create  # noqa
    from ppdet.engine import Trainer
    from ppdet.utils.check import check_config
    cfg = load_config(str(CFG))
    cfg['weights'] = str(weights)
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(str(weights))
    results = trainer.predict(images, draw_threshold=score, visualize=False,
                              save_results=False)
    imid2path = trainer.dataset.get_imid2path()
    out = {}
    for outs in results:
        bbox = outs['bbox']           # [N,6] clsid,score,x1,y1,x2,y2
        nums = outs['bbox_num']
        ids = outs['im_id']
        start = 0
        for i, im_id in enumerate(ids):
            end = start + int(nums[i])
            path = imid2path[int(im_id)]
            boxes = [tuple(map(float, b)) for b in bbox[start:end] if float(b[1]) >= score]
            out[path] = boxes
            start = end
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1); y1 = max(ay1, by1); x2 = min(ax2, bx2); y2 = min(ay2, by2)
    iw = max(0, x2 - x1); ih = max(0, y2 - y1); inter = iw * ih
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / ua if ua > 0 else 0


def divergence(ba, bb):
    """매칭 안 되는 박스 수 + 클래스 플립 = 변화량"""
    used = set(); flips = 0; matched = 0
    for a in ba:
        best = -1; bj = -1
        for j, b in enumerate(bb):
            if j in used: continue
            i = iou(a[2:], b[2:])
            if i > 0.5 and i > best:
                best = i; bj = j
        if bj >= 0:
            used.add(bj); matched += 1
            if int(a[0]) != int(bb[bj][0]): flips += 1
    unmatched_a = len(ba) - matched
    unmatched_b = len(bb) - len(used)
    return unmatched_a + unmatched_b + flips


def draw_one(img_path, boxes, title, sub):
    im = Image.open(img_path).convert("RGB"); W, H = im.size
    d = ImageDraw.Draw(im); f = font(max(13, W // 95))
    for cls, sc, x1, y1, x2, y2 in boxes:
        col = COLORS[int(cls) % 20]; lab = LABELS[int(cls)]
        d.rectangle([x1, y1, x2, y2], outline=col, width=3)
        t = f"{lab} {sc:.2f}"; tb = d.textbbox((0,0), t, font=f)
        d.rectangle([x1, y1, x1+tb[2]-tb[0]+6, y1+tb[3]-tb[1]+6], fill=col)
        d.text((x1+3, y1+1), t, fill="white", font=f)
    # 헤더
    head_h = max(30, H // 30)
    canvas = Image.new("RGB", (W, H + head_h), "white")
    canvas.paste(im, (0, head_h))
    dd = ImageDraw.Draw(canvas); hf = font(max(16, W // 70))
    dd.text((6, 4), f"{title}  ({len(boxes)} boxes)  {sub}", fill="black", font=hf)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    images = sorted(str(p) for p in IMG_DIR.iterdir() if p.suffix.lower() == ".png")
    if args.limit:
        images = images[:args.limit]
    print(f"이미지 {len(images)}장 추론 시작", flush=True)

    print("[1/2] 원본 모델 추론", flush=True)
    pa = predict_all(W_BASE, images, args.score)
    print("[2/2] 파인튜닝 모델 추론", flush=True)
    pb = predict_all(W_FT, images, args.score)

    scored = []
    for p in images:
        ba = pa.get(p, []); bb = pb.get(p, [])
        scored.append((divergence(ba, bb), p, len(ba), len(bb)))
    scored.sort(reverse=True)
    top = scored[:args.topk]
    print(f"\n변화량 상위 {len(top)}장 (div, 원본수→FT수):")
    for div, p, na, nb in top[:10]:
        print(f"  div={div:2d}  {na}->{nb}  {Path(p).name[:50]}")

    if OUTV.exists():
        import shutil; shutil.rmtree(OUTV)
    OUTV.mkdir(parents=True)
    for rank, (div, p, na, nb) in enumerate(top, 1):
        left = draw_one(p, pa.get(p, []), "BEFORE (원본)", f"div={div}")
        right = draw_one(p, pb.get(p, []), "AFTER (파인튜닝)", "")
        H = max(left.height, right.height); gap = 12
        comp = Image.new("RGB", (left.width + gap + right.width, H), (40,40,40))
        comp.paste(left, (0,0)); comp.paste(right, (left.width+gap, 0))
        name = Path(p).name.replace(".png","")
        comp.save(OUTV / f"div{div:02d}_r{rank:02d}_{name}.png")
    print(f"\n완료: {len(top)}장 → {OUTV}")


if __name__ == "__main__":
    main()

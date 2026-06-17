#!/usr/bin/env python
"""검토용 시각화: 일괄 승격된 예측에 박스+라벨을 그려 폴더로 저장.
  - suspect/   : 박스 0~1개(붕괴 의심) 전부
  - random100/ : 다박스 예측 중 랜덤 100장
파일명에 박스수를 prefix로 붙여 정렬/우선순위 확인 쉽게.
"""
import sqlite3, json, random, os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMG_ROOT = ROOT / "outputs" / "images"
OUTV = ROOT / "outputs" / "review_viz"
DB = Path.home() / ".local/share/label-studio/label_studio.sqlite3"
P = 3
SEED = 42

COLORS = ["#e6194B","#3cb44b","#4363d8","#f58231","#911eb4","#42d4f4","#f032e6",
          "#bfef45","#fabed4","#469990","#dcbeff","#9A6324","#808000","#800000",
          "#000075","#a9a9a9","#ffd8b1","#aaffc3","#e6beff","#fffac8"]
LABELS = ["paragraph_title","image","text","number","abstract","content","figure_title",
          "formula","table","reference","doc_title","footnote","header","algorithm",
          "footer","seal","chart","formula_number","aside_text","reference_content"]
CMAP = {n: COLORS[i % len(COLORS)] for i, n in enumerate(LABELS)}


def get_font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              str(ROOT.parent / "xinote/OCR_VL23/fonts/NanumGothicBold.ttf")]:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def url_rel(url):
    import urllib.parse
    after = url.split(":8081/", 1)[1] if ":8081/" in url else url.split("?d=", 1)[-1]
    return urllib.parse.unquote(after)


def draw(img_path, regions, out_path):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    fsz = max(14, W // 90)
    font = get_font(fsz)
    for r in regions:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]; label = v["rectanglelabels"][0]
        col = CMAP.get(label, "#ff0000")
        x = v["x"]/100*W; y = v["y"]/100*H; w = v["width"]/100*W; h = v["height"]/100*H
        d.rectangle([x, y, x+w, y+h], outline=col, width=3)
        txt = label
        tb = d.textbbox((0,0), txt, font=font)
        tw, th = tb[2]-tb[0], tb[3]-tb[1]
        d.rectangle([x, y, x+tw+6, y+th+6], fill=col)
        d.text((x+3, y+1), txt, fill="white", font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def main():
    con = sqlite3.connect(str(DB)); cur = con.cursor(); cur.execute("PRAGMA wal_checkpoint(FULL)")
    # 승격된(=bulk_created=1) annotation = 사람이 수정 안 한 예측 승격분
    rows = cur.execute("""select t.id, t.data, c.result, c.result_count, c.bulk_created
                          from task_completion c join task t on c.task_id=t.id
                          where t.project_id=? """, (P,)).fetchall()
    con.close()
    suspect, normal = [], []
    for tid, data_s, res, rc, bulk in rows:
        if not bulk:   # 사람이 직접 수정/검토한 194장은 제외
            continue
        data = json.loads(data_s); rel = url_rel(data["image"])
        item = {"tid": tid, "rel": rel, "result": json.loads(res) if res else [],
                "n": rc, "pdf": data.get("pdf"), "page": data.get("page")}
        (suspect if rc <= 1 else normal).append(item)

    random.Random(SEED).shuffle(normal)
    sample = normal[:100]
    print(f"suspect(0~1박스) {len(suspect)}장, random100 {len(sample)}장 시각화")

    if OUTV.exists():
        import shutil; shutil.rmtree(OUTV)
    done = 0
    for tag, items in [("suspect", suspect), ("random100", sample)]:
        for it in items:
            src = IMG_ROOT / it["rel"]
            if not src.is_file():
                continue
            safe = it["rel"].replace("/", "__")
            out = OUTV / tag / f"n{it['n']:02d}_{safe}"
            try:
                draw(src, it["result"], out)
                done += 1
            except Exception as e:
                print("  ! 실패", it["rel"], e)
    print(f"완료: {done}장 → {OUTV}")
    print(f"  {OUTV/'suspect'}  (붕괴 의심, 우선 검토)")
    print(f"  {OUTV/'random100'}  (정상 예측 랜덤검수)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""PaddleX COCO 학습 데이터셋 빌드.
  dataset/layout_lecture/
    images/<flat>.png                (심볼릭 링크)
    annotations/instance_train.json  (suspect 제외, val 제외 전부)
    annotations/instance_val.json    (baseline과 동일한 39장 고정)
val = outputs/benchmark/gt_val.json (사람검토 GT, baseline 비교용 고정)
train = LS project3 annotation 중 (val 제외) and not(suspect: bulk_created & result_count<=1)
"""
import sqlite3, json, os, urllib.parse, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_ROOT = ROOT / "outputs" / "images"
BENCH = ROOT / "outputs" / "benchmark"
DS = ROOT / "dataset" / "layout_lecture"
DB = Path.home() / ".local/share/label-studio/label_studio.sqlite3"
P = 3

LABELS = ["paragraph_title","image","text","number","abstract","content","figure_title",
          "formula","table","reference","doc_title","footnote","header","algorithm",
          "footer","seal","chart","formula_number","aside_text","reference_content"]
NAME2ID = {n: i for i, n in enumerate(LABELS)}
CATS = [{"id": i, "name": n, "supercategory": "layout"} for i, n in enumerate(LABELS)]


def url_rel(url):
    after = url.split(":8081/", 1)[1] if ":8081/" in url else url.split("?d=", 1)[-1]
    return urllib.parse.unquote(after)


def flat(rel): return rel.replace("/", "__")


def regions_to_anns(regions, W, H, img_id, start_id):
    anns = []; aid = start_id
    for r in regions:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]; label = v["rectanglelabels"][0]
        if label not in NAME2ID:
            continue
        x = v["x"]/100*W; y = v["y"]/100*H; w = v["width"]/100*W; h = v["height"]/100*H
        if w <= 1 or h <= 1:
            continue
        anns.append({"id": aid, "image_id": img_id, "category_id": NAME2ID[label],
                     "bbox": [round(x,2), round(y,2), round(w,2), round(h,2)],
                     "area": round(w*h,2), "iscrowd": 0})
        aid += 1
    return anns, aid


def main():
    if DS.exists():
        shutil.rmtree(DS)
    (DS / "images").mkdir(parents=True)
    (DS / "annotations").mkdir(parents=True)

    # 고정 val (baseline과 동일)
    val_src = json.load(open(BENCH / "gt_val.json"))
    val_rels = {im["file_name"] for im in val_src["images"]}
    print(f"val(고정): {len(val_rels)}장")

    con = sqlite3.connect(str(DB)); cur = con.cursor(); cur.execute("PRAGMA wal_checkpoint(FULL)")
    rows = cur.execute("""select t.id, t.data, c.result, c.result_count, c.bulk_created
                          from task_completion c join task t on c.task_id=t.id
                          where t.project_id=? and c.was_cancelled=0 order by t.id""", (P,)).fetchall()
    con.close()

    linked = set()
    def link(rel):
        src = IMG_ROOT / rel
        if not src.is_file():
            return False
        dst = DS / "images" / flat(rel)
        if rel not in linked:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src.resolve(), dst)
            linked.add(rel)
        return True

    # ---- train ----
    train_imgs, train_anns = [], []
    aid = 1; n_suspect = 0; n_miss = 0
    seen = set()
    for tid, data_s, res, rc, bulk in rows:
        if tid in seen:
            continue
        seen.add(tid)
        data = json.loads(data_s); rel = url_rel(data["image"])
        if rel in val_rels:
            continue                      # val 로 따로
        if bulk and (rc is not None and rc <= 1):
            n_suspect += 1; continue       # suspect 제외
        if not link(rel):
            n_miss += 1; continue
        regions = json.loads(res) if res else []
        # 치수
        W = H = None
        for r in regions:
            if r.get("type") == "rectanglelabels":
                W, H = r.get("original_width"), r.get("original_height"); break
        if W is None:
            from PIL import Image
            with Image.open(IMG_ROOT / rel) as im: W, H = im.size
        img_id = len(train_imgs) + 1
        train_imgs.append({"id": img_id, "file_name": flat(rel), "width": W, "height": H})
        a, aid = regions_to_anns(regions, W, H, img_id, aid)
        train_anns.append(a)
    train_anns = [x for sub in train_anns for x in sub]

    # ---- val (gt_val.json 그대로, file_name/link 만 조정) ----
    val_imgs, val_anns = [], []
    id_map = {}
    for im in val_src["images"]:
        rel = im["file_name"]
        if not link(rel):
            continue
        nid = len(val_imgs) + 1
        id_map[im["id"]] = nid
        val_imgs.append({"id": nid, "file_name": flat(rel),
                         "width": im["width"], "height": im["height"]})
    vaid = 1
    for a in val_src["annotations"]:
        if a["image_id"] not in id_map:
            continue
        val_anns.append({"id": vaid, "image_id": id_map[a["image_id"]],
                         "category_id": a["category_id"], "bbox": a["bbox"],
                         "area": a["area"], "iscrowd": 0})
        vaid += 1

    json.dump({"images": train_imgs, "annotations": train_anns, "categories": CATS},
              open(DS / "annotations" / "instance_train.json", "w"), ensure_ascii=False)
    json.dump({"images": val_imgs, "annotations": val_anns, "categories": CATS},
              open(DS / "annotations" / "instance_val.json", "w"), ensure_ascii=False)

    print(f"train: {len(train_imgs)}장 / {len(train_anns)}박스  (suspect 제외 {n_suspect}, 이미지없음 {n_miss})")
    print(f"val  : {len(val_imgs)}장 / {len(val_anns)}박스")
    print(f"이미지 링크: {len(linked)}개")
    print(f"데이터셋: {DS}")


if __name__ == "__main__":
    main()

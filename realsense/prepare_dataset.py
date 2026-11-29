#評価用と学習用の写真を分ける
#ラベル変更の際はyamlファイルを編集
#
# CVATで楕円(ellipse)アノテーションしたデータを YOLO-OBB 形式に変換して train/val に分ける。
# CVATの「YOLO 1.1」書き出しは楕円を捨てて空のtxtになるので、
# 「CVAT for images 1.1」で書き出した annotations.xml を src_dir の1つ上に置くこと:
#   dataset/anotations/ファントム_皮膚状/annotations.xml
#
# 楕円 (cx, cy, rx, ry, 回転) は、それにぴったり外接する回転長方形(OBB)の4隅として保存する。
# 推論時はOBBに内接する楕円を描けば元の楕円に戻る。
import os
import math
import shutil
import random
import xml.etree.ElementTree as ET

# このファイルがあるフォルダからの相対パス
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
anno_dir = os.path.join(BASE_DIR, "dataset", "anotations", "ファントム_皮膚状")
src_dir = os.path.join(BASE_DIR, "dataset", "images")  # 画像(jpg)の場所（直下の101枚）
xml_path = os.path.join(anno_dir, "annotations.xml")  # CVAT for images 1.1 の書き出し
dst_dir = os.path.join(BASE_DIR, "dataset")

# dataset.yaml の names と同じ順番にする
CLASS_NAMES = ["ファントム"]


def corners(cx, cy, hw, hh, deg):
    """中心(cx,cy)、半幅hw、半高hh、回転deg(画像座標で時計回り)の長方形の4隅"""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    pts = []
    for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x, y = sx * hw, sy * hh
        pts.append((cx + x * c - y * s, cy + x * s + y * c))
    return pts


def load_cvat_xml(path):
    """{画像ファイル名: [OBB行, ...]} を返す"""
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} がありません。\n"
            "CVATで「Export dataset」→「CVAT for images 1.1」で書き出し、"
            "中の annotations.xml をここに置いてください。")
    root = ET.parse(path).getroot()
    labels = {}
    n_shapes = 0
    for img in root.iter("image"):
        name = os.path.basename(img.get("name"))
        W, H = float(img.get("width")), float(img.get("height"))
        lines = []
        for sh in img:
            label = sh.get("label")
            if label not in CLASS_NAMES:
                continue
            rot = float(sh.get("rotation", 0))
            if sh.tag == "ellipse":
                cx, cy = float(sh.get("cx")), float(sh.get("cy"))
                pts = corners(cx, cy, float(sh.get("rx")), float(sh.get("ry")), rot)
            elif sh.tag == "box":
                xtl, ytl = float(sh.get("xtl")), float(sh.get("ytl"))
                xbr, ybr = float(sh.get("xbr")), float(sh.get("ybr"))
                pts = corners((xtl + xbr) / 2, (ytl + ybr) / 2,
                              (xbr - xtl) / 2, (ybr - ytl) / 2, rot)
            else:
                continue
            coords = " ".join(f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}"
                              for x, y in pts)
            lines.append(f"{CLASS_NAMES.index(label)} {coords}")
            n_shapes += 1
        labels[name] = lines
    print(f"XML読み込み: 画像 {len(labels)} 枚 / 楕円・矩形 {n_shapes} 個")
    return labels


labels = load_cvat_xml(xml_path)

# 前回分が残ると train/val が重複するので、毎回空にしてから作り直す
for split in ["train", "val"]:
    for kind in ["images", "labels"]:
        d = f"{dst_dir}/{kind}/{split}"
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

# 画像一覧取得（seed固定で毎回同じ分割になる）
images = sorted(f for f in os.listdir(src_dir) if f.endswith(".jpg"))
missing = [f for f in images if f not in labels]
if missing:
    print(f"注意: XMLに無い画像 {len(missing)} 枚（ラベル無し＝背景として扱う） 例: {missing[:3]}")
random.seed(0)
random.shuffle(images)

# 8:2でtrain/val分割
split_idx = int(len(images) * 0.8)
train_images = images[:split_idx]
val_images = images[split_idx:]

for split, imgs in [("train", train_images), ("val", val_images)]:
    for img in imgs:
        name = os.path.splitext(img)[0]
        shutil.copy(f"{src_dir}/{img}", f"{dst_dir}/images/{split}/{img}")
        with open(f"{dst_dir}/labels/{split}/{name}.txt", "w") as f:
            f.write("\n".join(labels.get(img, [])))

# 古いラベルキャッシュがあると反映されないことがあるので消す
for split in ["train", "val"]:
    cache = f"{dst_dir}/labels/{split}.cache"
    if os.path.exists(cache):
        os.remove(cache)

print(f"完了！ 元画像 {len(images)} 枚 → train {len(train_images)} / val {len(val_images)}")

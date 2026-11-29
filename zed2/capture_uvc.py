#写真の保存をimagesの中にする（ZED SDKなし版：ZED2をUSBカメラとして使う）
# NVIDIA GPUがないPC用。歪み補正なしの左カメラ画像を保存する
import cv2
import os
import sys

import glob
import re

# カメラ番号（0は内蔵カメラ、1がZED2）
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 1

# 保存フォルダ作成
save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "images")
os.makedirs(save_dir, exist_ok=True)

# 既存のファイルから最大のインデックスを取得
existing_files = glob.glob(os.path.join(save_dir, "img_*.jpg"))
if existing_files:
    indices = [int(re.search(r'img_(\d+)\.jpg', f).group(1)) for f in existing_files if re.search(r'img_(\d+)\.jpg', f)]
    i = max(indices) + 1 if indices else 0
else:
    i = 0

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
# HD720の左右並び画像（2560x720）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise RuntimeError("ZED2を開けませんでした")

print("sキー: 撮影保存 / qキー: 終了")

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    # 左右並びの左半分が左カメラ
    color = frame[:, :frame.shape[1] // 2]
    cv2.imshow("capture", color)

    key = cv2.waitKey(1)
    if key == ord('s'):
        path = f"{save_dir}/img_{i:04d}.jpg"
        cv2.imwrite(path, color)
        print(f"保存: {path}")
        i += 1
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

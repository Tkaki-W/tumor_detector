#写真の保存をimagesの中にする
import pyrealsense2 as rs
import cv2
import numpy as np
import os

import glob
import re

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

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(config)

# カラー画像を出しているセンサー（機種によっては深度と同じセンサー）
sensor = next(s for s in profile.get_device().query_sensors()
              if any(p.stream_type() == rs.stream.color for p in s.get_stream_profiles()))

sensor.set_option(rs.option.enable_auto_exposure, 1)
auto = True
exp_max = int(sensor.get_option_range(rs.option.exposure).max)

def set_clipped(option, value):
    # 設定できる範囲に収めてから設定する（メタデータの値は範囲外のことがある）
    r = sensor.get_option_range(option)
    value = int(min(max(value, r.min), r.max))
    sensor.set_option(option, value)
    return value

def on_exposure(value):
    sensor.set_option(rs.option.exposure, max(value, 1))

print("sキー: 撮影保存 / aキー: 自動露光と手動露光の切り替え / qキー: 終了")

while True:
    frames = pipeline.wait_for_frames()
    color = np.asanyarray(frames.get_color_frame().get_data())

    # 表示用（保存する画像には文字を入れない）
    view = color.copy()
    label = "AUTO EXPOSURE" if auto else "MANUAL EXPOSURE"
    cv2.putText(view, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imshow("capture", view)

    key = cv2.waitKey(1)
    if key == ord('s'):
        path = f"{save_dir}/img_{i:04d}.jpg"
        # cv2.imwriteは日本語を含むパスに保存できないので、エンコードしてから書き込む
        ok, buf = cv2.imencode(".jpg", color)
        if ok:
            buf.tofile(path)
            print(f"保存: {path}")
            i += 1
        else:
            print(f"保存失敗: {path}")
    elif key == ord('a'):
        auto = not auto
        sensor.set_option(rs.option.enable_auto_exposure, 1 if auto else 0)
        # スライダーは手動のときだけ出す（ウィンドウを作り直して付け外しする）
        cv2.destroyWindow("capture")
        cv2.namedWindow("capture")
        if not auto:
            # 自動で決まっていた露光とゲインを引き継ぐ（いきなり真っ暗にならないように）
            # D405 は get_option では自動中の値が取れないので、フレームのメタデータから読む
            f = frames.get_color_frame()
            md = rs.frame_metadata_value
            current = int(sensor.get_option(rs.option.exposure))
            if f.supports_frame_metadata(md.actual_exposure):
                current = int(f.get_frame_metadata(md.actual_exposure))
            if f.supports_frame_metadata(md.gain_level):
                set_clipped(rs.option.gain, f.get_frame_metadata(md.gain_level))
            current = set_clipped(rs.option.exposure, current)
            print(f"手動露光: exposure={current}, gain={int(sensor.get_option(rs.option.gain))}")
            cv2.createTrackbar("exposure", "capture", current, min(exp_max, max(current * 3, 100)), on_exposure)
    elif key == ord('q'):
        break

pipeline.stop()
cv2.destroyAllWindows()

import pyzed.sl as sl
import os
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- 設定 ---
# このファイルがあるフォルダからの相対パス
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "runs", "detect", "train-8", "weights", "best.pt")
model = YOLO(MODEL_PATH)

# ZED2初期化
# 3D表示は形を細かく見たいので HD2K（2208x1242, 最大15fps）。画角はHD720と同じなので検出精度は落ちない
zed = sl.Camera()
init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD2K
init_params.camera_fps = 15
# NEURAL系は模様のない面を滑らかに補完してしまい、5mmの腫瘍が1mm以下に潰れる
# ULTRAは陰影をそのまま使うので形が残る（SDK5.5では非推奨の警告が出るが動く）
init_params.depth_mode = sl.DEPTH_MODE.ULTRA
# ULTRAは初期値だと0.5mより手前を捨てるので、ファントム(約0.49m)が消えないように下げる
init_params.depth_minimum_distance = 0.2
init_params.coordinate_units = sl.UNIT.METER
# RealSenseと同じ座標系（X:右, Y:下, Z:前）
init_params.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
    raise RuntimeError("ZED2を開けませんでした")

# 露出（0〜100）。実行中に '-' で暗く、'=' で明るくできる
exposure = 50
zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, exposure)

# ZEDの深度は最初から左カメラ画像に合っているので、alignは不要
intrinsics = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
img_w = intrinsics.image_size.width
img_h = intrinsics.image_size.height
runtime_params = sl.RuntimeParameters()
image_zed = sl.Mat()
depth_zed = sl.Mat()

# ピクセル座標から3D空間座標(x, y, z)に変換（rs2_deproject_pixel_to_pointの代わり）
# ZEDの画像は歪み補正済みなのでピンホールモデルそのまま
def deproject_pixel_to_point(intrinsics, pixel, d):
    px, py = pixel
    return [(px - intrinsics.cx) / intrinsics.fx * d, (py - intrinsics.cy) / intrinsics.fy * d, d]

def fit_base_plane(depth_image, box):
    """
    腫瘍のまわり（パッド上面）に平面をフィッティングし、高さの基準面を返す
    中心から 0.6〜1.1×枠幅 のリングを使う。机まで届かず、腫瘍の裾にもかからない範囲
    """
    x1, y1, x2, y2 = box
    bw = x2 - x1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = depth_image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - cx, yy - cy)
    ring = (r >= 0.6 * bw) & (r <= 1.1 * bw) & np.isfinite(depth_image) & (depth_image > 0)
    if ring.sum() < 10:
        return None
    # depth = a*u + b*v + c
    A = np.c_[xx[ring], yy[ring], np.ones(ring.sum())]
    coef, *_ = np.linalg.lstsq(A, depth_image[ring], rcond=None)
    return coef

def show_3d_tumor(depth_roi, intrinsics, x_offset, y_offset, plane):
    """
    指定された範囲の深度データを3Dプロットする
    高さはパッド上面の基準面からの距離（カメラが傾いていても傾き分は除かれる）
    """
    h, w = depth_roi.shape
    # 腫瘍が小さいので間引かない
    step = 1
    a, b, c = plane

    # 3D座標リスト
    xs, ys, heights = [], [], []

    for v in range(0, h, step):
        for u in range(0, w, step):
            d = depth_roi[v, u]
            # ZEDの無効値(NaN/inf)を除外
            if np.isfinite(d) and d > 0:
                # 3D座標に変換
                pt = deproject_pixel_to_point(intrinsics, [u + x_offset, v + y_offset], d)
                xs.append(pt[0] * 1000) # mm
                ys.append(pt[1] * 1000) # mm
                base = a * (u + x_offset) + b * (v + y_offset) + c
                heights.append((base - d) * 1000) # 基準面より手前ほど高い (mm)

    if not heights: return

    print(f"腫瘍の高さ（基準面から最大）: {max(heights):.1f} mm")

    # グラフ作成
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    sc = ax.scatter(xs, ys, heights, c=heights, cmap='jet', s=2)
    plt.colorbar(sc, label='Height (mm)')

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Height (mm)')
    ax.set_title('Tumor 3D Surface')

    # 視点設定
    ax.view_init(elev=30, azim=45)
    plt.show()

print("3D可視化モード: 開始")
print("'s'キー: 検出中の腫瘍を3D表示")
print("'-'/'='キー: 暗く/明るく")
print("'q'キー: 終了")

try:
    while True:
        if zed.grab(runtime_params) > sl.ERROR_CODE.SUCCESS:
            continue
        zed.retrieve_image(image_zed, sl.VIEW.LEFT)
        zed.retrieve_measure(depth_zed, sl.MEASURE.DEPTH)

        color_image = cv2.cvtColor(image_zed.get_data(), cv2.COLOR_BGRA2BGR)
        depth_image = depth_zed.get_data()

        # 学習は imgsz=640（HD720を半分に縮小）なので、腫瘍が学習時に近い大きさで写る 960 で検出する
        # 1920 だと腫瘍が大きく写りすぎて信頼度が落ちる（アーム環境で 1920:0.06 / 960:0.75）
        results = model(color_image, imgsz=960, verbose=False)

        current_box = None
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                current_box = (x1, y1, x2, y2)
                cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(color_image, "Ready to Scan (Press 's')", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("3D Visualization Waiter", color_image)

        key = cv2.waitKey(1)
        if key == ord('s') and current_box:
            x1, y1, x2, y2 = current_box
            # 枠を少し広めに取得
            margin = 20
            rx1 = max(0, x1 - margin)
            ry1 = max(0, y1 - margin)
            rx2 = min(img_w, x2 + margin)
            ry2 = min(img_h, y2 + margin)

            # 深度ROIを取得
            depth_roi = depth_image[ry1:ry2, rx1:rx2]
            # ZEDの深度は最初からメートル単位(float32)なので単位変換は不要
            depth_roi_meters = depth_roi.astype(float)

            plane = fit_base_plane(depth_image.astype(float), current_box)
            if plane is None:
                print("腫瘍のまわりの深度が取れず、基準面を作れませんでした")
                continue

            print("3Dモデル生成中...")
            show_3d_tumor(depth_roi_meters, intrinsics, rx1, ry1, plane)

        elif key == ord('-'):
            exposure = max(0, exposure - 5)
            zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, exposure)
            print(f"露出: {exposure}")

        elif key == ord('='):
            exposure = min(100, exposure + 5)
            zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, exposure)
            print(f"露出: {exposure}")

        elif key == ord('q'):
            break

finally:
    zed.close()
    cv2.destroyAllWindows()

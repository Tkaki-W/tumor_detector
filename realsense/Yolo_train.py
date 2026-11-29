#YOLOの学習を行う
# 楕円アノテーションを回転長方形(OBB)として学習するので、OBB用モデルを使う
import os
from ultralytics import YOLO

if __name__ == '__main__':
    # このファイルがあるフォルダからの相対パス（学習結果は runs/obb/phantom_skin に保存）
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model = YOLO('yolov8n-obb.pt')  # 初回は自動でダウンロードされる
    model.train(data=os.path.join(BASE_DIR, 'dataset.yaml'), epochs=100, imgsz=640,
                project=os.path.join(BASE_DIR, 'runs', 'obb'), name='phantom_skin', exist_ok=True,
                # --- データ拡張（学習中に画像ごとにランダムにかかる。ラベルも自動で追従） ---
                hsv_v=0.6,     # 露光（明るさ）±60%
                degrees=15,    # 回転。OBBなので回しても枠が緩くならない
                scale=0.3,     # 撮影距離のばらつき
                fliplr=0.5,    # 左右反転
                flipud=0.0)    # 上下反転。カメラが斜め(44°)なので無し。真上から撮るなら 0.5

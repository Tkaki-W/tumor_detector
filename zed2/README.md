# Tumor Detector

**YOLOv8 × ZED2 による腫瘍ファントムの検出と Z 座標測距**

自動触診ロボットのアーム制御に向けて、深度カメラ（ZED2）の映像から YOLO で腫瘍ファントムを検出し、
**カメラから鉛直下向きの距離（Z 座標）** をリアルタイムに測定します。

<!-- 実際の計測画面（Phantom / dx, dy / Z(vert) が表示されている画像）を docs/demo.png に置いてください -->
<p align="center">
<img width="200" alt="画像1" src="https://github.com/user-attachments/assets/149e3d77-2d8d-412a-9b50-9912cce00f82" />
</p>

<p align ="center">
<img width="200" alt="スクリーンショット 2026-10-03 115924" src="https://github.com/user-attachments/assets/0e04b21c-14fe-41f3-940a-268b3b386389" />
</p>

---

## 処理の流れ

```mermaid
flowchart LR
    A["capture.py<br>撮影"] --> B["CVAT<br>アノテーション"]
    B --> C["prepare_dataset.py<br>train/val 8:2 分割"]
    C --> D["Yolo_train.py<br>学習"]
    D --> E[("best.pt")]
    E --> F["eval.py<br>検出 + Z 測距"]
```



---

## 1. 学習

| 項目 | 設定 |
| --- | --- |
| モデル | YOLOv8n（COCO 事前学習済み） |
| データ | 自分で撮影した 200 枚（学習 160 / 評価 40）、1 クラス（ファントム） |
| 学習 | 100 epoch / 画像サイズ 640 / バッチ 16 |

```python
model = YOLO('yolov8n.pt')
model.train(data='dataset.yaml', epochs=100, imgsz=640)
```

**結果**（`runs/detect/train-8`、最終 epoch）

| Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :---: | :---: | :---: |
| 0.952 | 0.997 | **0.993** | 0.617 |

<p align="center">
  <img src="runs/detect/train-8/results.png" width="600" alt="学習曲線">
</p>

---

## 2. Z 座標の測定（`eval.py`）

カメラは斜め下向きに設置しているため、カメラ方向の深さをそのまま使うのではなく、角度を考慮して鉛直方向の距離に変換します。

<!-- スライドの測距図（θ, D, dy の関係）を docs/ranging.png に置いてください -->
<p align="center">
  <img width="400" alt="image" src="https://github.com/user-attachments/assets/c5356e33-1d4c-4334-a8a0-e1a73c4d3817" />

</p>

| 記号 | 意味 |
| --- | --- |
| θ | カメラ方向と鉛直方向のなす角（`CAMERA_ANGLE_DEG`） |
| D | カメラ方向の距離（深さ） |
| dy | 画像中心からファントムまでの縦方向のズレ |

$$
Z = D \cos\theta + dy \sin\theta
$$

1. **深度の取得**：ZED の深度は左カメラ画像に最初から位置合わせ済み。bbox 中心周辺 5×5 ピクセルの有効深度（NaN/inf を除く）を平均（ノイズ・欠損対策）
2. **カメラ座標へ変換**：左カメラの内部パラメータ（fx, fy, cx, cy）を使ったピンホールモデルで D と dy を実寸で取得
3. **Z を計算**：上式で鉛直方向の距離に変換して表示

> dx, dy は Z を求めるための画像中心からのズレで、ロボット座標系での X, Y はまだ取得できていません。

### 精度

（RealSense 版の結果）Z 約 40〜50 cm の範囲で 5 箇所を測定し、**θ を正確に合わせれば ±5 mm 以下** で測距できることを確認しました。ZED2 版は未測定です。

---

## 動作環境

- Stereolabs ZED2（左カメラ画像 / 深度とも HD720 = 1280×720, 30fps、深度モード NEURAL_PLUS）
- ZED SDK 5.5（CUDA 対応 GPU 必須）
- Python + `ultralytics`, `pyzed`, `opencv-python`, `numpy`
- ZED2 は画角が広く（横 約100°）ファントムが小さく写るため、YOLO の推論は `imgsz=1280` で行う
- `visualize_3d.py` だけは HD2K（2208×1242, 15fps）・深度モード ULTRA（`depth_minimum_distance = 0.2`）・YOLO は `imgsz=960`（学習時の写り方に近づけるため。1920 だと腫瘍が大きく写りすぎて検出できない）。NEURAL 系は模様のないファントム表面を平滑化し、高さ 5 mm の腫瘍が 1 mm 以下に潰れるため。高さは腫瘍まわりのパッド上面に平面フィッティングした面を基準にする

```bash
pip install ultralytics opencv-python numpy
python "C:\Program Files (x86)\ZED SDK\get_python_api.py"   # pyzed のインストール
python eval.py   # q キーで終了
```

> パスはスクリプトのあるフォルダからの相対パスなので、どこから実行しても動きます。`CAMERA_ANGLE_DEG` は環境に合わせて書き換えてください。

## 今後

AR マーカーでロボットとカメラの座標系を統一し、X, Y 座標も取得してロボットアームと連動させる予定です。

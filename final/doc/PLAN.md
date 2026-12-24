# Final 開發與驗收計畫

正式規格依課程投影片《Final_Project》頁 2–9。DEMO 為 2026/12/21 12:00，12/28 視情況加開。每組最多三次，取最高分。個人及小組報告均於 2026/12/31 23:59 截止，以 I 學園上傳時間為準。

## 驗收項目

| 項目 | 規格與做法 |
|---|---|
| 道路辨識 | 20%。超出車道、明顯壓線、推車或從場外拿回，每次扣 1 分且無上限。先低速確認循線與路口，再測速度。 |
| 路牌 | 30%。藍區放真假路牌，誤認與漏辨真牌各涉及 5 分。分開記錄種類與真偽。《路標.docx》提供四種真牌及四張干擾圖卡樣本。仍需用現場資料驗證泛化。 |
| 路障 | 30%。固定角錐及起跑後放入的角錐各 15 分。考題示意圖為左轉，實車依角錐前的車道走向左轉或右轉。紅區道路封閉須停止。 |
| 速度 | 20%。投影片列第 1 名 10 分、第 2 名 9.5 分，依此類推。未跑完全程無速度分數。 |
| 繳交 | 投影片列 DEMO 最高 90%，小組報告、個人報告與程式合計 10%。程式包為 `Final_組別.zip`，個人報告為 `Final_學號_姓名.pdf`。 |

## 資料與模型

採集記錄路況、路牌類別、真偽、角錐放置方式、區域、場次、站點及選填目標點。既有舊格式仍能打包，舊的假路障標籤須人工複核。整包匯入後按影像內容分組，以固定種子洗牌切分訓練和驗證集。連拍相似畫面可能跨集，請另留一趟獨立測試。

基準使用 ResNet-18、YOLOv4、YOLO11。可比較 MobileNetV2 的障礙分類與 YOLOX-Nano 的路牌／角錐偵測。投影片允許其他模型在報告證明改善行車後額外加分，最高 10 分。比較同一路線的完成率、誤觸發、漏辨、壓線、時間及 JetBot 推論延遲。[MobileNetV2 論文](https://arxiv.org/abs/1801.04381) · [權重](https://download.pytorch.org/models/mobilenet_v2-b0353104.pth) · [YOLOX 論文](https://arxiv.org/abs/2107.08430) · [官方模型](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime)

## 程式入口

| 工作 | 入口 |
|---|---|
| 採集、目標點與 ZIP | [Capture.ipynb](../Capture.ipynb) → [capture.py](../capture.py) |
| YOLO 標註 | [Annotate.ipynb](../Annotate.ipynb) → [annotation.py](../annotation.py) |
| 訓練與 ONNX 匯出 | [Training.ipynb](../Training.ipynb) → [train.py](../train.py)，類別 ID 定義在 [classes.py](../classes.py) |
| 畫地圖、規劃路線與站點定位 | [editor.py](../editor.py)、[mission.py](../mission.py)、[station.py](../station.py)。僅供舊版模擬，賽道模式不需站點標記 |
| 模型循線、角錐減速與停止牌終點 | [Inference.ipynb](../Inference.ipynb) → [drive.py](../drive.py)，共用 Project 7 的相機、馬達與心跳逾時保護 |
| JetBot 部署 | [deploy.py](../deploy.py) 建置支援類別子集的偵測引擎，[prepare.py](../prepare.py) 驗證私有模型並準備車端引擎。CoordConv 使用 [共用循線部署模組](../../project7/team/road_following/deploy.py) |
| 感知與循線模組 | [team/](../team/) 提供 CoordConv 推論與角錐位置判斷。賽道模式只用白線檢查安全區，平交道由 YOLO 辨識 |

## 驗證狀態

- 車端每次只執行一顆偵測引擎。部署時讀取 ONNX 的有序類別，映射到共用的八類規則。舊五類及舊八類原地相容，新模型可使用同一規格的任意非空類別子集。五類權重缺少真假牌、未知牌和車輛分類。
- 已用 ONNX Runtime 驗證五類模型的推論與解碼，也有回歸測試覆蓋近距離角錐煞停和無效循線預測停車。
- CoordConv 需部署包的原始權重、manifest、校驗照片及目標 JetBot 產出的 TensorRT 權重。仍待驗證實車轉換、循線、綠區左右轉、紅區停車和圖卡誤觸發。

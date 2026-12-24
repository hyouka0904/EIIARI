# Final 智慧貨車

## 今天採集與 Colab 循線訓練

1. 將完整專案同步到 JetBot，重啟 Kernel，開啟 [Capture.ipynb](Capture.ipynb)。先架空輪子測試方向、放鍵停車和停止按鈕，再以低速確認直行。依隊友 v4.3 設定，左右輪配平起始值為 +0.02。若直行偏右就減小，偏左就增大。把實測值也填入 Inference。循線採用隊友的轉向增益與偏置，前進出力預設仍為 0.15。
2. 固定相機高度及角度，確認 640×480 畫面清晰。先試存 3 張並下載一個場次，檢查原圖和旁邊的 JSON。定格會停車，等新影格約 0.35 秒。循線保留「循線照片必填目標點」，在距頂部約 80% 高的位置點左右車道線的中點。看不清路徑時可取消必填，只收偵測資料。不要把路牌當作目標。
3. 每趟換場次名稱。各拍直線、左右彎、進出彎、偏左偏右回正、不同光線和路牌位置。分別下載各場次 ZIP，避免把同一趟連拍分到不同集合。另留一趟作測試。
4. 在 Google Drive 的「我的雲端硬碟」建立 `Final`。上傳 [lane_code.zip](lane_code.zip) 到該資料夾，將不同場次 ZIP 放入 `Final/train/` 與 `Final/val/`。開啟 [ColabLane.ipynb](ColabLane.ipynb)，選 GPU，確認預覽綠點後訓練。完成後權重 ZIP 自動備份至 `Final/`。更新訓練程式後，在專案根目錄執行 `python -m final.colab_lane` 重建程式包。
5. YOLO 偵測另需方框標註，見下方「標註與訓練」。循線綠點只用於訓練轉向。

## 建立地圖與模擬任務

在儲存庫根目錄執行 `python -m final.editor` 開啟地圖編輯器。Linux 若缺少 Tk 可安裝發行版的 Python Tk 套件。讀取站點照片另需 OpenCV，AprilTag 需要含 ArUco 的 OpenCV 版本。

1. 點空白處新增站點。可填 QR 文字、`apriltag:ID` 或地圖資料夾下的參考照片。
2. 依序點兩個站點，建立有方向的路段，並可標記藍、綠或紅區。存成 JSON 後可再次載入。
3. 按「設定取送貨」，依序選起點、取貨點和送貨點。可點地圖，也可用站點照片選取。
4. 點路線上的下一站模擬到站。使用「發現角錐」或「道路封閉」模擬事件。綠區在角錐前找合法左轉路段，紅區封閉則維持停車。分別到站後按「已取貨」和「已卸貨」。

無桌面環境時可用 `python -m final MAP.json ORDER.json`。訂單 JSON 包含 `start`、`pickup`、`dropoff` 三個站點 ID。也可在 Python 中使用 `RoadMap` 和 `Delivery`。

模擬器保留作為測試地圖、改道與取送貨狀態的工具。實車流程見下方。[開發與驗收計畫](doc/PLAN.md)

## 採集 Final 資料

在 JetBot 的 Jupyter 開啟 [Capture.ipynb](Capture.ipynb)，執行程式碼儲存格。

![資料採集介面，畫面由上到下是相機、方向鍵、拍照與下載按鈕，以及採集欄位](doc/images/capture.png)

1. 選相機並按「開啟相機」。聚焦方向鍵區後，用 WASD／方向鍵移車，也可用滑鼠按按鈕。車子直行偏斜時再微調左右輪配平。
2. 按「定格拍照」後，車子會停止出力，照片顯示在拍照按鈕下方。請點照片標目標點。僅收偵測照片時可取消必填。
3. 填「採集場次」，選路況與路牌，再按「儲存照片」。站點 ID 和賽道區選填。採集到角錐時，把路況設為「實體路障」，再選「固定」或「起跑後放置」。一般路牌真偽不清楚時可選「待確認」，干擾圖卡選「假」。

### 打包下載

1. 先按「儲存照片」。只有已儲存的照片會進 ZIP。
2. 選「下載場次」後按「打包下載」。Notebook 會將該場次的照片與逐張 JSON 紀錄打成 ZIP。要做 train／val 切分時，分別下載不同場次。若選「所有場次」，ZIP 會包含所有已儲存的照片。
3. 點「下載」連結，把 ZIP 存到操作 Jupyter 的電腦。JetBot 上的原始照片會保留，打好的 ZIP 也會留在 `final/data/`。
4. 在電腦解壓縮後，到「標註與訓練」一節用 Notebook 畫 YOLO 方框。採集 JSON 記錄路況、路牌、場次、站點和選填目標點。目標點只是一個座標，路牌和障礙物仍需標註方框。

## 標註與訓練

開啟 [Annotate.ipynb](Annotate.ipynb)，在「來源照片」填入已解壓的照片場次目錄，選 train 或 val，再按「匯入場次」。預設資料集是 `final/data/yolo`。既有 YOLO 資料集可直接填「資料集」並按「載入資料集」。

![YOLO 標註介面](doc/images/annotate.png)

1. 選類別，在圖片上點框的兩個對角。可畫多個物件。
2. 按「儲存框」。確認照片沒有任何需要框的物件時，按「存無物件」建立空白標註。
3. 按「下一張」。尚未儲存時先完成或捨棄修改。完成兩個切分後，在訓練 Notebook 選同一個資料集目錄。



採集後逐框標記。以 [classes.txt](classes.txt) 的順序配置 ID。四種有效牌是停車、行人、平交道、道路封閉。《路標.docx》中的動物、玩偶與花卉圖卡歸為 `decoy_sign`。難以確認的牌用 `unknown_sign`。角錐與車輛各自標框。無物件的照片使用空白標註檔。把不同採集場次分到訓練與驗證資料夾。

```text
dataset/
  classes.txt
  images/train/
  images/val/
  labels/train/
  labels/val/
```

在電腦或 Colab 開 [Training.ipynb](Training.ipynb)。選擇已解壓的 YOLO 資料集根目錄，選裝置和輪數。先按「檢查資料」，確認通過後按「訓練並匯出 ONNX」。訓練與驗證都要有方框標註，兩邊重複的照片會被擋下。訓練結果位於 `final/runs/<訓練名稱>/`。

![訓練介面，包含資料集、裝置、輪數、資料增強與匯出按鈕](doc/images/training.png)

也可以從儲存庫根目錄執行：

```bash
python -m final.train --dataset /path/to/dataset --check-only
python -m final.train --dataset /path/to/dataset --device 0 --epochs 30 --augment --export
```

`--augment` 會加上旋轉與隨機方向動態模糊。先前 Project 6 的資料集與指令可照原方式使用。Final 的 `--model v4` 可用 Darknet 做比較，需提供 `--darknet` 與 `--weights`。訓練輸出的 `best.onnx` 可直接在 JetBot 的推論 Notebook 載入。

## 重訓循線模型

1. 在 Capture 固定車身與相機，點選前方車道中心。勾「連拍」在儲存後半秒定格下一張，每張仍需確認儲存。「同場次沿用上次目標點」適合固定車身、只移動路牌。車身移動時關閉沿用並重新標點。
2. 將不同場次解壓至 `final/data/lane/train/`、`final/data/lane/val/`，另留獨立 `test/`。支援相鄰 JSON 的 target 或 `xy_像素X_像素Y_編號.jpg`。未標點會跳過。舊資料沒有場次時需手動分組。
3. 在電腦或 Colab 開啟 [Training.ipynb](Training.ipynb) 第二區，選 lane 根目錄，檢查資料再訓練。預設下載 ImageNet 初始權重。離線可勾隨機初始化。增強會同步旋轉、翻轉座標，改變亮度與對比，加入動態模糊，並對路旁合成紅牌或遮蔽紅色候選區前後的預測施加一致性損失。
4. 在專案根目錄執行 `python -m final.train_lane --dataset final/data/lane/test --evaluate 權重目錄`，對照新舊 CoordConv 權重。平均及 P95 誤差、合成加牌偏移均以 224×224 像素計，越低越好。安全區比例只統計能定位雙側線的照片。另用相同實車路段比較轉向抖動、偏離和碰撞次數。
5. 下載訓練 ZIP，含權重、校驗圖與指標。停止車控，將 JetBot 的 `final/runs/team_v4/lane/` 舊目錄改名備份，解壓至新的同名空目錄，確認 manifest.json 在該層。重新執行 Inference，建置本機 TensorRT。青圈為原始點，黃圈為循線點，綠線為可信邊界內縮各 18% 的區間。無可靠雙線時保留原循線及路牌停車保護。

從 repo 根目錄執行等效 CLI，輸出目錄與 ZIP 必須是新名稱。

```bash
python -m final.train_lane --dataset final/data/lane --check-only
python -m final.train_lane --dataset final/data/lane --device 0 --augment --output final/runs/lane01
python -m final.train_lane --dataset final/data/lane/test --evaluate final/runs/lane01
```

## JetBot 推論與車控

![Final 車控介面，顯示模型狀態、地圖、站點與取卸貨確認](doc/images/inference.png)

1. 將地圖 JSON 放在 `final/data/`。每個路口與站點設定不同的 QR 或 AprilTag。將綠區角錐前的合法分支設成左轉，紅區標為 `red`。
2. 開啟 [Inference.ipynb](Inference.ipynb)。Notebook 會載入本機 Final 模型。若已載入 ONNX 且引擎尚未建置，會自動轉成 TensorRT。
3. 首次部署或換模型時，按「載入模型」選 `.onnx` 或 `.onnx.gz`。Notebook 會讀取模型內的類別順序並自動建置引擎。建置成功後才啟用新模型，下次開啟會沿用。
4. 選地圖、起點、取貨點和送貨點。先架高車輪、開啟相機並確認起點標記，再勾選跑道確認並啟動。Notebook 會先暖機並以最新影格確認起點標記，通過才啟動馬達。到取送貨站後按「已取貨」和「已卸貨」。

### 感知與車控

每次只載入一顆偵測引擎。五類、八類或其他子集共用同一份 Notebook 和車控。模型提供的類別決定能觸發哪些規則，介面會列出實際類別。五類權重辨識四種路牌和角錐。八類另外可提供干擾圖卡、未知牌和車輛判定。CoordConv 提供循線目標點，未部署時由車道線估算中點。

新權重請匯出成含 `names` 的原始 YOLO11 ONNX，輸入固定為 `1×3×320×320`，輸出為 `1×(4+類別數)×2100`，不內建 NMS。類別可取 Final 八類的任意非空子集，順序由模型指定。PyTorch `.pt` 先匯出 ONNX 再載入。舊版部署在既有標準路徑的 TensorRT 引擎可直接使用。

循跡時，若達到信心門檻的路牌框底進入畫面下半部，且目標點橫座標落在框內或左右各 5% 畫面寬度的緩衝區，車子會停下。真、假及未知路牌都檢查實體位置。連續 3 次有效循跡判斷安全才恢復。這是影像位置估計，漏偵測仍可能碰撞。

站點需連續兩張不同影格確認。路口轉向途中因路牌或前車暫停時，解除後只補足剩餘轉向時間。路段定位仍有 12 秒上限，包含等待時間。循跡停車後會從低出力重新起步。

CoordConv 循跡的內輪出力下限為前進出力的 75%，最高 0.12，急彎可再降低。低速試跑時確認角錐、平交道及道路封閉的反應。一般角錐由有逾時的避障處理，近距離堵在行車走廊時會停車。綠區須確認轉向節點才執行左轉。相機、推論或瀏覽器心跳逾時會停止馬達。

# 火星小車失聯復原

從 repo 根目錄用 Python 3.6 以上執行。此版使用標準函式庫，可在既有 JetBot Linux 環境執行。

```bash
python3 -m mars_recovery
```

基地無人維護且可能廢棄。程式先用 `iw dev wlan0 link` 讀取現有 Wi-Fi 關聯狀態，可用 `--wifi-interface` 指定網卡。一般 Wi-Fi 關聯不足以確認基地身分。沒有基地入口或返航資料時，程式輸出 `link_unknown` 和 `hold`，並以代碼 2 結束。請在小車已停妥時執行。這個程式不接管馬達，執行中的 Studio 任務須由原控制端先停下。

## 重聯

如果基地已有可用且受信任的 Studio HTTPS 入口，將實際網址放入 `BASE_HEALTH_URL`，再執行：

```bash
python3 -m mars_recovery --base-health-url "$BASE_HEALTH_URL"
```

透過現有網路測試基地服務。TLS 憑證須受小車信任，服務須回傳 HTTP 200 和 `{"status":"ok"}`。成功代表小車能與指定服務往返通訊。連線失敗最多重試三次，可用 `--attempts` 調整。已知小車有 Wi-Fi AP／用戶端能力，基地的 SSID、憑證及位址尚未確認，因此程式沿用現有網路設定。

## 失聯後準備返航路徑

既有 Studio 搜尋任務可能在 `$STUDIO_HOME/maps/<session>/trajectory.csv` 留下相機里程計軌跡。只有在已確認該記錄從基地出發，且最後一筆仍對應小車當前位置和方向時，才使用 `--confirm-endpoints`：

```bash
python3 -m mars_recovery --base-health-url "$BASE_HEALTH_URL" \
  --trajectory "$TRAJECTORY" --confirm-endpoints
```

程式在基地服務無法連通時，檢查軌跡並輸出反向排列的公尺座標。座標沿用原搜尋工作階段的起點。第一筆原點可為相機初始化，其後出現里程計失敗會停止規劃。輸出 `route_prepared` 表示已準備候選路徑。連續記錄無法證明里程計沒有漂移，也無法確認現場路況。要啟用自主返航，仍需要可驗證的即時重定位、沿途通行判斷與到站證據。對話中未確認可用的基地標記、地圖或任何火星專用接收設備。

## 第一趟勘查與 2 GB 上限

新版勘查入口複用 Project 4 CSI 取像與 Studio 平面視覺里程計，需環境已有 OpenCV 和 NumPy。請先釋放 Studio／Notebook 的 CSI 相機。從 repo 根目錄執行，以下三個環境變數請填入 Studio 使用的標定檔、實測鏡頭高度（公尺）和向下俯角（度）：

```bash
python3 -m mars_recovery.survey --output /workspace/mars-surveys \
  --camera csi --calibration "$CALIBRATION" \
  --camera-height "$CAMERA_HEIGHT_M" --camera-pitch "$CAMERA_PITCH_DEG"
```

- **執行方式**　第一版在停妥時取起點照，也能記錄外部控制下的短程勘查。程式本身不下達馬達指令，無法指揮探索、停止既有車控或自動回到起點。實地操作需由操作者判斷通行和回程並控制車輛。
- **停止條件**　預設 30 秒、累積視覺里程 2 公尺、每 2 秒存一張。畫面停滯、里程計失效、達時間／路程上限或空間不足時結束採集。俯視里程計假設地面近似平面，粗糙地形的讀值不能拿來保證定位。
- **交付物**　每個 `survey-*` 目錄有 JPEG、同名 JSON（相對位置、朝向、時間及匹配品質）和 `summary.json`（停止原因）。可逐張查看候選線索。軌跡表示相機所在位置，不能當成已完整搜索的面積。
- **容量**　同一個專用 `--output` 裡所有趟次合計以 **2,000,000,000 bytes** 為上限。可透過 `--budget-bytes` 調低，程式也會查可用空間並保留寫入摘要的空間。照片與資料不會自動刪除。若 2 GB 是整顆磁碟的容量，須把程式、環境與系統檔佔用先扣除，再設定較小的採集額度。

無相機時，把標定選項換成 `--camera dummy` 可重現啟動、存檔與停止流程。假畫面無法提供可靠的地面特徵，輸出 `odometry_lost` 屬預期。指令測試可從 repo 根目錄執行 `python3 -m unittest discover -s mars_recovery`。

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

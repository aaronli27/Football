# ⚽ HKJC 足球量化與 +EV 全玩法戰情室

個人足球量化分析、HKJC 足智彩即時賠率串接、Sharp-to-Soft 銳盤對照、跨聯賽歐聯 (UCL) 預測、即時走地分析與模擬買波帳本系統（針對手機與跨裝置使用優化）。

## 核心亮點

- **每日 HKJC +EV 自動雷達（Tab 1）**：自動掃描 10 大聯賽 + 歐聯未來賽程並直連 HKJC 官方 47 彩池即時賠率，一鍵找出今日所有正期望值機會並支援一鍵模擬落注。
- **2627 官方真實 `HxG/AxG` ＋ Betfair Exchange 銳盤**：爬蟲優先寫入 `football-data.co.uk` 2627 真實 `HxG/AxG`、抽水 <1% 的 Betfair Exchange (`BFEC`/`BFE`) 賠率及紅牌紀錄，並採 8 執行緒增量同步（日常僅需數秒）。
- **三分類 1X2 ＋ 大小球 LightGBM 殘差模型 ＋ LogLoss 自動最佳化權重**：嚴格時間序列樣本外驗證、紅牌場次自動降權、10×10 Dixon-Coles + 負二項厚尾矩陣與 Power Method 去水。
- **Sharp-to-Soft 銳盤打馬會雙引擎**：支援串接 The Odds API（Pinnacle / Betfair Exchange 即時賠率）或手機端快速手動輸入銳盤比價，精準捕捉馬會延遲變盤錯價。
- **模擬買波帳本（Tab 5）**：獨立 SQLite + GitHub 分支（`sim-ledger-data`）自動備份、ESPN 比數＋**角球大細自動結算**、CLV 追蹤、最大回撤 (MDD) 與「實際 vs 模型預期資金曲線」。

## 在手機與其他裝置上使用（Streamlit Community Cloud）

1. 前往 [share.streamlit.io](https://share.streamlit.io) 登入 GitHub，選擇倉庫 `aaronli27/Football`、分支 `main`、主程式 `src/app.py` 即可一鍵部署（免費）。
2. 在 Streamlit Cloud 的 **App Settings → Secrets** 加入（選用但強烈推薦）：
   ```toml
   # 自動備份模擬買波帳本至獨立分支 sim-ledger-data（容器重啟不遺失）
   GITHUB_TOKEN = "ghp_your_token_with_repo_write_permission"
   GITHUB_REPO = "aaronli27/Football"

   # 選用：於 https://the-odds-api.com 申請免費 API Key，自動拉取 Pinnacle / Betfair 即時銳盤
   ODDS_API_KEY = "your_the_odds_api_key"
   ```
3. 部署完成後，在手機瀏覽器打開專屬網址並選擇「**加入主畫面 (Add to Home Screen)**」，即可當作獨立 App 使用；GitHub Actions 每天香港時間 15:00 自動更新最新賽果、賽程與模型。

## 本機開發指令

```bash
# 安裝相依套件
pip install -r requirements.txt

# 快速增量同步當季 2627（約 5 秒）；若需全量重建 7 季請加 --full
python src/scraper.py

# 無前視偏差回測與三分類/大小球 LightGBM 重訓
python src/backtest.py
python src/residual_ml.py

# 啟動戰情室
streamlit run src/app.py

# 執行完整自動化測試
pytest -v
```

# CLAUDE.md

## Project Overview

LottoWiz 是台灣大樂透 (Lotto 649) 智慧預測系統，使用 Streamlit 作為 Web UI。號碼範圍 1~49，每期開 6 個主號碼 + 1 個特別號。

## Tech Stack

- Python 3.12, uv (package manager)
- Streamlit (multi-page app), plotly (charts)
- pandas, numpy, scipy (data & stats)
- scikit-learn, xgboost, lightgbm, PyTorch (ML/DL)
- networkx (co-occurrence network)

## Project Structure

- `app.py` — Streamlit 首頁入口
- `pages/` — Streamlit multi-page (1~7)，檔名含 emoji 前綴
- `src/crawler.py` — 資料爬蟲，呼叫台灣彩券 API，快取到 `data/lotto649_history.csv`
- `src/utils.py` — 常數 (`NUM_COUNT=49`, `DRAW_SIZE=6`, `TICKET_PRICE=50`)、8 個獎項的
  `TIER_INFO`（組合數由組合數學精確算出）、`match_tier()`
- `src/feature_engineering.py` — 號碼層級 & 期別層級特徵，共現矩陣，ML dataset builder
- `src/statistical_analysis.py` — 7 種統計方法（保留供對照）+ 正交訊號綜合評分
- `src/ml_models.py` — 傳統 ML (6 models) + 深度學習 (MLP, LSTM, Transformer) + ensemble
- `src/backtest.py` — 走查式回測，一律附隨機基準與理論值對照
- `src/popularity.py` — 分攤規避，用真實中獎注數校準玩家選號偏好
- `src/ev.py` — 期望值計算器與報酬分佈模擬
- `src/wheeling.py` — 包牌輪盤系統 (covering design)

## 專案定位

分成兩個部分，兩者的可信度差異很大，改動時務必分清楚：

1. **隨機性實驗室**（pages 1~4）— 預測相關功能。已用 2,155 期資料驗證**完全無效**
   （卡方 p=0.861、馬可夫 z=0.08、間隔分佈符合幾何分佈、回測與隨機無異）。
   保留是為了教學價值與偏好表達，**絕不可在 UI 上暗示能提高中獎率**。
2. **期望報酬優化**（pages 6~7）— 這部分才真的有效。彩池均分制下，
   選冷門組合不會提高中獎率，但中了之後分到的錢更多。

## Key Conventions

- 所有頁面透過 `sys.path.insert` 引入 `src/` 模組
- 資料格式：CSV，欄位為 `draw_term, draw_date, num1~num6, special`
  加上 `sales_amount, total_amount`，以及 8 個獎項各自的
  `{tier}_winners / {tier}_per_prize / {tier}_pool / {tier}_carry`
  （tier ∈ jackpot, second, third, fourth, fifth, sixth, seventh, normal）
- 舊版 CSV 缺獎金欄位時 `load_cached_data()` 會補 NaN，
  用 `has_prize_data()` 判斷後提示使用者重抓
- `data/*.csv` 被 gitignore，CSV 在首次使用時由爬蟲生成
- 進度回調統一使用 `progress_callback(current, total, message)` 模式
- ML 模型對每期 49 個號碼分別預測出現機率 (binary classification per number)，
  label 為「是否為 6 個主號之一」(基準率 6/49，不含特別號)
- 深度學習模型輸入為 binary sequence (seq_len, 49)

## 容易再犯的坑（都已修過，改動時注意）

- **off-by-one**：`build_ml_dataset` / `build_sequence_dataset` 回傳的第三個值
  `X_next` 才是「下一期」的特徵。訓練資料 `X` 的最後一組對應的 label 是
  **已開出的最新一期**，拿它預測等於在預測已知答案。兩者刻意共用同一段組裝程式碼。
- **資料洩漏**：`StandardScaler` 必須在 CV fold 內 fit；CV 切分必須用
  `draw_level_splits()` 以「期」為單位，否則同一期的 49 個號碼會跨越 train/val。
- **統計方法共線**：頻率 vs 泊松 = +1.00、頻率 vs 回歸均值 = -1.00、貝氏 vs 馬可夫 = 0.77。
  新程式碼請用 `composite_score()` 的三個正交訊號，不要用 `weighted_composite_score()`。
- **AUC 顯著性**：不可用跨 fold 的 AUC 標準差估誤差（TimeSeriesSplit 的訓練集嵌套、
  高度相關，會把 AUC=0.5038 誤判成 z=9.4）。用 `auc_null_z()` 的
  Mann-Whitney U 虛無標準誤。
- **回測 p-hacking**：一定要附隨機基準與 Bonferroni 校正。實測「追熱號」在 400 期
  拿到 p=0.004，拉到 1500 期變成 p=0.435。
- **分攤模型的外推**：獎項傳導斜率（頭獎 2.98）只能套用在**資料校準過**的特徵成分上。
  `pattern_penalty` 是未校準的主觀先驗，若也乘上指數會算出 443x 這種無法辯護的數字。
- **包牌保證**：貪婪法可能因候選抽樣漏掉情況，`abbreviated_wheel` 一律呼叫
  `verify_guarantee()` 暴力驗證，**沒驗證過的保證不可顯示給使用者**。

## Commands

```bash
# Install dependencies
uv sync

# Run the app
uv run streamlit run app.py
```

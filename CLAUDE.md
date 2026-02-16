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
- `pages/` — Streamlit multi-page (1~5)，檔名含 emoji 前綴
- `src/crawler.py` — 資料爬蟲，呼叫台灣彩券 API，快取到 `data/lotto649_history.csv`
- `src/utils.py` — 常數 (`NUM_COUNT=49`, `DRAW_SIZE=6`) 與工具函式
- `src/feature_engineering.py` — 號碼層級 & 期別層級特徵，共現矩陣，ML dataset builder
- `src/statistical_analysis.py` — 7 種統計方法 + 加權綜合評分
- `src/ml_models.py` — 傳統 ML (6 models) + 深度學習 (MLP, LSTM, Transformer) + ensemble

## Commands

```bash
# Install dependencies
uv sync

# Run the app
uv run streamlit run app.py
```

## Key Conventions

- 所有頁面透過 `sys.path.insert` 引入 `src/` 模組
- 資料格式：CSV with columns `draw_term, draw_date, num1~num6, special`
- `data/` 目錄被 gitignore，CSV 在首次使用時由爬蟲生成
- 進度回調統一使用 `progress_callback(current, total, message)` 模式
- ML 模型對每期 49 個號碼分別預測出現機率 (binary classification per number)
- 深度學習模型輸入為 binary sequence (seq_len, 49)

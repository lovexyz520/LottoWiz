# LottoWiz - 台灣大樂透智慧預測系統

整合 **統計分析** 與 **機器學習** 方法，分析台灣大樂透 (Lotto 649) 歷史開獎資料，提供號碼預測參考。

> **免責聲明**：本系統僅供學術研究與娛樂參考，不構成任何投注建議。彩券開獎為獨立隨機事件，歷史資料不能預測未來結果。請理性消費，量力而為。

## 功能

- **歷史資料總覽** — 開獎歷史瀏覽、號碼頻率分佈、熱力圖、走勢圖
- **統計分析** — 頻率分析、冷熱號碼、間隔分析、貝氏推論、馬可夫鏈、泊松分佈、回歸均值、共現分析、蒙地卡羅模擬
- **機器學習預測** — Logistic Regression、Random Forest、XGBoost、LightGBM、SVM、KNN、MLP、LSTM、Transformer
- **綜合預測** — 統計方法與 ML 方法的加權整合，支援歷史回測
- **使用說明** — 方法原理與使用指南

## 快速開始

### 環境需求

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) 套件管理工具

### 安裝

```bash
uv sync
```

### 啟動

```bash
uv run streamlit run app.py
```

瀏覽器開啟後，先點擊首頁的「更新資料」按鈕抓取歷史開獎資料，即可開始使用各項功能。

## 專案結構

```
LottoWiz/
├── app.py                          # Streamlit 首頁
├── pages/
│   ├── 1_📊_歷史資料總覽.py
│   ├── 2_📈_統計分析.py
│   ├── 3_🤖_機器學習預測.py
│   ├── 4_🎯_綜合預測.py
│   └── 5_📖_使用說明.py
├── src/
│   ├── __init__.py
│   ├── crawler.py                  # 資料爬蟲 (台灣彩券 API)
│   ├── utils.py                    # 工具函式與常數
│   ├── feature_engineering.py      # 特徵工程
│   ├── statistical_analysis.py     # 統計分析方法
│   └── ml_models.py                # 機器學習模型
├── data/                           # 資料快取 (git ignored)
├── pyproject.toml
└── uv.lock
```

## 技術棧

| 類別 | 技術 |
|------|------|
| 資料處理 | pandas, numpy |
| 統計分析 | scipy |
| 機器學習 | scikit-learn, xgboost, lightgbm |
| 深度學習 | PyTorch (MLP, LSTM, Transformer) |
| 網路分析 | networkx |
| 視覺化 | plotly |
| Web UI | streamlit |

## License

MIT

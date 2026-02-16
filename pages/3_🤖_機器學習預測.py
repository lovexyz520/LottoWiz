"""Page 3: 機器學習預測"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.crawler import load_cached_data
from src.ml_models import (
    train_traditional_models,
    train_deep_learning_models,
    ensemble_predictions,
    select_numbers,
)
from src.utils import NUM_COUNT

st.set_page_config(page_title="機器學習預測 - LottoWiz", page_icon="🤖", layout="wide")
st.title("🤖 機器學習預測")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

# 側邊欄
st.sidebar.header("模型參數")

model_type = st.sidebar.selectbox("模型類別", ["傳統機器學習", "深度學習", "全部模型"])

st.sidebar.markdown("---")
st.sidebar.subheader("傳統 ML 參數")
rf_n = st.sidebar.slider("Random Forest 樹數", 50, 500, 100, 50)
xgb_depth = st.sidebar.slider("XGBoost 深度", 3, 15, 6)
enable_svm = st.sidebar.checkbox("啟用 SVM（較慢）", value=False)

st.sidebar.markdown("---")
st.sidebar.subheader("深度學習參數")
dl_epochs = st.sidebar.slider("訓練 Epochs", 10, 100, 30, 10)

model_params = {
    "rf_n_estimators": rf_n,
    "xgb_max_depth": xgb_depth,
    "enable_svm": enable_svm,
}

# 訓練按鈕
st.markdown("---")

if "ml_results" not in st.session_state:
    st.session_state.ml_results = {}

if st.button("🚀 開始訓練模型", use_container_width=True):
    all_results = {}

    if model_type in ["傳統機器學習", "全部模型"]:
        st.subheader("傳統機器學習模型")
        progress_bar = st.progress(0)
        status = st.empty()

        def trad_cb(cur, total, msg):
            if total > 0:
                progress_bar.progress(cur / total)
            status.text(msg)

        trad_results = train_traditional_models(df, model_params=model_params, progress_callback=trad_cb)
        all_results.update(trad_results)

    if model_type in ["深度學習", "全部模型"]:
        st.subheader("深度學習模型")
        progress_bar2 = st.progress(0)
        status2 = st.empty()

        def dl_cb(cur, total, msg):
            if total > 0:
                progress_bar2.progress(cur / total)
            status2.text(msg)

        dl_results = train_deep_learning_models(df, epochs=dl_epochs, progress_callback=dl_cb)
        all_results.update(dl_results)

    st.session_state.ml_results = all_results
    st.success("模型訓練完成！")

# 顯示結果
if st.session_state.ml_results:
    results = st.session_state.ml_results

    # ----- 模型效能對比 -----
    st.markdown("---")
    st.subheader("模型效能對比")

    metrics_data = []
    for name, res in results.items():
        m = res.get("metrics", {})
        metrics_data.append({
            "模型": name,
            "AUC-ROC": round(m.get("auc_roc", 0), 4),
            "F1 Score": round(m.get("f1", 0), 4),
            "狀態": "❌ " + res.get("error", "") if res.get("error") else "✅ 正常",
        })

    metrics_df = pd.DataFrame(metrics_data).sort_values("AUC-ROC", ascending=False)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    fig = px.bar(
        metrics_df[metrics_df["AUC-ROC"] > 0],
        x="模型", y="AUC-ROC",
        color="AUC-ROC", color_continuous_scale="Viridis",
        title="模型 AUC-ROC 對比",
    )
    fig.add_hline(y=0.5, line_dash="dash", annotation_text="隨機基準")
    st.plotly_chart(fig, use_container_width=True)

    # ----- 各模型預測機率 -----
    st.markdown("---")
    st.subheader("各模型預測機率")

    selected_model = st.selectbox("選擇模型查看詳情", list(results.keys()))

    if selected_model and results[selected_model].get("probabilities") is not None:
        probs = results[selected_model]["probabilities"]

        fig = px.bar(
            x=list(range(1, NUM_COUNT + 1)),
            y=probs,
            labels={"x": "號碼", "y": "預測機率"},
            title=f"{selected_model} - 各號碼預測機率",
            color=probs,
            color_continuous_scale="YlOrRd",
        )
        st.plotly_chart(fig, use_container_width=True)

        # 推薦號碼
        selected = select_numbers(probs)
        st.success(
            f"**{selected_model} 推薦**：{selected['main']} + 特別號 {selected['special']}"
        )

        # 特徵重要性
        feat_imp = results[selected_model].get("feature_importances")
        if feat_imp is not None:
            with st.expander("特徵重要性"):
                feat_names = [
                    "recent_freq", "gap", "freq_5", "freq_10", "freq_20",
                    "ema", "odd_even", "size", "decade", "tail",
                    "is_prime", "norm_number", "prev_sum", "prev_std", "prev_odd_ratio",
                ]
                if len(feat_imp) == len(feat_names):
                    fig = px.bar(
                        x=feat_names, y=feat_imp,
                        title="特徵重要性", labels={"x": "特徵", "y": "重要性"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

    # ----- Ensemble 預測 -----
    st.markdown("---")
    st.subheader("Ensemble 集成預測")

    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        將所有模型的預測機率加權平均。權重基於各模型的 AUC-ROC 表現。
        AUC 越高的模型獲得越高的權重。
        """)

    ensemble_probs = ensemble_predictions(results)

    fig = px.bar(
        x=list(range(1, NUM_COUNT + 1)),
        y=ensemble_probs,
        labels={"x": "號碼", "y": "集成預測機率"},
        title="Ensemble 集成預測機率",
        color=ensemble_probs,
        color_continuous_scale="Turbo",
    )
    st.plotly_chart(fig, use_container_width=True)

    ensemble_selected = select_numbers(ensemble_probs)
    st.success(
        f"**Ensemble 推薦**：{ensemble_selected['main']} + 特別號 {ensemble_selected['special']}"
    )

    # 所有模型預測對比熱力圖
    st.markdown("---")
    st.subheader("所有模型預測對比")

    model_names = []
    all_probs_matrix = []
    for name, res in results.items():
        p = res.get("probabilities")
        if p is not None and len(p) == NUM_COUNT:
            model_names.append(name)
            normalized = p / p.sum() if p.sum() > 0 else p
            all_probs_matrix.append(normalized)

    if all_probs_matrix:
        fig = px.imshow(
            np.array(all_probs_matrix),
            labels=dict(x="號碼", y="模型", color="機率"),
            x=list(range(1, NUM_COUNT + 1)),
            y=model_names,
            title="各模型預測機率熱力圖",
            color_continuous_scale="YlOrRd",
            aspect="auto",
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("請點擊上方「開始訓練模型」按鈕。")

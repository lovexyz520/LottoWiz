"""Page 4: 綜合預測"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.crawler import load_cached_data, get_numbers_array
from src.statistical_analysis import (
    weighted_composite_score,
    get_all_method_probabilities,
    monte_carlo_simulation,
)
from src.ml_models import (
    train_traditional_models,
    train_deep_learning_models,
    ensemble_predictions,
    select_numbers,
)
from src.utils import NUM_COUNT

st.set_page_config(page_title="綜合預測 - LottoWiz", page_icon="🎯", layout="wide")
st.title("🎯 綜合預測")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

# ----- 權重設定 -----
st.sidebar.header("預測權重")
st.sidebar.subheader("統計方法 vs ML")
stat_weight = st.sidebar.slider("統計方法權重", 0.0, 1.0, 0.5, 0.05)
ml_weight = 1.0 - stat_weight
st.sidebar.text(f"ML 權重：{ml_weight:.2f}")

st.sidebar.markdown("---")
st.sidebar.subheader("統計子方法權重")
stat_weights = {
    "frequency": st.sidebar.slider("頻率", 0.0, 3.0, 1.0, 0.1, key="sw_f"),
    "hot_cold": st.sidebar.slider("冷熱", 0.0, 3.0, 1.0, 0.1, key="sw_hc"),
    "gap": st.sidebar.slider("間隔", 0.0, 3.0, 1.5, 0.1, key="sw_g"),
    "bayesian": st.sidebar.slider("貝氏", 0.0, 3.0, 1.0, 0.1, key="sw_b"),
    "markov": st.sidebar.slider("馬可夫", 0.0, 3.0, 1.2, 0.1, key="sw_m"),
    "poisson": st.sidebar.slider("泊松", 0.0, 3.0, 1.0, 0.1, key="sw_p"),
    "regression": st.sidebar.slider("回歸", 0.0, 3.0, 0.8, 0.1, key="sw_r"),
}

# ----- 統計預測 -----
st.subheader("統計方法預測")
stat_result = weighted_composite_score(df, weights=stat_weights)
stat_probs = np.zeros(NUM_COUNT)
for _, row in stat_result.iterrows():
    stat_probs[int(row["number"]) - 1] = row["composite_score"]

stat_selected = select_numbers(stat_probs)
st.info(f"統計推薦：**{stat_selected['main']}** + 特別號 **{stat_selected['special']}**")

# ----- ML 預測 -----
st.subheader("機器學習預測")

if "combined_ml_results" not in st.session_state:
    st.session_state.combined_ml_results = None

if st.button("🚀 訓練 ML 模型並預測", use_container_width=True):
    with st.spinner("訓練中..."):
        progress = st.progress(0)
        status = st.empty()

        def cb(c, t, m):
            if t > 0:
                progress.progress(c / t)
            status.text(m)

        trad = train_traditional_models(
            df, model_params={"enable_svm": False}, n_splits=2, progress_callback=cb,
        )
        dl = train_deep_learning_models(df, epochs=20, progress_callback=cb)

        all_results = {**trad, **dl}
        st.session_state.combined_ml_results = all_results
    st.success("訓練完成！")

ml_probs = np.ones(NUM_COUNT) / NUM_COUNT
if st.session_state.combined_ml_results:
    ml_probs = ensemble_predictions(st.session_state.combined_ml_results)
    ml_selected = select_numbers(ml_probs)
    st.info(f"ML 推薦：**{ml_selected['main']}** + 特別號 **{ml_selected['special']}**")
else:
    st.caption("尚未訓練 ML 模型，使用均勻分佈")

# ----- 綜合預測 -----
st.markdown("---")
st.subheader("🎯 最終綜合預測")

# 綜合機率 — 用排名分數混合，確保兩邊影響力相當
# 將機率轉為排名分數：排名第1得49分，排名最後得1分，再正規化
def _rank_scores(probs):
    """將機率轉為排名分數，消除分佈形狀差異"""
    ranks = np.argsort(np.argsort(probs)).astype(float) + 1  # 1~49
    return ranks / ranks.sum()

stat_rank = _rank_scores(stat_probs)
ml_rank = _rank_scores(ml_probs)
combined_probs = stat_weight * stat_rank + ml_weight * ml_rank
combined_probs = combined_probs / combined_probs.sum()

final = select_numbers(combined_probs)

# 顯示號碼
st.markdown("### 推薦號碼")
cols = st.columns(8)
for i, num in enumerate(final["main"]):
    with cols[i]:
        prob_pct = combined_probs[num - 1] * 100
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#FF6B6B,#EE5A24);color:white;"
            f"border-radius:50%;width:70px;height:70px;display:flex;align-items:center;"
            f"justify-content:center;font-size:28px;font-weight:bold;margin:auto;'>"
            f"{num}</div>"
            f"<div style='text-align:center;font-size:12px;color:gray;'>{prob_pct:.2f}%</div>",
            unsafe_allow_html=True,
        )

with cols[6]:
    prob_pct = combined_probs[final["special"] - 1] * 100
    st.markdown(
        f"<div style='font-size:12px;text-align:center;color:gray;'>特別號</div>"
        f"<div style='background:linear-gradient(135deg,#4ECDC4,#44BD32);color:white;"
        f"border-radius:50%;width:70px;height:70px;display:flex;align-items:center;"
        f"justify-content:center;font-size:28px;font-weight:bold;margin:auto;'>"
        f"{final['special']}</div>"
        f"<div style='text-align:center;font-size:12px;color:gray;'>{prob_pct:.2f}%</div>",
        unsafe_allow_html=True,
    )

# 機率分佈圖
st.markdown("---")
fig = go.Figure()

# 標記推薦號碼
colors = ["#CCCCCC"] * NUM_COUNT
for num in final["main"]:
    colors[num - 1] = "#FF6B6B"
colors[final["special"] - 1] = "#4ECDC4"

fig.add_trace(go.Bar(
    x=list(range(1, NUM_COUNT + 1)),
    y=combined_probs,
    marker_color=colors,
    text=[f"{p*100:.1f}%" for p in combined_probs],
    textposition="auto",
))
fig.update_layout(
    title="綜合預測機率分佈",
    xaxis_title="號碼", yaxis_title="預測機率",
    xaxis_dtick=1,
)
st.plotly_chart(fig, use_container_width=True)

# ----- 歷史回測 -----
st.markdown("---")
st.subheader("歷史回測 (Backtesting)")
with st.expander("ℹ️ 回測說明"):
    st.markdown("""
    使用前 N 期訓練，預測第 N+1 期。統計預測命中率。
    - **命中**：推薦的 6+1 個號碼中，有多少個出現在實際開獎結果中
    """)

backtest_n = st.slider("回測期數", 10, 100, 30, 5)

if st.button("執行回測"):
    with st.spinner("回測中..."):
        numbers_list = get_numbers_array(df)
        specials = df["special"].tolist()
        total = len(numbers_list)

        hits_main = []
        hits_special = []

        for t in range(max(100, total - backtest_n), total):
            train_df = df.iloc[:t]
            actual_nums = set(numbers_list[t])
            actual_special = specials[t]

            # 用統計方法預測
            try:
                score = weighted_composite_score(train_df, weights=stat_weights)
                probs = np.zeros(NUM_COUNT)
                for _, row in score.iterrows():
                    probs[int(row["number"]) - 1] = row["composite_score"]
                pred = select_numbers(probs)

                main_hit = len(set(pred["main"]) & actual_nums)
                special_hit = 1 if pred["special"] == actual_special else 0
                hits_main.append(main_hit)
                hits_special.append(special_hit)
            except Exception:
                hits_main.append(0)
                hits_special.append(0)

        if hits_main:
            avg_hit = np.mean(hits_main)
            special_rate = np.mean(hits_special) * 100

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("平均命中主號碼", f"{avg_hit:.2f} / 6")
            with col2:
                st.metric("特別號命中率", f"{special_rate:.1f}%")
            with col3:
                st.metric("回測期數", f"{len(hits_main)} 期")

            fig = px.histogram(
                x=hits_main, nbins=7,
                title="主號碼命中數分佈",
                labels={"x": "命中個數", "y": "次數"},
            )
            st.plotly_chart(fig, use_container_width=True)

# ----- 蒙地卡羅信心分析 -----
st.markdown("---")
st.subheader("蒙地卡羅信心分析")

n_sim = st.slider("模擬次數", 5000, 50000, 10000, 5000, key="mc_sim")
sim_result = monte_carlo_simulation(combined_probs, n_simulations=n_sim)

fig = px.bar(
    sim_result, x="number", y="sim_freq",
    color="sim_freq", color_continuous_scale="Plasma",
    title=f"蒙地卡羅模擬 ({n_sim:,} 次)",
    labels={"number": "號碼", "sim_freq": "選中比例"},
)
st.plotly_chart(fig, use_container_width=True)

# 免責聲明
st.markdown("---")
st.caption(
    "⚠️ **免責聲明**：本系統僅供學術研究與娛樂參考，不構成任何投注建議。"
    "彩券開獎為獨立隨機事件，歷史資料不能預測未來結果。"
)

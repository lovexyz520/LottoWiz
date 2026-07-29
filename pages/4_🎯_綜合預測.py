"""Page 4: 綜合預測

重點修正：
1. 統計評分改為三個正交訊號（原本 7 個方法高度共線，互相抵消）
2. 回測一律附隨機基準與理論值對照，並做多重比較校正
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest import (
    THEORETICAL_HITS, backtest_strategy, compare_strategies,
    make_ml_strategy, make_popularity_strategy, make_random_strategy,
    make_statistical_strategy,
)
from src.crawler import has_prize_data, load_cached_data
from src.ml_models import (
    ensemble_predictions, select_numbers, train_deep_learning_models,
    train_traditional_models,
)
from src.statistical_analysis import composite_score, method_correlation_matrix
from src.utils import NUM_COUNT

st.set_page_config(page_title="綜合預測 - LottoWiz", page_icon="🎯", layout="wide")
st.title("🎯 綜合預測")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

st.warning(
    "**先看這裡**：本頁所有「預測」的期望中獎率都嚴格等於隨機選號。"
    "下方的回測會附上隨機基準對照讓你自行驗證。"
    "若你的目標是改善實際結果，請看 **💰 期望值與分攤優化** 頁 —— "
    "那裡優化的是「中獎時能分到多少」，那才是唯一動得了的變數。"
)

# =========================================================================
# 統計方法的共線問題
# =========================================================================
st.markdown("---")
st.subheader("📐 統計訊號設定")

with st.expander("ℹ️ 為什麼從 7 個方法改成 3 個訊號", expanded=False):
    st.markdown("""
    舊版把 7 個統計方法加權平均，但實測它們高度共線：

    * **頻率分析 vs 泊松分佈 = +1.00**（排名完全相同）——
      泊松的 `1-exp(-count/50)` 是頻率 `count/50` 的單調變換，同一個訊號投了兩票
    * **頻率分析 vs 回歸均值 = -1.00**（完全相反）——
      回歸均值是同一向量的反向線性變換。舊版預設權重下，
      頻率(1.0) + 泊松(1.0) = 2.0 的「追熱」被 回歸(0.8) 直接抵消掉 0.8
    * **貝氏 vs 馬可夫 = 0.77** —— 又是一對重複

    也就是說「7 方法 ensemble」實際上只有約 3 個獨立訊號，
    而且其中兩個方向相反、互相抵消。現在改為三個經 Gram-Schmidt
    殘差化的正交訊號，每個滑桿都對應一個真正獨立的效果。
    """)

    with st.spinner("計算方法相關矩陣..."):
        corr = method_correlation_matrix(df)
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
        title="7 個原始統計方法的 Spearman 排名相關矩陣",
    )
    st.plotly_chart(fig, use_container_width=True)

st.sidebar.header("統計訊號權重")
st.sidebar.caption("三個訊號彼此正交，調整其一不會被其他抵消")

momentum = st.sidebar.slider(
    "近期熱度方向", -1.0, 1.0, 0.0, 0.1,
    help="+1 = 追熱號，-1 = 追冷號 / 回歸均值，0 = 中性。"
         "取代原本的 頻率/泊松/冷熱/回歸 四個共線方法。",
)
gap_weight = st.sidebar.slider(
    "間隔訊號", 0.0, 2.0, 0.0, 0.1,
    help="正值偏好久未開出的號碼。注意實測間隔分佈與幾何分佈吻合（無記憶性），"
         "「該出現了」在數學上不成立。",
)
baseline_weight = st.sidebar.slider(
    "長期基準", -1.0, 1.0, 0.0, 0.1,
    help="全歷史出現次數（涵蓋貝氏與馬可夫的訊息）",
)
strength = st.sidebar.slider(
    "整體強度", 0.0, 3.0, 1.0, 0.1,
    help="0 = 完全均勻分佈（等同隨機選號）",
)
window = st.sidebar.slider("熱度觀察窗口（期）", 10, 200, 50, 10)

st.sidebar.markdown("---")
stat_weight = st.sidebar.slider("統計 vs ML 權重", 0.0, 1.0, 0.5, 0.05)
ml_weight = 1.0 - stat_weight
st.sidebar.text(f"ML 權重：{ml_weight:.2f}")

# =========================================================================
# 統計預測
# =========================================================================
st.markdown("---")
st.subheader("統計方法預測")

stat_result = composite_score(
    df, momentum=momentum, gap_weight=gap_weight,
    baseline_weight=baseline_weight, strength=strength, window=window,
)
stat_probs = np.zeros(NUM_COUNT)
for _, row in stat_result.iterrows():
    stat_probs[int(row["number"]) - 1] = row["composite_score"]

stat_selected = select_numbers(stat_probs)
st.info(f"統計推薦：**{stat_selected['main']}** + 特別號 **{stat_selected['special']}**")

if strength == 0 or (momentum == 0 and gap_weight == 0 and baseline_weight == 0):
    st.caption(
        "目前所有訊號權重為 0，機率分佈為完全均勻 —— 這其實是機率上最誠實的設定，"
        "推薦號碼等同隨機選號。"
    )

# =========================================================================
# ML 預測
# =========================================================================
st.markdown("---")
st.subheader("機器學習預測")

if "combined_ml_results" not in st.session_state:
    st.session_state.combined_ml_results = None

if st.button("🚀 訓練 ML 模型並預測", use_container_width=True):
    with st.spinner("訓練中..."):
        progress = st.progress(0)
        status = st.empty()

        def cb(c, t, m):
            if t > 0:
                progress.progress(min(c / t, 1.0))
            status.text(m)

        trad = train_traditional_models(
            df, model_params={"enable_svm": False}, n_splits=3, progress_callback=cb,
        )
        dl = train_deep_learning_models(df, epochs=20, progress_callback=cb)
        st.session_state.combined_ml_results = {**trad, **dl}
    st.success("訓練完成！")

ml_probs = np.ones(NUM_COUNT) / NUM_COUNT
if st.session_state.combined_ml_results:
    ml_probs, ens_info = ensemble_predictions(
        st.session_state.combined_ml_results, return_info=True,
    )
    ml_selected = select_numbers(ml_probs)
    st.info(f"ML 推薦：**{ml_selected['main']}** + 特別號 **{ml_selected['special']}**")

    sig_df = pd.DataFrame([
        {
            "模型": k,
            "OOF AUC": round(v["auc"], 4),
            "z (vs AUC=0.5)": round(v["z"], 2),
            "顯著優於隨機": "✅" if v["significant"] else "—",
            "ensemble 權重": round(ens_info["weights"].get(k, 0), 3),
        }
        for k, v in ens_info["per_model"].items()
    ])
    st.dataframe(sig_df, use_container_width=True, hide_index=True)

    if not ens_info["any_significant"]:
        st.caption(
            "沒有任何模型的 AUC 顯著高於 0.5，因此 ensemble 採**等權平均**。"
            "舊版用 `max(auc-0.45, 0.05)` 加權，會把 0.5±雜訊 的差異當成真訊號放大 —— "
            "顯著性以 Mann-Whitney U 在虛無假設下的精確標準誤計算。"
        )
else:
    st.caption("尚未訓練 ML 模型，使用均勻分佈")

# =========================================================================
# 綜合
# =========================================================================
st.markdown("---")
st.subheader("🎯 最終綜合預測")


def _rank_scores(probs):
    ranks = np.argsort(np.argsort(probs)).astype(float) + 1
    return ranks / ranks.sum()


combined_probs = stat_weight * _rank_scores(stat_probs) + ml_weight * _rank_scores(ml_probs)
combined_probs = combined_probs / combined_probs.sum()
final = select_numbers(combined_probs)

cols = st.columns(8)
for i, num in enumerate(final["main"]):
    with cols[i]:
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#FF6B6B,#EE5A24);color:white;"
            f"border-radius:50%;width:70px;height:70px;display:flex;align-items:center;"
            f"justify-content:center;font-size:28px;font-weight:bold;margin:auto;'>"
            f"{num}</div>"
            f"<div style='text-align:center;font-size:12px;color:gray;'>"
            f"{combined_probs[num - 1] * 100:.2f}%</div>",
            unsafe_allow_html=True,
        )
with cols[6]:
    st.markdown(
        f"<div style='font-size:12px;text-align:center;color:gray;'>特別號</div>"
        f"<div style='background:linear-gradient(135deg,#4ECDC4,#44BD32);color:white;"
        f"border-radius:50%;width:70px;height:70px;display:flex;align-items:center;"
        f"justify-content:center;font-size:28px;font-weight:bold;margin:auto;'>"
        f"{final['special']}</div>",
        unsafe_allow_html=True,
    )

if has_prize_data(df):
    with st.spinner("計算這組號碼的分攤倍數..."):
        from src.popularity import fit_popularity_model

        @st.cache_resource(show_spinner=False)
        def _pop_model(n):
            return fit_popularity_model(load_cached_data())

        pm = _pop_model(len(df))
        mult = float(pm.sharing_multiplier([final["main"]], tier="jackpot")[0])
    if mult > 1.1:
        st.warning(
            f"⚠️ 這組號碼的**頭獎分攤倍數為 {mult:.2f}x**（1.0 = 平均）——"
            f"若中頭獎，預計要跟比平均多 {(mult - 1) * 100:.0f}% 的人分。"
            "到「💰 期望值與分攤優化」頁可搜尋分攤更低的組合。"
        )
    else:
        st.success(f"這組號碼的頭獎分攤倍數為 {mult:.2f}x（1.0 = 平均），優於平均。")

fig = go.Figure()
colors = ["#CCCCCC"] * NUM_COUNT
for num in final["main"]:
    colors[num - 1] = "#FF6B6B"
colors[final["special"] - 1] = "#4ECDC4"
fig.add_trace(go.Bar(x=list(range(1, NUM_COUNT + 1)), y=combined_probs,
                     marker_color=colors))
fig.add_hline(y=1 / NUM_COUNT, line_dash="dash",
              annotation_text="均勻分佈基準 (1/49)")
fig.update_layout(title="綜合預測機率分佈", xaxis_title="號碼",
                  yaxis_title="預測機率", xaxis_dtick=1)
st.plotly_chart(fig, use_container_width=True)

# =========================================================================
# 回測
# =========================================================================
st.markdown("---")
st.subheader("📉 歷史回測（含隨機基準對照）")

with st.expander("ℹ️ 為什麼一定要有隨機基準", expanded=True):
    st.markdown(f"""
    舊版回測只顯示「平均命中主號碼 0.77 / 6」，看起來像有效果。
    但**隨機選 6 個號的期望命中就是 6 × 6/49 = {THEORETICAL_HITS:.4f}** ——
    沒有並排的對照組，這個數字只會製造錯覺。

    本頁一律同時跑三條線：**策略 / 隨機選號 / 理論期望值**，並附 t 檢定。
    同時比較多個策略時會做 Bonferroni 多重比較校正 —— 測 5 個策略，
    就算全部無效，至少有一個 p<0.05 的機率也有 23%。

    **實測案例**：「追熱號」策略在 400 期回測拿到 p=0.004 看似顯著，
    但把期數拉長到 1500 期變成 p=0.435、2000 期 p=0.294；
    換 6 種觀察窗口重跑也全部不顯著。那個 p=0.004 純粹是挑期數挑出來的。
    """)

bt1, bt2 = st.columns(2)
with bt1:
    backtest_n = st.slider("回測期數", 100, min(2000, len(df) - 50), 500, 50)
with bt2:
    include_ml = st.checkbox("納入 ML 策略（較慢）", value=False,
                             help="ML 每 50 期重訓一次，回測 500 期約需數分鐘")

if st.button("▶️ 執行回測", use_container_width=True):
    strategies = {
        "目前統計設定": make_statistical_strategy(
            momentum=momentum, gap_weight=gap_weight,
            baseline_weight=baseline_weight, strength=strength,
        ),
        "追熱號": make_statistical_strategy(momentum=1.0, strength=1.0),
        "追冷號": make_statistical_strategy(momentum=-1.0, strength=1.0),
        "間隔訊號": make_statistical_strategy(gap_weight=1.0, strength=1.0),
        "純隨機": make_random_strategy(seed=99),
    }
    if include_ml:
        strategies["ML ensemble"] = make_ml_strategy(refit_every=50)

    pm_bt = None
    if has_prize_data(df):
        from src.popularity import fit_popularity_model
        pm_bt = fit_popularity_model(df)
        strategies["分攤規避"] = make_popularity_strategy(pm_bt, n_candidates=5000, seed=3)

    progress = st.progress(0)
    status = st.empty()

    def cb(c, t, m):
        if t > 0:
            progress.progress(min(c / t, 1.0))
        status.text(m)

    with st.spinner("回測中..."):
        result = compare_strategies(
            df, strategies, n_periods=backtest_n,
            popularity_model=pm_bt, progress_callback=cb,
        )
    progress.empty()
    status.empty()

    st.dataframe(
        result.style.format({"實際回收率": "{:.1%}", "平均分攤倍數": "{:.3f}"}),
        use_container_width=True, hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=result["策略"], y=result["平均命中"],
        error_y=dict(type="data", array=result["標準誤"] * 1.96),
        marker_color="#4A90D9", name="平均命中",
    ))
    fig.add_hline(y=THEORETICAL_HITS, line_dash="dash", line_color="red",
                  annotation_text=f"理論期望值 {THEORETICAL_HITS:.4f}")
    fig.update_layout(title="各策略平均命中數（誤差棒為 95% 信賴區間）",
                      yaxis_title="平均命中主號碼數 / 6")
    st.plotly_chart(fig, use_container_width=True)

    n_sig = int((result["校正後 p 值"] < 0.05).sum())
    if n_sig == 0:
        st.success(
            f"✅ 經 Bonferroni 校正後，**沒有任何策略顯著優於隨機** —— "
            f"這正是預期結果。所有策略的命中數都落在理論值 {THEORETICAL_HITS:.4f} 的雜訊範圍內。"
        )
    else:
        st.warning(
            f"有 {n_sig} 個策略在校正後仍顯著。請把回測期數拉長再看一次 —— "
            "短期回測的「顯著性」多半會隨期數增加而消失。"
        )

    if "平均分攤倍數" in result and result["平均分攤倍數"].notna().any():
        st.info(
            "注意「平均分攤倍數」欄：分攤規避策略的命中數與其他策略無異（如預期），"
            "但分攤倍數明顯較低 —— 它改善的不是中獎率，而是中獎時能分到多少。"
        )

st.markdown("---")
st.caption(
    "⚠️ **免責聲明**：本系統僅供學術研究與娛樂參考，不構成任何投注建議。"
    "彩券開獎為獨立隨機事件，歷史資料不能預測未來結果。請理性消費，量力而為。"
)

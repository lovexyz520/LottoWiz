"""Page 2: 統計分析"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.crawler import load_cached_data
from src.statistical_analysis import (
    frequency_analysis,
    hot_cold_analysis,
    gap_analysis,
    bayesian_analysis,
    markov_chain_analysis,
    poisson_analysis,
    regression_to_mean,
    weighted_composite_score,
    get_all_method_probabilities,
    monte_carlo_simulation,
)
from src.feature_engineering import (
    build_co_occurrence_matrix,
    compute_association_rules,
    build_network_metrics,
)
from src.utils import NUM_COUNT

st.set_page_config(page_title="統計分析 - LottoWiz", page_icon="📈", layout="wide")
st.title("📈 統計分析")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

# 側邊欄參數
st.sidebar.header("分析參數")
window_size = st.sidebar.slider("近期窗口 (期數)", 10, 200, 50)
poisson_n = st.sidebar.slider("泊松分析期數", 20, 200, 50)

analysis_method = st.sidebar.selectbox(
    "選擇分析方法",
    [
        "頻率分析",
        "冷熱號碼",
        "間隔分析 (Gap)",
        "貝氏推論",
        "馬可夫鏈",
        "泊松分佈",
        "回歸均值",
        "共現分析",
        "加權綜合評分",
        "蒙地卡羅模擬",
    ],
)

st.markdown("---")

# ----- 頻率分析 -----
if analysis_method == "頻率分析":
    st.subheader("頻率分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        計算各號碼在指定期數內的出現頻率，與理論期望值（6/49 ≈ 12.24%）比較。
        偏離期望值越大的號碼，可能暗示某種非隨機趨勢（但也可能只是統計波動）。
        """)

    tab1, tab2 = st.tabs(["全期分析", "近期分析"])

    with tab1:
        result = frequency_analysis(df)
        fig = px.bar(
            result, x="number", y="frequency",
            title="全期號碼出現頻率",
            color="deviation", color_continuous_scale="RdBu_r",
            labels={"number": "號碼", "frequency": "出現頻率", "deviation": "偏差"},
        )
        fig.add_hline(y=6/49, line_dash="dash", line_color="red", annotation_text="期望值")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(result, use_container_width=True)

    with tab2:
        result = frequency_analysis(df, last_n=window_size)
        fig = px.bar(
            result, x="number", y="frequency",
            title=f"近 {window_size} 期號碼出現頻率",
            color="deviation", color_continuous_scale="RdBu_r",
            labels={"number": "號碼", "frequency": "出現頻率", "deviation": "偏差"},
        )
        fig.add_hline(y=6/49, line_dash="dash", line_color="red", annotation_text="期望值")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(result, use_container_width=True)

# ----- 冷熱號碼 -----
elif analysis_method == "冷熱號碼":
    st.subheader("冷熱號碼分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        基於滑動窗口分析號碼的「溫度」：
        - **熱門**：近期出現頻率 > 期望值 × 1.2
        - **冷門**：近期出現頻率 < 期望值 × 0.5
        - **普通**：介於兩者之間
        """)

    result = hot_cold_analysis(df, window=window_size)

    # 分色顯示
    colors = result["status"].map({"熱門": "#FF6B6B", "冷門": "#4ECDC4", "普通": "#95A5A6"})
    fig = go.Figure(data=[
        go.Bar(
            x=result["number"], y=result["score"],
            marker_color=colors,
            text=result["status"],
            textposition="auto",
        )
    ])
    fig.update_layout(title=f"近 {window_size} 期冷熱號碼", xaxis_title="號碼", yaxis_title="冷熱指數")
    fig.add_hline(y=1.0, line_dash="dash", annotation_text="平均線")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    hot = result[result["status"] == "熱門"]["number"].tolist()
    cold = result[result["status"] == "冷門"]["number"].tolist()
    normal = result[result["status"] == "普通"]["number"].tolist()
    with col1:
        st.metric("熱門號碼", f"{len(hot)} 個")
        st.write(", ".join(str(n) for n in sorted(hot)))
    with col2:
        st.metric("普通號碼", f"{len(normal)} 個")
    with col3:
        st.metric("冷門號碼", f"{len(cold)} 個")
        st.write(", ".join(str(n) for n in sorted(cold)))

# ----- 間隔分析 -----
elif analysis_method == "間隔分析 (Gap)":
    st.subheader("間隔分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        分析每個號碼距離上次出現的間隔期數。基於歷史間隔的常態分佈，
        當目前間隔超過平均間隔時，號碼可能「到期」（但這不代表一定會出現）。
        """)

    result = gap_analysis(df)

    fig = px.scatter(
        result, x="current_gap", y="due_probability",
        size="due_probability", color="due_probability",
        hover_data=["number", "avg_gap"],
        text="number",
        title="號碼間隔 vs 到期機率",
        labels={"current_gap": "當前間隔", "due_probability": "到期機率"},
        color_continuous_scale="YlOrRd",
    )
    fig.update_traces(textposition="top center", textfont_size=8)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("間隔排行")
    st.dataframe(result.head(20), use_container_width=True)

# ----- 貝氏推論 -----
elif analysis_method == "貝氏推論":
    st.subheader("貝氏推論")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        使用 Beta 分佈作為先驗，用歷史資料更新後驗機率。
        - 先驗：Beta(α=1, β=1)（均勻分佈，無偏見）
        - 後驗：Beta(α + 出現次數, β + 未出現次數)
        - 後驗均值即為該號碼的預期出現機率
        """)

    result = bayesian_analysis(df)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=result["number"], y=result["posterior_mean"],
        error_y=dict(type="data", array=result["posterior_std"] * 2),
        name="後驗均值 ± 2σ",
    ))
    fig.update_layout(
        title="貝氏後驗機率 (95% 信賴區間)",
        xaxis_title="號碼", yaxis_title="後驗均值",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(result.head(20), use_container_width=True)

# ----- 馬可夫鏈 -----
elif analysis_method == "馬可夫鏈":
    st.subheader("馬可夫鏈分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        對每個號碼建立 2 狀態馬可夫鏈：「出現」↔「未出現」。
        根據最近一期的狀態，利用轉移機率預測下期出現的機率。
        """)

    result, transitions = markov_chain_analysis(df)

    fig = px.bar(
        result, x="number", y="next_appear_prob",
        color="last_state", title="馬可夫鏈：下期出現機率",
        labels={"number": "號碼", "next_appear_prob": "下期出現機率"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(result.head(20), use_container_width=True)

# ----- 泊松分佈 -----
elif analysis_method == "泊松分佈":
    st.subheader("泊松分佈分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        假設每個號碼在每期的出現服從泊松分佈。
        λ = 近 N 期的平均出現率。P(出現) = 1 - P(X=0) = 1 - e^(-λ)
        """)

    result = poisson_analysis(df, recent_n=poisson_n)

    fig = px.bar(
        result, x="number", y="prob_appear",
        color="lambda", title=f"泊松分佈：近 {poisson_n} 期出現機率",
        labels={"number": "號碼", "prob_appear": "出現機率", "lambda": "λ"},
        color_continuous_scale="Plasma",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(result.head(20), use_container_width=True)

# ----- 回歸均值 -----
elif analysis_method == "回歸均值":
    st.subheader("回歸均值分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        假設號碼出現頻率有向均值回歸的趨勢。近期出現頻率偏高的號碼，
        預期未來頻率會降低；反之亦然。回歸因子 = 0.3。
        """)

    result = regression_to_mean(df, window=window_size)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=result["number"], y=result["recent_freq"], name="近期頻率"))
    fig.add_trace(go.Scatter(x=result["number"], y=result["adjusted_prob"], name="調整後機率", mode="lines+markers"))
    fig.update_layout(title="回歸均值分析", xaxis_title="號碼", yaxis_title="機率")
    st.plotly_chart(fig, use_container_width=True)

# ----- 共現分析 -----
elif analysis_method == "共現分析":
    st.subheader("共現分析")
    with st.expander("ℹ️ 方法說明"):
        st.markdown("""
        分析號碼之間的共同出現模式：
        - **共現矩陣**：兩個號碼同時出現的次數
        - **關聯規則**：支持度、信賴度、提升度
        - **網路指標**：度中心性、介數中心性、群聚係數
        """)

    tab1, tab2, tab3 = st.tabs(["共現矩陣", "關聯規則", "網路指標"])

    with tab1:
        co_matrix = build_co_occurrence_matrix(df)
        fig = px.imshow(
            co_matrix,
            labels=dict(x="號碼", y="號碼", color="共現次數"),
            x=list(range(1, NUM_COUNT + 1)),
            y=list(range(1, NUM_COUNT + 1)),
            title="號碼共現矩陣",
            color_continuous_scale="YlOrRd",
            aspect="equal",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        rules = compute_association_rules(df, top_n=30)
        if not rules.empty:
            st.dataframe(rules, use_container_width=True)
        else:
            st.info("沒有符合條件的關聯規則")

    with tab3:
        co_matrix = build_co_occurrence_matrix(df)
        metrics = build_network_metrics(co_matrix)
        fig = px.bar(
            metrics.sort_values("degree_centrality", ascending=False),
            x="number", y=["degree_centrality", "betweenness_centrality", "clustering_coefficient"],
            title="共現網路指標", barmode="group",
        )
        st.plotly_chart(fig, use_container_width=True)

# ----- 加權綜合評分 -----
elif analysis_method == "加權綜合評分":
    st.subheader("加權綜合評分（舊版，保留供對照）")

    st.warning(
        "**這個頁面的加權方式有共線問題。** 下方 7 個方法高度重複："
        "頻率 vs 泊松 = **+1.00**（排名完全相同）、"
        "頻率 vs 回歸均值 = **-1.00**（完全相反、互相抵消）、"
        "貝氏 vs 馬可夫 = 0.77。實際上只有約 3 個獨立訊號。\n\n"
        "已改良的正交版本請見 **🎯 綜合預測** 頁。"
    )

    with st.expander("ℹ️ 方法說明與相關矩陣", expanded=False):
        st.markdown("""
        整合所有統計方法，按權重計算綜合分數。

        問題在於這些方法不是獨立的意見：
        * `poisson` 的 `1-exp(-count/50)` 是 `frequency` 的 `count/50` 的單調變換
        * `regression_to_mean` 是同一向量的反向線性變換

        預設權重下，頻率(1.0) + 泊松(1.0) = 2.0 的「追熱」訊號，
        被回歸均值(0.8) 直接抵消掉 0.8 —— 這不是 ensemble，是同一個數字加加減減。
        """)
        from src.statistical_analysis import method_correlation_matrix

        with st.spinner("計算相關矩陣..."):
            _corr = method_correlation_matrix(df)
        st.plotly_chart(
            px.imshow(_corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                      zmin=-1, zmax=1, aspect="auto",
                      title="7 個方法的 Spearman 排名相關矩陣"),
            use_container_width=True,
        )

    # 權重調整
    st.sidebar.markdown("---")
    st.sidebar.subheader("方法權重")
    weights = {
        "frequency": st.sidebar.slider("頻率分析", 0.0, 3.0, 1.0, 0.1),
        "hot_cold": st.sidebar.slider("冷熱分析", 0.0, 3.0, 1.0, 0.1),
        "gap": st.sidebar.slider("間隔分析", 0.0, 3.0, 1.5, 0.1),
        "bayesian": st.sidebar.slider("貝氏推論", 0.0, 3.0, 1.0, 0.1),
        "markov": st.sidebar.slider("馬可夫鏈", 0.0, 3.0, 1.2, 0.1),
        "poisson": st.sidebar.slider("泊松分佈", 0.0, 3.0, 1.0, 0.1),
        "regression": st.sidebar.slider("回歸均值", 0.0, 3.0, 0.8, 0.1),
    }

    result = weighted_composite_score(df, weights=weights)

    fig = px.bar(
        result, x="number", y="composite_score",
        color="composite_score", color_continuous_scale="YlOrRd",
        title="綜合評分排名",
        labels={"number": "號碼", "composite_score": "綜合分數"},
    )
    st.plotly_chart(fig, use_container_width=True)

    # 推薦號碼
    top6 = result.head(6)["number"].tolist()
    top_special = result.iloc[6]["number"]
    st.success(f"統計推薦號碼：**{sorted(top6)}** + 特別號 **{top_special}**")

    # 雷達圖
    st.subheader("各方法對比 (Top 10 號碼)")
    methods_probs = get_all_method_probabilities(df)
    top10 = result.head(10)["number"].tolist()

    radar_data = []
    for method_name, probs in methods_probs.items():
        for num in top10:
            radar_data.append({"方法": method_name, "號碼": str(num), "機率": probs[num - 1]})
    radar_df = pd.DataFrame(radar_data)

    fig = px.line_polar(
        radar_df, r="機率", theta="方法", color="號碼",
        line_close=True, title="各方法機率雷達圖 (Top 10 號碼)",
    )
    st.plotly_chart(fig, use_container_width=True)

# ----- 蒙地卡羅模擬 -----
elif analysis_method == "蒙地卡羅模擬":
    st.subheader("蒙地卡羅模擬（已棄用）")

    st.error(
        "**這個功能沒有資訊增益。** 它把綜合評分的機率向量丟進去抽樣，"
        "再統計抽中頻率 —— 輸出必然收斂回輸入。它只是把既有排名用亂數重畫一次，"
        "卻被稱為「信心分析」，暗示了不存在的驗證力。\n\n"
        "真正有意義的模擬是「這組號碼投注 N 期後的**報酬分佈**」，"
        "見 **💰 期望值與分攤優化** 頁的「長期投注報酬分佈模擬」。"
    )

    if st.checkbox("我了解，仍要查看舊版輸出"):
        n_sim = st.slider("模擬次數", 1000, 100000, 10000, 1000)

        composite = weighted_composite_score(df)
        probs = np.zeros(NUM_COUNT)
        for _, row in composite.iterrows():
            probs[int(row["number"]) - 1] = row["composite_score"]

        result = monte_carlo_simulation(probs, n_simulations=n_sim)

        merged = result.sort_values("number")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=merged["number"], y=merged["sim_freq"],
                             name="模擬選中比例"))
        fig.add_trace(go.Scatter(
            x=merged["number"], y=merged["input_prob"] * 6,
            mode="lines+markers", name="輸入機率 × 6", line=dict(color="red"),
        ))
        fig.update_layout(
            title="模擬輸出 vs 輸入機率 —— 兩條線重合，正說明零資訊增益",
            xaxis_title="號碼", yaxis_title="比例",
        )
        st.plotly_chart(fig, use_container_width=True)

        corr = np.corrcoef(merged["sim_freq"], merged["input_prob"])[0, 1]
        st.caption(
            f"模擬輸出與輸入機率的相關係數 = **{corr:.4f}**。"
            "越接近 1 越說明這個步驟只是把輸入重述一遍。"
        )

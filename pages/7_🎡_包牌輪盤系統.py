"""Page 7: 包牌輪盤系統 (Covering Design)

本專案唯一能寫出「保證」兩個字的功能 —— 而且每個保證都經過暴力驗證。
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.crawler import load_cached_data, has_prize_data
from src.utils import TICKET_PRICE
from src.wheeling import (
    MAX_POOL_SIZE, abbreviated_wheel, evaluate_wheel_on_history, full_wheel,
    wheel_size_reference,
)

st.set_page_config(page_title="包牌輪盤系統 - LottoWiz", page_icon="🎡", layout="wide")
st.title("🎡 包牌輪盤系統")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

st.info(
    "**預測做不到的事，組合設計做得到。** 輪盤系統回答的是：\n\n"
    "> 從 N 個號碼的池子挑出 K 注，使得「若 6 個中獎主號有 m 個落在池內，"
    "則這 K 注中**必定**至少有一注命中 t 個號」。\n\n"
    "這是數學上的 **covering design** 問題。它**不會提高中獎機率** —— "
    "中獎號是否落在你的池子裡純粹是運氣。它做的是把小獎的變異數壓低，"
    "讓「池子猜對了卻什麼都沒中」不會發生。"
)

# =========================================================================
# 號碼池
# =========================================================================
st.markdown("---")
st.subheader("1️⃣ 選擇號碼池")

col_a, col_b = st.columns([2, 1])

with col_b:
    st.markdown("**快速填入**")
    fill_mode = st.radio(
        "來源", ["手動選擇", "分攤最低組合", "隨機"],
        label_visibility="collapsed",
    )
    pool_size = st.slider("池子大小", 7, MAX_POOL_SIZE, 12)

    suggested = []
    if fill_mode == "分攤最低組合":
        if not has_prize_data(df):
            st.caption("⚠️ 需要獎金資料，請先到首頁重新抓取全部資料")
        else:
            @st.cache_resource(show_spinner="校準分攤模型...")
            def _model(n):
                from src.popularity import fit_popularity_model
                return fit_popularity_model(load_cached_data())

            from src.popularity import optimize_combo
            m = _model(len(df))
            # 連續取多組低分攤組合，聯集成池子
            picks = optimize_combo(m, n_combos=10, n_candidates=50_000, seed=0)
            seen = []
            for nums in picks["numbers"]:
                for n in nums:
                    if n not in seen:
                        seen.append(n)
            suggested = sorted(seen[:pool_size])
    elif fill_mode == "隨機":
        import numpy as np
        suggested = sorted(np.random.default_rng().choice(
            range(1, 50), size=pool_size, replace=False).tolist())

with col_a:
    default_pool = suggested if suggested else list(range(1, pool_size + 1))
    pool = st.multiselect(
        f"號碼池（{7}~{MAX_POOL_SIZE} 個號碼）", list(range(1, 50)),
        default=default_pool,
    )
    if pool:
        st.markdown(
            " ".join(
                f"<span style='display:inline-block;background:#4ECDC4;color:white;"
                f"border-radius:50%;width:38px;height:38px;line-height:38px;"
                f"text-align:center;margin:2px;font-weight:bold;'>{n}</span>"
                for n in sorted(pool)
            ),
            unsafe_allow_html=True,
        )

if len(pool) < 7:
    st.warning("請至少選擇 7 個號碼")
    st.stop()
if len(pool) > MAX_POOL_SIZE:
    st.error(f"號碼池最多 {MAX_POOL_SIZE} 個（再大注數會爆炸）")
    st.stop()

# =========================================================================
# 保證條件
# =========================================================================
st.markdown("---")
st.subheader("2️⃣ 設定保證條件")

g1, g2, g3 = st.columns(3)
with g1:
    if_hits = st.slider("若 6 個中獎號有幾個落在池內", 2, 6, 4)
with g2:
    guarantee = st.slider("則保證至少中幾個號", 2, min(if_hits, 6), min(3, if_hits))
with g3:
    max_tickets = st.slider("注數上限", 10, 500, 150, 10)

st.caption(
    f"目標：**若 6 個中獎主號有 {if_hits} 個落在你選的 {len(pool)} 個號碼內，"
    f"保證至少一注命中 {guarantee} 個號**。"
    f"　條件越寬鬆（保證命中數越少）需要的注數越少。"
)

if st.button("🎡 產生包牌方案", use_container_width=True, type="primary"):
    progress = st.progress(0)
    status = st.empty()

    def cb(c, t, m):
        if t > 0:
            progress.progress(min(c / t, 1.0))
        status.text(m)

    with st.spinner("計算覆蓋設計中..."):
        wheel = abbreviated_wheel(
            pool, if_hits=if_hits, guarantee_match=guarantee,
            max_tickets=max_tickets, progress_callback=cb,
        )
    progress.empty()
    status.empty()
    st.session_state["wheel"] = wheel

wheel = st.session_state.get("wheel")

if wheel and sorted(wheel.pool) == sorted(pool):
    st.markdown("---")
    st.subheader("3️⃣ 結果")

    if wheel.verified:
        st.success(f"✅ {wheel.describe()}")
    else:
        st.warning(f"⚠️ {wheel.describe()}")
        st.caption(
            "提高「注數上限」或放寬保證條件可能達成完整保證。"
            "貪婪演算法找到的是可行解，不保證是最小注數解。"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("注數", f"{wheel.n_tickets} 注")
    m2.metric("成本", f"{wheel.cost:,} 元")
    full_n = __import__("math").comb(len(pool), 6)
    m3.metric("全包注數", f"{full_n:,} 注")
    m4.metric("節省", f"{(1 - wheel.n_tickets / full_n) * 100:.1f}%")

    st.caption(
        f"全包這 {len(pool)} 個號碼需要 C({len(pool)},6) = {full_n:,} 注"
        f"（{full_n * TICKET_PRICE:,} 元），"
        f"精簡包牌只要 {wheel.n_tickets} 注即可達成上述保證。"
    )

    tab1, tab2, tab3 = st.tabs(["📋 注單", "🔬 保證驗證", "📊 歷史檢視"])

    with tab1:
        st.dataframe(wheel.to_frame(), use_container_width=True, hide_index=True,
                     height=min(600, 40 + wheel.n_tickets * 35))
        st.download_button(
            "⬇️ 下載注單 CSV",
            wheel.to_frame().to_csv(index=False).encode("utf-8-sig"),
            file_name=f"lottowiz_wheel_{len(pool)}choose{if_hits}guarantee{guarantee}.csv",
            mime="text/csv",
        )

    with tab2:
        from math import comb as _comb
        n_scenarios = _comb(len(pool), if_hits)
        st.markdown(f"""
        **驗證方式**：窮舉池子裡**所有** C({len(pool)}, {if_hits}) = **{n_scenarios:,}** 種
        「中獎號落點」情況，對每一種找出所有注當中的最高命中數，取全域最小值。

        | 項目 | 結果 |
        |---|---|
        | 窮舉情況數 | {n_scenarios:,} |
        | 最差情況命中數 | **{wheel.worst_case_match}** 個號 |
        | 要求的保證 | {guarantee} 個號 |
        | 驗證結果 | {"✅ 所有情況皆達成保證" if wheel.verified else "❌ 存在未達成的情況"} |

        貪婪演算法可能因候選抽樣而漏掉情況，所以本系統**不採信演算法自己的宣稱** ——
        每個「保證」都是暴力驗證過才顯示的。
        """)

    with tab3:
        n_hist = st.slider("套用到最近幾期", 50, min(1000, len(df)), 300, 50)
        with st.spinner("統計中..."):
            ev_hist = evaluate_wheel_on_history(wheel, df, n_periods=n_hist)
        st.dataframe(ev_hist, use_container_width=True, hide_index=True)
        cost_hist = n_hist * wheel.cost
        st.caption(
            f"若過去 {n_hist} 期每期都投注這組包牌，總成本為 {cost_hist:,} 元。"
            "這是事後統計，不代表未來表現 —— 每期開獎獨立。"
        )

        fig = px.bar(
            ev_hist.melt(id_vars="獎項", value_vars=["實際中獎次數", "理論期望次數"],
                         var_name="類別", value_name="次數"),
            x="獎項", y="次數", color="類別", barmode="group",
            title="實際 vs 理論中獎次數",
        )
        st.plotly_chart(fig, use_container_width=True)

# =========================================================================
# 參考表
# =========================================================================
st.markdown("---")
with st.expander("📖 全包注數與成本參考表"):
    st.dataframe(wheel_size_reference(), use_container_width=True, hide_index=True)
    st.caption(
        "「6 個全中的機率」指 6 個中獎主號全部落在池內的機率。"
        "注意池子越大成本上升得比機率快得多 —— 這正是精簡包牌存在的理由。"
    )

st.markdown("---")
st.caption(
    "⚠️ **免責聲明**：包牌降低的是**變異數**，不是提高期望報酬。"
    "保底回報的期望值仍然是負的。要改善期望報酬請看「💰 期望值與分攤優化」頁。"
    "請理性消費，量力而為。"
)

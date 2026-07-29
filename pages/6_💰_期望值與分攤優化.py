"""Page 6: 期望值與分攤優化

這是本專案唯一能真正改善結果的頁面。中獎機率動不了，但「中獎時能分到多少」可以。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.crawler import load_cached_data, has_prize_data
from src.ev import (
    compare_combos_ev, compute_ev, historical_ev_series, next_draw_context,
    simulate_payout_distribution,
)
from src.popularity import (
    fit_popularity_model, optimize_combo, popularity_report, score_combos,
    tier_amplification_report,
)
from src.utils import TICKET_PRICE

st.set_page_config(page_title="期望值與分攤優化 - LottoWiz", page_icon="💰", layout="wide")
st.title("💰 期望值與分攤優化")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

if not has_prize_data(df):
    st.error(
        "目前的資料快取缺少「銷售額」與「各獎項中獎注數」欄位，"
        "分攤模型與期望值計算需要這些資料。\n\n"
        "請回到首頁點擊 **「重新抓取全部資料」**（約需 1~2 分鐘）。"
    )
    st.stop()


@st.cache_resource(show_spinner="正在校準分攤模型...")
def _get_model(n_rows: int):
    return fit_popularity_model(load_cached_data())


@st.cache_data(show_spinner="正在計算下一期彩池狀態...")
def _get_context(n_rows: int):
    return next_draw_context(load_cached_data())


model = _get_model(len(df))
ctx = _get_context(len(df))

st.info(
    "**核心觀念**：大樂透每期獨立，任何方法都無法提高中獎機率。"
    "但頭獎/貳獎/參獎/肆獎是**彩池均分制** —— 選冷門組合不會讓你更容易中，"
    "但中了之後分到的錢更多。這是唯一數學上站得住腳的優化。"
)

# =========================================================================
# 下一期彩池狀態
# =========================================================================
st.markdown("---")
st.subheader("📊 下一期彩池狀態")

c1, c2, c3, c4 = st.columns(4)
c1.metric("頭獎累積獎金", f"{ctx['jackpot_carry'] / 1e8:,.2f} 億")
c2.metric("預估下期彩池", f"{ctx['pools']['jackpot'] / 1e8:,.2f} 億")
c3.metric("預估銷售額", f"{ctx['expected_sales'] / 1e8:,.2f} 億")
c4.metric("預估投注注數", f"{ctx['n_tickets']:,.0f} 注")

sm = ctx["sales_model"]
st.caption(
    f"上一期：第 {ctx['last_draw_term']} 期 ({ctx['last_draw_date']:%Y-%m-%d})　|　"
    f"銷售預測模型：log(銷售額) = {sm['intercept']:.3f} + {sm['slope']:.4f} × 累積獎金(億)，"
    f"R² = {sm['r_squared']:.3f}，以近 {sm['n_obs']} 期擬合。"
    f"累積獎金越高買氣越旺、分攤也越嚴重，忽略這點會高估大獎期的期望值。"
)

# =========================================================================
# 分攤模型
# =========================================================================
st.markdown("---")
st.subheader("🔍 玩家選號偏好（用真實中獎注數校準）")

with st.expander("ℹ️ 這個模型怎麼來的", expanded=False):
    st.markdown(f"""
    台彩 API 每期提供銷售額與 8 個獎項的中獎注數。若玩家均勻隨機選號，
    「實際中獎注數 / 理論期望注數」應該恆為 1。

    實測 {model.n_obs} 期，這個比值能被開出號碼的組合特徵解釋 **R² = {model.r_squared:.3f}**
    —— 玩家選號嚴重偏離均勻。以普獎（中獎人數最多、雜訊最小）擬合，並以年份去趨勢。

    特徵之間彼此共線（總和、≤31 個數、分散度都在描述「號碼偏小」），
    因此下表同時列出 OLS 偏係數與原始邊際相關，偏係數不宜單獨解讀。
    """)

st.dataframe(
    popularity_report(model).style.format({"p 值": "{:.2e}"}),
    use_container_width=True, hide_index=True,
)

st.markdown("**熱門度效應會隨獎項層級放大**")
amp = tier_amplification_report(model)
ca, cb = st.columns([1, 1])
with ca:
    st.dataframe(amp, use_container_width=True, hide_index=True)
with cb:
    plot_df = amp.dropna(subset=["z"])
    fig = px.scatter(
        plot_df, x="主號命中", y="傳導斜率", text="獎項", size="傳導斜率",
        title="命中越多號，熱門度效應複合得越厲害",
    )
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)

st.caption(
    "熱門度大致是「每個號碼的熱門度相乘」，所以命中越多號、效應複合得越厲害。"
    f"頭獎的傳導斜率約 {model.tier_exponents.get('jackpot', 1):.2f}，"
    "代表普獎層級的熱門度差距到頭獎層級會被放大近三倍。"
)

# =========================================================================
# 組合比較
# =========================================================================
st.markdown("---")
st.subheader("⚖️ 組合比較")

PRESETS = {
    "1,2,3,4,5,6（經典圖案組合）": [1, 2, 3, 4, 5, 6],
    "全生日號 3,8,12,18,23,28": [3, 8, 12, 18, 23, 28],
    "中性 7,15,22,29,36,44": [7, 15, 22, 29, 36, 44],
    "全大號 33,35,39,41,44,47": [33, 35, 39, 41, 44, 47],
}

col_l, col_r = st.columns([1, 1])
with col_l:
    picked = st.multiselect("選擇要比較的預設組合", list(PRESETS),
                            default=list(PRESETS))
with col_r:
    custom = st.text_input("自訂組合（6 個號碼，逗號分隔）", "14, 34, 43, 44, 47, 49")

combos, labels = [], []
for k in picked:
    combos.append(PRESETS[k])
    labels.append(k)

if custom.strip():
    try:
        c = sorted({int(x) for x in custom.replace("，", ",").split(",") if x.strip()})
        if len(c) == 6 and all(1 <= n <= 49 for n in c):
            combos.append(c)
            labels.append("自訂組合")
        else:
            st.warning("自訂組合需為 6 個不重複、介於 1~49 的號碼")
    except ValueError:
        st.warning("自訂組合格式有誤")

if combos:
    ev_df = compare_combos_ev(combos, ctx, model)
    st.dataframe(
        ev_df.style.format({"回收率": "{:.1%}", "淨期望值 (元)": "{:+.2f}"}),
        use_container_width=True, hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ev_df["組合"], y=ev_df["淨期望值 (元)"],
        marker_color=np.where(ev_df["淨期望值 (元)"] > 0, "#2ECC71", "#E74C3C"),
        text=[f"{v:+.1f}" for v in ev_df["淨期望值 (元)"]], textposition="auto",
    ))
    fig.add_hline(y=0, line_dash="dash", annotation_text="損益兩平")
    fig.update_layout(title=f"每注淨期望值（票價 {TICKET_PRICE} 元）",
                      xaxis_title="", yaxis_title="淨期望值 (元)")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("查看單一組合的逐獎項明細"):
        which = st.selectbox("選擇組合", ev_df["組合"].tolist())
        row_idx = ev_df.index[ev_df["組合"] == which][0]
        target = [int(x) for x in ev_df.loc[row_idx, "組合"].split(", ")]
        detail, summary = compute_ev(target, ctx, model)
        st.dataframe(
            detail.style.format({
                "中獎機率": "{:.3e}", "每 N 期中一次": "{:,.0f}",
                "分攤倍數": "{:.2f}", "預估同期中獎注數": "{:,.1f}",
                "預估實得金額": "{:,.0f}", "EV 貢獻": "{:.3f}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "「預估實得金額」為扣除 20% 機會中獎所得稅與 0.4% 印花稅後的金額"
            "（單注獎金 ≤ 2,000 元免稅）。彩池均分獎項已用 "
            "E[1/(1+N)] = (1-e^-λ)/λ 計算分攤後的期望值。"
        )

# =========================================================================
# 分攤最低組合搜尋
# =========================================================================
st.markdown("---")
st.subheader("🎯 搜尋分攤倍數最低的組合")

o1, o2, o3 = st.columns(3)
with o1:
    n_out = st.slider("回傳幾組", 1, 20, 5)
with o2:
    n_cand = st.select_slider("搜尋候選數", [20_000, 50_000, 100_000, 300_000],
                              value=100_000)
with o3:
    use_pattern = st.checkbox("納入圖案懲罰", value=True,
                              help="等差數列、同十位段等「整組」層級的熱門效應。"
                                   "此部分為未經資料校準的主觀先驗，刻意設得保守。")

ex1, ex2 = st.columns(2)
with ex1:
    must_inc = st.multiselect("必含號碼", list(range(1, 50)), max_selections=6)
with ex2:
    must_exc = st.multiselect("排除號碼", list(range(1, 50)))

if st.button("🔎 開始搜尋", use_container_width=True):
    try:
        with st.spinner("搜尋中..."):
            best = optimize_combo(
                model, n_combos=n_out, must_include=must_inc or None,
                must_exclude=must_exc or None, n_candidates=n_cand, seed=None,
            )
            best_ev = compare_combos_ev([list(c) for c in best["numbers"]], ctx, model)
        st.success(f"從 {n_cand:,} 組候選中找出分攤倍數最低的 {len(best)} 組")
        merged = best[["combo", "sharing_multiplier", "relative_payout"]].rename(columns={
            "combo": "組合", "sharing_multiplier": "頭獎分攤倍數",
            "relative_payout": "相對可得金額",
        })
        merged = merged.merge(best_ev[["組合", "淨期望值 (元)", "回收率"]], on="組合", how="left")
        st.dataframe(
            merged.style.format({
                "頭獎分攤倍數": "{:.3f}", "相對可得金額": "{:.3f}x",
                "淨期望值 (元)": "{:+.2f}", "回收率": "{:.1%}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "搜尋方式為隨機抽樣候選組合再排序 —— C(49,6)=1,398 萬組全掃在互動式介面下太慢，"
            "但熱門度分佈平滑，抽樣十萬組已足以逼近最優區間。"
        )
    except ValueError as e:
        st.error(str(e))

# =========================================================================
# 歷史期望值
# =========================================================================
st.markdown("---")
st.subheader("📈 歷史各期期望值")

with st.expander("ℹ️ 說明"):
    st.markdown("""
    用該期**實際**的銷售額與彩池，回頭計算「當期買一注中性號碼」的期望值。
    這回答的是「哪些期別比較值得買」—— 而多數時候答案是「不值得」。
    """)

@st.cache_data(show_spinner="計算歷史期望值...")
def _hist(n_rows: int):
    return historical_ev_series(load_cached_data())

hist = _hist(len(df))
pos_n = int((hist["ev_net"] > 0).sum())

h1, h2, h3, h4 = st.columns(4)
h1.metric("期望值中位數", f"{hist['ev'].median():.2f} 元")
h2.metric("回收率中位數", f"{hist['return_rate'].median() * 100:.1f}%")
h3.metric("正期望值期數", f"{pos_n} / {len(hist)}")
h4.metric("正期望值佔比", f"{pos_n / len(hist) * 100:.2f}%")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=hist["draw_date"], y=hist["ev"], mode="lines",
    name="每注期望值", line=dict(width=1),
))
fig.add_hline(y=TICKET_PRICE, line_dash="dash", line_color="red",
              annotation_text=f"票價 {TICKET_PRICE} 元（損益兩平）")
fig.update_layout(title="每注期望值隨時間變化", xaxis_title="開獎日期",
                  yaxis_title="期望值 (元)")
st.plotly_chart(fig, use_container_width=True)

fig2 = px.scatter(
    hist, x="jackpot_pool", y="ev", opacity=0.4,
    labels={"jackpot_pool": "頭獎彩池 (元)", "ev": "每注期望值 (元)"},
    title="累積獎金越高，期望值越好（但仍多半低於票價）",
)
fig2.add_hline(y=TICKET_PRICE, line_dash="dash", line_color="red")
st.plotly_chart(fig2, use_container_width=True)

st.warning(
    f"歷史 {len(hist)} 期中只有 **{pos_n} 期（{pos_n / len(hist) * 100:.1f}%）** 的期望值高於票價。"
    f"整體回收率中位數僅 {hist['return_rate'].median() * 100:.1f}% —— "
    "大樂透的獎金支出率約為銷售額的 55%，長期期望值必然為負。"
)

# =========================================================================
# 報酬分佈模擬
# =========================================================================
st.markdown("---")
st.subheader("🎲 長期投注報酬分佈模擬")

with st.expander("ℹ️ 為什麼「正期望值」不等於「值得買」"):
    st.markdown("""
    期望值是平均數，但樂透的報酬分佈極度偏斜 —— 絕大多數路徑是全輸，
    極少數路徑是天文數字。即使某期期望值為正，中位數結果仍然是虧損。

    這個模擬會實際抽開獎號碼、抽同期中獎人數，算出真實的報酬分佈。
    這才是有意義的蒙地卡羅（舊版的「蒙地卡羅信心分析」只是把輸入機率重新抽樣一次，
    輸出必然收斂回輸入，零資訊增益）。
    """)

s1, s2, s3 = st.columns(3)
with s1:
    sim_draws = st.slider("連續投注期數", 50, 1040, 520, 50,
                          help="大樂透每週二、五開獎，520 期約 5 年")
with s2:
    sim_trials = st.select_slider("模擬路徑數", [500, 1000, 2000, 5000], value=2000)
with s3:
    sim_combo_txt = st.text_input("投注組合", "14, 34, 43, 44, 47, 49", key="sim_combo")

if st.button("▶️ 執行模擬", use_container_width=True):
    try:
        sc = sorted({int(x) for x in sim_combo_txt.replace("，", ",").split(",") if x.strip()})
        if len(sc) != 6:
            st.error("請輸入 6 個不重複號碼")
        else:
            with st.spinner(f"模擬 {sim_trials:,} 條路徑 × {sim_draws} 期..."):
                res = simulate_payout_distribution(
                    [sc], ctx, n_draws=sim_draws, n_trials=sim_trials,
                    popularity_model=model, seed=None,
                )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("投注總成本", f"{res['total_cost']:,.0f} 元")
            m2.metric("平均淨損益", f"{res['mean_net']:+,.0f} 元")
            m3.metric("中位數淨損益", f"{res['median_net']:+,.0f} 元")
            m4.metric("獲利機率", f"{res['p_profit'] * 100:.2f}%")

            fig = px.histogram(
                x=np.clip(res["net"], np.percentile(res["net"], 0.5),
                          np.percentile(res["net"], 99.5)),
                nbins=60, title="淨損益分佈（已截去極端 1% 尾部以利觀察）",
                labels={"x": "淨損益 (元)"},
            )
            fig.add_vline(x=0, line_dash="dash", line_color="red",
                          annotation_text="損益兩平")
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                pd.DataFrame([
                    {"指標": "5% 分位（較差情況）", "數值": f"{res['pct5']:+,.0f} 元"},
                    {"指標": "中位數", "數值": f"{res['median_net']:+,.0f} 元"},
                    {"指標": "95% 分位（較好情況）", "數值": f"{res['pct95']:+,.0f} 元"},
                    {"指標": "整體回收率", "數值": f"{res['return_rate'] * 100:.1f}%"},
                    {"指標": "完全沒中過任何獎的機率", "數值": f"{res['p_lose_all'] * 100:.2f}%"},
                ]),
                use_container_width=True, hide_index=True,
            )
            st.info(
                f"即使選了分攤最低的組合，連買 {sim_draws} 期的獲利機率仍只有 "
                f"**{res['p_profit'] * 100:.2f}%**，中位數結果是虧損 "
                f"{abs(res['median_net']):,.0f} 元。分攤規避能讓虧損少一點，不能讓它變成賺。"
            )
    except ValueError:
        st.error("組合格式有誤")

st.markdown("---")
st.caption(
    "⚠️ **免責聲明**：本頁的分攤模型與期望值計算基於公開的歷史銷售與中獎注數，"
    "屬統計推估，實際結果必然偏離。彩券開獎為獨立隨機事件，本系統無法提高中獎機率。"
    "請理性消費，量力而為。"
)

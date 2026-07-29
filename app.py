"""LottoWiz - 台灣大樂透智慧預測系統 (首頁)"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys

# 確保 src 可以被 import
sys.path.insert(0, str(Path(__file__).parent))

from src.crawler import has_prize_data, load_cached_data, update_data

st.set_page_config(
    page_title="LottoWiz - 台灣大樂透智慧預測系統",
    page_icon="🎰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎰 LottoWiz - 台灣大樂透智慧預測系統")
st.markdown("---")

# 載入資料
df = load_cached_data()

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    ### 歡迎使用 LottoWiz！

    本系統分析台灣大樂透 (Lotto 649) 歷史開獎資料，分成兩個部分：

    **一、隨機性實驗室** — 用嚴謹統計證明彩券不可預測
    - 📊 **歷史資料總覽** — 開獎歷史瀏覽與基礎統計
    - 📈 **統計分析** — 頻率、冷熱、間隔、貝氏、馬可夫等方法（附共線性診斷）
    - 🤖 **機器學習預測** — Logistic Regression、XGBoost、LSTM、Transformer 等
    - 🎯 **綜合預測** — 正交訊號整合，回測一律附隨機基準對照

    **二、期望報酬優化** — 這部分才真的有用
    - 💰 **期望值與分攤優化** — 用真實中獎注數校準玩家選號偏好，找出分攤最低的組合
    - 🎡 **包牌輪盤系統** — 組合設計，提供經暴力驗證的中獎保證
    - 📖 **使用說明** — 方法原理、實測結論與限制
    """)

    st.info(
        "**先說結論**：彩券每期獨立，任何預測方法的期望中獎率都嚴格等於隨機選號 —— "
        "本系統附上完整的檢定與回測讓你自行驗證。"
        "能優化的是 **中獎時能分到多少**（彩池均分制下，冷門組合分攤的人更少），"
        "請見「💰 期望值與分攤優化」頁。"
    )

with col2:
    st.metric("歷史資料筆數", f"{len(df)} 期" if not df.empty else "尚無資料")
    if not df.empty:
        st.metric("資料範圍", f"{df['draw_date'].min().strftime('%Y-%m-%d')} ~ {df['draw_date'].max().strftime('%Y-%m-%d')}")

        if has_prize_data(df):
            n_prize = int(df["sales_amount"].notna().sum())
            st.metric("含獎金資料期數", f"{n_prize} 期")
            st.caption("✅ 分攤模型與期望值計算可用")
        else:
            st.metric("含獎金資料期數", "0 期")
            st.warning(
                "快取為舊版格式，缺少銷售額與各獎項中獎注數。\n\n"
                "「💰 期望值與分攤優化」和分攤規避功能需要這些欄位，"
                "請執行下方的 **重新抓取全部資料**。"
            )

# 資料更新
st.markdown("---")
st.subheader("資料管理")

col_a, col_b = st.columns(2)

with col_a:
    if st.button("🔄 更新資料（增量）", use_container_width=True):
        with st.spinner("正在更新資料..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_cb(current, total, msg):
                if total > 0:
                    progress_bar.progress(current / total)
                status_text.text(msg)

            df = update_data(progress_callback=progress_cb)
            st.success(f"更新完成！共 {len(df)} 期資料")
            st.rerun()

with col_b:
    if st.button("📥 重新抓取全部資料", use_container_width=True):
        with st.spinner("正在抓取全部歷史資料（這可能需要幾分鐘）..."):
            from src.crawler import fetch_all_history, save_to_csv

            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_cb(current, total, msg):
                if total > 0:
                    progress_bar.progress(current / total)
                status_text.text(msg)

            df = fetch_all_history(progress_callback=progress_cb)
            if not df.empty:
                save_to_csv(df)
                st.success(f"抓取完成！共 {len(df)} 期資料")
                st.rerun()
            else:
                st.error("抓取失敗，請檢查網路連線")

# 最新一期開獎結果
if not df.empty:
    st.markdown("---")
    st.subheader("最新一期開獎結果")

    latest = df.iloc[-1]
    col_nums = st.columns(8)
    num_cols = ["num1", "num2", "num3", "num4", "num5", "num6"]
    for i, col_name in enumerate(num_cols):
        with col_nums[i]:
            st.markdown(
                f"<div style='background-color:#FF6B6B;color:white;border-radius:50%;width:60px;height:60px;"
                f"display:flex;align-items:center;justify-content:center;font-size:24px;font-weight:bold;"
                f"margin:auto;'>{int(latest[col_name])}</div>",
                unsafe_allow_html=True,
            )
    with col_nums[6]:
        st.markdown(
            f"<div style='font-size:12px;text-align:center;color:gray;'>特別號</div>"
            f"<div style='background-color:#4ECDC4;color:white;border-radius:50%;width:60px;height:60px;"
            f"display:flex;align-items:center;justify-content:center;font-size:24px;font-weight:bold;"
            f"margin:auto;'>{int(latest['special'])}</div>",
            unsafe_allow_html=True,
        )

    st.caption(f"第 {int(latest['draw_term'])} 期 | 開獎日期：{latest['draw_date'].strftime('%Y-%m-%d')}")

# 免責聲明
st.markdown("---")
st.caption(
    "⚠️ **免責聲明**：本系統僅供學術研究與娛樂參考，不構成任何投注建議。"
    "彩券開獎為獨立隨機事件，歷史資料不能預測未來結果。請理性消費，量力而為。"
)

"""LottoWiz - 台灣大樂透智慧預測系統 (首頁)"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys

# 確保 src 可以被 import
sys.path.insert(0, str(Path(__file__).parent))

from src.crawler import load_cached_data, update_data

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

    本系統整合 **統計分析** 與 **機器學習** 方法，分析台灣大樂透 (Lotto 649) 歷史開獎資料，
    提供號碼預測參考。

    **功能導覽：**
    - 📊 **歷史資料總覽** — 完整的開獎歷史資料瀏覽與基礎統計
    - 📈 **統計分析** — 頻率分析、冷熱號碼、間隔分析、貝氏推論等
    - 🤖 **機器學習預測** — Logistic Regression、XGBoost、LSTM、Transformer 等模型
    - 🎯 **綜合預測** — 所有方法的加權整合預測
    - 📖 **使用說明** — 方法原理與使用指南
    """)

with col2:
    st.metric("歷史資料筆數", f"{len(df)} 期" if not df.empty else "尚無資料")
    if not df.empty:
        st.metric("資料範圍", f"{df['draw_date'].min().strftime('%Y-%m-%d')} ~ {df['draw_date'].max().strftime('%Y-%m-%d')}")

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

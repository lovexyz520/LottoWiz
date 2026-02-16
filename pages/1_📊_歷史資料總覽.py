"""Page 1: 歷史資料總覽"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.crawler import load_cached_data, get_numbers_array
from src.feature_engineering import build_draw_features
from src.utils import NUM_COUNT

st.set_page_config(page_title="歷史資料總覽 - LottoWiz", page_icon="📊", layout="wide")
st.title("📊 歷史資料總覽")

df = load_cached_data()
if df.empty:
    st.warning("尚無資料，請先回首頁抓取資料。")
    st.stop()

# ----- 歷史資料表格 -----
st.subheader("歷史開獎資料")

# 篩選
col1, col2 = st.columns(2)
with col1:
    year_range = st.slider(
        "年份範圍",
        min_value=int(df["draw_date"].dt.year.min()),
        max_value=int(df["draw_date"].dt.year.max()),
        value=(int(df["draw_date"].dt.year.min()), int(df["draw_date"].dt.year.max())),
    )
with col2:
    search_num = st.number_input("搜尋包含號碼", min_value=0, max_value=49, value=0, help="輸入 0 顯示全部")

filtered = df[
    (df["draw_date"].dt.year >= year_range[0]) & (df["draw_date"].dt.year <= year_range[1])
]
if search_num > 0:
    num_cols = ["num1", "num2", "num3", "num4", "num5", "num6", "special"]
    mask = filtered[num_cols].isin([search_num]).any(axis=1)
    filtered = filtered[mask]

display_df = filtered.copy()
display_df["draw_date"] = display_df["draw_date"].dt.strftime("%Y-%m-%d")
st.dataframe(display_df.sort_values("draw_date", ascending=False), use_container_width=True, height=400)
st.caption(f"共 {len(filtered)} 期")

# ----- 號碼頻率長條圖 -----
st.markdown("---")
st.subheader("號碼出現頻率")

numbers_list = get_numbers_array(df)
counts = np.zeros(NUM_COUNT)
for nums in numbers_list:
    for n in nums:
        counts[n - 1] += 1

# 特別號統計
special_counts = np.zeros(NUM_COUNT)
for s in df["special"]:
    special_counts[int(s) - 1] += 1

tab1, tab2 = st.tabs(["主號碼頻率", "特別號頻率"])

with tab1:
    fig = px.bar(
        x=list(range(1, NUM_COUNT + 1)),
        y=counts,
        labels={"x": "號碼", "y": "出現次數"},
        title="主號碼出現次數分佈",
        color=counts,
        color_continuous_scale="RdYlGn",
    )
    fig.update_layout(xaxis_dtick=1)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.bar(
        x=list(range(1, NUM_COUNT + 1)),
        y=special_counts,
        labels={"x": "號碼", "y": "出現次數（特別號）"},
        title="特別號出現次數分佈",
        color=special_counts,
        color_continuous_scale="Viridis",
    )
    fig.update_layout(xaxis_dtick=1)
    st.plotly_chart(fig, use_container_width=True)

# ----- 頻率熱力圖 (按年) -----
st.markdown("---")
st.subheader("號碼出現頻率熱力圖")

heatmap_mode = st.radio("模式", ["按年", "按月"], horizontal=True)

if heatmap_mode == "按年":
    years = sorted(df["draw_date"].dt.year.unique())
    heat_data = np.zeros((len(years), NUM_COUNT))
    for idx, year in enumerate(years):
        year_df = df[df["draw_date"].dt.year == year]
        year_nums = get_numbers_array(year_df)
        for nums in year_nums:
            for n in nums:
                heat_data[idx, n - 1] += 1
    fig = px.imshow(
        heat_data,
        labels=dict(x="號碼", y="年份", color="出現次數"),
        x=list(range(1, NUM_COUNT + 1)),
        y=[str(y) for y in years],
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="各年份號碼出現頻率",
    )
else:
    months = list(range(1, 13))
    heat_data = np.zeros((12, NUM_COUNT))
    for _, row in df.iterrows():
        m = row["draw_date"].month
        num_cols = ["num1", "num2", "num3", "num4", "num5", "num6"]
        for col in num_cols:
            heat_data[m - 1, int(row[col]) - 1] += 1
    fig = px.imshow(
        heat_data,
        labels=dict(x="號碼", y="月份", color="出現次數"),
        x=list(range(1, NUM_COUNT + 1)),
        y=[f"{m}月" for m in months],
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="各月份號碼出現頻率",
    )
st.plotly_chart(fig, use_container_width=True)

# ----- 期別特徵走勢圖 -----
st.markdown("---")
st.subheader("開獎走勢圖")

draw_feats = build_draw_features(df)
draw_feats["draw_date"] = df["draw_date"].values

feature_options = {
    "和值": "sum_value",
    "跨度": "range_span",
    "標準差": "std_value",
    "奇數個數": "odd_count",
    "大號個數": "big_count",
    "連號組數": "consecutive_count",
    "AC值": "ac_value",
    "質數個數": "prime_count",
}

selected_feat = st.selectbox("選擇走勢指標", list(feature_options.keys()))
feat_col = feature_options[selected_feat]

fig = px.line(
    draw_feats,
    x="draw_date",
    y=feat_col,
    title=f"{selected_feat} 歷史走勢",
    labels={"draw_date": "日期", feat_col: selected_feat},
)
fig.update_traces(line_width=1)

# 加上移動平均
window = 20
draw_feats["ma"] = draw_feats[feat_col].rolling(window=window).mean()
fig.add_scatter(x=draw_feats["draw_date"], y=draw_feats["ma"], name=f"{window}期移動平均", line=dict(width=2, color="red"))
st.plotly_chart(fig, use_container_width=True)

# ----- 奇偶比 & 大小比分佈 -----
st.markdown("---")
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("奇偶比分佈")
    odd_counts = draw_feats["odd_count"].value_counts().sort_index()
    fig = px.bar(
        x=[f"{int(k)}奇{6-int(k)}偶" for k in odd_counts.index],
        y=odd_counts.values,
        labels={"x": "奇偶組合", "y": "出現次數"},
        title="奇偶比歷史分佈",
        color=odd_counts.values,
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.subheader("大小比分佈")
    big_counts = draw_feats["big_count"].value_counts().sort_index()
    fig = px.bar(
        x=[f"{int(k)}大{6-int(k)}小" for k in big_counts.index],
        y=big_counts.values,
        labels={"x": "大小組合", "y": "出現次數"},
        title="大小比歷史分佈",
        color=big_counts.values,
        color_continuous_scale="Oranges",
    )
    st.plotly_chart(fig, use_container_width=True)

"""資料抓取模組 - 直接呼叫台灣彩券 API 抓取大樂透歷史資料"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent.parent / "data"
CSV_PATH = DATA_DIR / "lotto649_history.csv"

API_URL = "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/Lotto649Result"


def _fetch_month(year: int, month: int) -> list[dict]:
    """抓取指定西元年月的開獎資料"""
    url = f"{API_URL}?period&month={year}-{month:02d}&pageSize=31"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("content")
        if not content:
            return []

        results = content.get("lotto649Res", [])
        draws = []
        for r in results:
            nums = r["drawNumberSize"]
            draws.append({
                "draw_term": r["period"],
                "draw_date": pd.to_datetime(r["lotteryDate"]).strftime("%Y-%m-%d"),
                "num1": nums[0],
                "num2": nums[1],
                "num3": nums[2],
                "num4": nums[3],
                "num5": nums[4],
                "num6": nums[5],
                "special": nums[6],
            })
        return draws
    except Exception:
        return []


def fetch_all_history(
    start_year: int = 2007,
    start_month: int = 1,
    progress_callback=None,
) -> pd.DataFrame:
    """從指定年月爬取到最新一期

    Args:
        start_year: 起始年 (西元)
        start_month: 起始月
        progress_callback: 進度回調函式，接收 (current, total, message) 參數
    """
    now = datetime.now()
    all_draws = []

    # 建立年月列表
    months = []
    year, month = start_year, start_month
    while year < now.year or (year == now.year and month <= now.month):
        months.append((year, month))
        month += 1
        if month > 12:
            month = 1
            year += 1

    total = len(months)
    for idx, (y, m) in enumerate(months):
        if progress_callback:
            progress_callback(idx, total, f"正在抓取 {y}/{m:02d}...")

        draws = _fetch_month(y, m)
        all_draws.extend(draws)

    if progress_callback:
        progress_callback(total, total, "抓取完成！")

    if not all_draws:
        return pd.DataFrame()

    df = pd.DataFrame(all_draws)
    df["draw_date"] = pd.to_datetime(df["draw_date"])
    df = df.sort_values("draw_date").reset_index(drop=True)
    df = df.drop_duplicates(subset=["draw_term"]).reset_index(drop=True)
    return df


def update_data(progress_callback=None) -> pd.DataFrame:
    """增量更新：載入快取後只抓新月份"""
    cached = load_cached_data()
    if cached.empty:
        df = fetch_all_history(progress_callback=progress_callback)
        if not df.empty:
            save_to_csv(df)
        return df

    last_date = cached["draw_date"].max()
    new_data = fetch_all_history(
        start_year=last_date.year,
        start_month=last_date.month,
        progress_callback=progress_callback,
    )

    if new_data.empty:
        return cached

    combined = pd.concat([cached, new_data], ignore_index=True)
    combined = combined.drop_duplicates(subset=["draw_term"]).reset_index(drop=True)
    combined = combined.sort_values("draw_date").reset_index(drop=True)
    save_to_csv(combined)
    return combined


def load_cached_data() -> pd.DataFrame:
    """載入本地 CSV 快取"""
    if not CSV_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH)
    df["draw_date"] = pd.to_datetime(df["draw_date"])
    return df


def save_to_csv(df: pd.DataFrame) -> None:
    """存為 CSV"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)


def get_numbers_array(df: pd.DataFrame) -> list[list[int]]:
    """取得每期的 6 個號碼 list"""
    num_cols = ["num1", "num2", "num3", "num4", "num5", "num6"]
    return df[num_cols].values.tolist()


def get_all_numbers_with_special(df: pd.DataFrame) -> list[list[int]]:
    """取得每期的 7 個號碼 (含特別號)"""
    num_cols = ["num1", "num2", "num3", "num4", "num5", "num6", "special"]
    return df[num_cols].values.tolist()

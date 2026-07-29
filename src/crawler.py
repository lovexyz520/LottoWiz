"""資料抓取模組 - 直接呼叫台灣彩券 API 抓取大樂透歷史資料

除了開獎號碼，同時抓取「銷售額」與「各獎項中獎注數」。
這兩項是分攤規避 (src/popularity.py) 與期望值計算 (src/ev.py) 的資料來源：
實際中獎注數 / 理論期望注數 = 該組合的相對熱門度，可用來校準玩家選號偏好。
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from .utils import PRIZE_TIERS

DATA_DIR = Path(__file__).parent.parent / "data"
CSV_PATH = DATA_DIR / "lotto649_history.csv"

API_URL = "https://api.taiwanlottery.com/TLCAPIWeB/Lottery/Lotto649Result"

BASE_COLUMNS = [
    "draw_term", "draw_date",
    "num1", "num2", "num3", "num4", "num5", "num6", "special",
]

# 獎金相關欄位（舊版 CSV 沒有這些欄位，載入時會補 NaN）
#   {tier}_winners   該獎項中獎注數
#   {tier}_per_prize 單注獎金
#   {tier}_pool      本期分配到該獎項的獎金
#   {tier}_carry     從前期累積下來的獎金（頭獎沒開出時會滾入）
# 彩池均分獎項的總獎金 = pool + carry，單注獎金 = 總獎金 / 中獎注數。
PRIZE_COLUMNS = ["sales_amount", "total_amount"]
for _key, *_ in PRIZE_TIERS:
    PRIZE_COLUMNS += [
        f"{_key}_winners", f"{_key}_per_prize", f"{_key}_pool", f"{_key}_carry",
    ]

ALL_COLUMNS = BASE_COLUMNS + PRIZE_COLUMNS


class FetchError(RuntimeError):
    """網路或 API 錯誤（與「該月無開獎」區分開）"""


def _fetch_month(year: int, month: int) -> list[dict]:
    """抓取指定西元年月的開獎資料

    Raises:
        FetchError: 網路錯誤或回應格式異常。
                    「該月沒有開獎」會正常回傳 []，不會拋錯 —— 兩者必須區分，
                    否則網路失敗會被當成沒資料而靜默漏期。
    """
    url = f"{API_URL}?period&month={year}-{month:02d}&pageSize=31"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        raise FetchError(f"{year}/{month:02d} 網路請求失敗: {e}") from e
    except ValueError as e:
        raise FetchError(f"{year}/{month:02d} 回應非合法 JSON: {e}") from e

    content = data.get("content")
    if not content:
        return []  # 該月無開獎（例如未來的月份）

    results = content.get("lotto649Res") or []
    draws = []
    for r in results:
        nums = r.get("drawNumberSize") or []
        if len(nums) < 7:
            continue  # 資料不完整，跳過但不當成錯誤

        rec = {
            "draw_term": r["period"],
            "draw_date": pd.to_datetime(r["lotteryDate"]).strftime("%Y-%m-%d"),
            "num1": nums[0], "num2": nums[1], "num3": nums[2],
            "num4": nums[3], "num5": nums[4], "num6": nums[5],
            "special": nums[6],
            "sales_amount": r.get("sellAmount"),
            "total_amount": r.get("totalAmount"),
        }

        # 各獎項的中獎注數、單注獎金、獎金池與累積金額
        for key, _name, _nm, _ns, api_field, _fixed in PRIZE_TIERS:
            assign = r.get(api_field) or {}
            rec[f"{key}_winners"] = assign.get("winnerCount")
            rec[f"{key}_per_prize"] = assign.get("perPrize")
            rec[f"{key}_pool"] = assign.get("prize")
            rec[f"{key}_carry"] = assign.get("lastPrize")

        draws.append(rec)
    return draws


def fetch_all_history(
    start_year: int = 2007,
    start_month: int = 1,
    progress_callback=None,
    strict: bool = False,
) -> pd.DataFrame:
    """從指定年月爬取到最新一期

    Args:
        start_year: 起始年 (西元)
        start_month: 起始月
        progress_callback: 進度回調函式，接收 (current, total, message) 參數
        strict: True 時任何月份抓取失敗就中止；False 時記錄失敗並繼續

    Returns:
        DataFrame。失敗的月份記錄在 df.attrs["failed_months"]。
    """
    now = datetime.now()
    all_draws = []
    failed: list[str] = []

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

        try:
            all_draws.extend(_fetch_month(y, m))
        except FetchError as e:
            if strict:
                raise
            failed.append(f"{y}/{m:02d}")
            if progress_callback:
                progress_callback(idx, total, f"⚠️ {e}")

    if progress_callback:
        msg = "抓取完成！" if not failed else f"抓取完成，但 {len(failed)} 個月份失敗"
        progress_callback(total, total, msg)

    if not all_draws:
        df = pd.DataFrame(columns=ALL_COLUMNS)
        df.attrs["failed_months"] = failed
        return df

    df = pd.DataFrame(all_draws)
    df["draw_date"] = pd.to_datetime(df["draw_date"])
    df = df.sort_values("draw_date").reset_index(drop=True)
    df = df.drop_duplicates(subset=["draw_term"]).reset_index(drop=True)
    df.attrs["failed_months"] = failed
    return df


def update_data(progress_callback=None) -> pd.DataFrame:
    """增量更新：載入快取後只抓新月份

    若快取缺少獎金欄位（舊版 schema），會提示需要重新抓取全部資料。
    """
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
    # 新抓的資料欄位較完整，重複期別時保留後者
    combined = combined.drop_duplicates(subset=["draw_term"], keep="last").reset_index(drop=True)
    combined = combined.sort_values("draw_date").reset_index(drop=True)
    combined.attrs["failed_months"] = new_data.attrs.get("failed_months", [])
    save_to_csv(combined)
    return combined


def load_cached_data() -> pd.DataFrame:
    """載入本地 CSV 快取

    舊版 CSV 只有開獎號碼欄位，缺少的獎金欄位會補成 NaN，
    讓依賴獎金資料的功能可以偵測並提示使用者重新抓取。
    """
    if not CSV_PATH.exists():
        return pd.DataFrame(columns=ALL_COLUMNS)
    df = pd.read_csv(CSV_PATH)
    df["draw_date"] = pd.to_datetime(df["draw_date"])
    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[ALL_COLUMNS]


def has_prize_data(df: pd.DataFrame) -> bool:
    """檢查資料是否包含可用的獎金/中獎注數欄位"""
    if df.empty or "sales_amount" not in df.columns:
        return False
    return df["sales_amount"].notna().sum() > 0


def save_to_csv(df: pd.DataFrame) -> None:
    """存為 CSV"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)


def get_numbers_array(df: pd.DataFrame) -> list[list[int]]:
    """取得每期的 6 個號碼 list"""
    num_cols = ["num1", "num2", "num3", "num4", "num5", "num6"]
    return df[num_cols].astype(int).values.tolist()


def get_all_numbers_with_special(df: pd.DataFrame) -> list[list[int]]:
    """取得每期的 7 個號碼 (含特別號)"""
    num_cols = ["num1", "num2", "num3", "num4", "num5", "num6", "special"]
    return df[num_cols].astype(int).values.tolist()

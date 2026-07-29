"""期望值計算器 —— 每期每注的真實期望報酬

## 這個模組在算什麼

    EV = Σ_各獎項  P(中該獎) x E[實得金額 | 中該獎]  -  票價

三個關鍵細節，少任何一個算出來的 EV 都會偏高：

1. **彩池均分**：頭獎/貳獎/參獎/肆獎的金額取決於同期有多少人中。
   若同期還有 N 位其他中獎者，你分到 1/(1+N)。N 服從 Poisson(λ) 時：

       E[1/(1+N)] = (1 - e^(-λ)) / λ

   這是精確解（見 :func:`expected_share_factor`），不是近似。
   λ 由 src/popularity.py 的分攤模型估出，會隨你選的號碼熱門度變動。

2. **銷售量隨累積獎金暴增**：頭獎累積越高，買的人越多，分攤也越嚴重。
   本模組直接從歷史資料迴歸 log(銷售額) ~ log(累積獎金) 來估計，
   而不是假設銷售量固定 —— 後者會嚴重高估大獎期的 EV。

3. **稅**：中獎金額超過 2,000 元須扣 20% 機會中獎所得稅，另加 0.4% 印花稅。

## 結論會是什麼

大樂透的獎金支出率約為銷售額的 55%，所以長期 EV 必然是負的。
累積獎金很高時 EV 會改善（因為彩池含前期滾入的錢，卻只由本期銷售分攤），
但銷售量同時暴增又會把好處吃掉一部分。這個模組的價值在於**誠實地把數字算出來**，
讓「這期值不值得買」有依據 —— 而多數時候答案是「不值得」。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .crawler import get_numbers_array
from .utils import (
    NUM_COUNT, DRAW_SIZE, TICKET_PRICE, TIER_INFO, PARIMUTUEL_TIERS, match_tier,
)

# 稅率：機會中獎所得稅 20% + 印花稅 0.4%，僅適用於單注獎金 > 2000 元
INCOME_TAX_RATE = 0.20
STAMP_TAX_RATE = 0.004
TAX_THRESHOLD = 2000


def expected_share_factor(lam: float | np.ndarray) -> float | np.ndarray:
    """E[1 / (1 + N)]，其中 N ~ Poisson(lam)

    推導：
        E[1/(1+N)] = Σ_n (1/(1+n)) e^-λ λ^n / n!
                   = (1/λ) Σ_n e^-λ λ^(n+1) / (n+1)!
                   = (1/λ) (e^λ - 1) e^-λ
                   = (1 - e^-λ) / λ

    λ → 0 時極限為 1（沒人跟你分）。這是精確解，不是模擬近似。
    """
    lam = np.asarray(lam, dtype=float)
    out = np.where(
        lam > 1e-9,
        (1.0 - np.exp(-np.clip(lam, 0, 700))) / np.where(lam > 1e-9, lam, 1.0),
        1.0,
    )
    return float(out) if out.ndim == 0 else out


def apply_tax(gross: float | np.ndarray) -> float | np.ndarray:
    """扣除機會中獎所得稅與印花稅（單注獎金 ≤ 2000 元免稅）"""
    gross = np.asarray(gross, dtype=float)
    taxed = gross * (1 - INCOME_TAX_RATE - STAMP_TAX_RATE)
    out = np.where(gross > TAX_THRESHOLD, taxed, gross)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# 從歷史資料估參數
# ---------------------------------------------------------------------------

def allocation_rates(df: pd.DataFrame) -> dict[str, float]:
    """各彩池均分獎項「本期分配獎金 / 銷售額」的中位數

    用中位數而非平均，避免被少數極端期別拉走。
    """
    d = df[df["sales_amount"].notna()]
    rates = {}
    for tier in PARIMUTUEL_TIERS:
        col = f"{tier}_pool"
        if col not in d.columns:
            continue
        pool = pd.to_numeric(d[col], errors="coerce")
        sales = pd.to_numeric(d["sales_amount"], errors="coerce")
        r = (pool / sales).replace([np.inf, -np.inf], np.nan).dropna()
        if len(r):
            rates[tier] = float(r.median())
    return rates


CARRY_UNIT = 1e8  # 以「億元」為單位，數值尺度較穩定


def fit_sales_model(df: pd.DataFrame, window: int = 200) -> dict:
    """迴歸 log(銷售額) ~ 頭獎累積金額（單位：億元）

    累積獎金越高、買氣越旺，分攤也越嚴重。忽略這點會嚴重高估大獎期的 EV。
    實測近 200 期各累積級距的銷售中位數：

        累積 0.25 億 -> 銷售 1.06 億
        累積 1.5  億 -> 銷售 1.19 億
        累積 3    億 -> 銷售 1.58 億
        累積 6    億 -> 銷售 2.24 億   （約 2.1 倍）

    兩個設計選擇：

    1. **用累積金額的「水準值」而非 log1p**：頭獎剛開出的期別 carry=0，
       log1p(0)=0，但正常期別 log1p(carry)≈18 —— 這個巨大的槓桿點會把斜率
       壓平（實測 R² 只有 0.002，斜率 0.002，等於沒擬合到）。
       改用億元水準值後 R² 提升到 0.27，外推值也與實際趨勢吻合。
    2. **只用近期資料**：銷售額有長期趨勢（2007 年中位數 1.55 億、
       2016 年 0.92 億、2026 年 1.27 億），全樣本迴歸的截距會落在歷史平均，
       算出來的下一期銷售嚴重偏低。

    Args:
        window: 使用最近幾期擬合

    Returns:
        {"intercept", "slope", "r_squared", "median_sales", "max_carry", "n_obs"}
    """
    d = df[df["sales_amount"].notna()].reset_index(drop=True)
    d = d.tail(window)
    carry = pd.to_numeric(d.get("jackpot_carry"), errors="coerce") / CARRY_UNIT
    sales = pd.to_numeric(d["sales_amount"], errors="coerce")
    mask = (carry.notna() & sales.notna() & (sales > 0)).to_numpy()

    median_sales = float(sales.median()) if len(sales) else 0.0
    if mask.sum() < 30:
        return {"intercept": np.log(max(median_sales, 1.0)), "slope": 0.0,
                "r_squared": 0.0, "median_sales": median_sales,
                "max_carry": 0.0, "n_obs": int(mask.sum())}

    x = carry.to_numpy()[mask]
    y = np.log(sales.to_numpy()[mask])
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "r_squared": float(1 - (resid @ resid) / ss_tot) if ss_tot > 0 else 0.0,
        "median_sales": median_sales,
        "max_carry": float(x.max()),
        "n_obs": int(mask.sum()),
    }


def predict_sales(sales_model: dict, jackpot_carry: float) -> float:
    """依累積獎金預估下一期銷售額

    外推上限設在觀察過的最大累積金額的 1.25 倍 —— 指數模型往外推很容易失控，
    而累積金額創新高時本來就沒有資料可依據。
    """
    c = max(jackpot_carry, 0.0) / CARRY_UNIT
    cap = sales_model.get("max_carry", 0.0) * 1.25
    if cap > 0:
        c = min(c, cap)
    return float(np.exp(sales_model["intercept"] + sales_model["slope"] * c))


def next_draw_context(df: pd.DataFrame) -> dict:
    """從歷史資料推算「下一期」的彩池狀態

    Returns:
        dict: jackpot_carry / expected_sales / n_tickets / pools / sales_model
    """
    d = df[df["sales_amount"].notna()].reset_index(drop=True)
    if d.empty:
        raise ValueError("資料缺少銷售額欄位，請先在首頁重新抓取全部資料。")

    last = d.iloc[-1]
    rates = allocation_rates(d)
    sales_model = fit_sales_model(d)

    # 各獎項的累積金額：本期若無人中獎，pool + carry 全數滾入下一期
    carries: dict[str, float] = {}
    for tier in PARIMUTUEL_TIERS:
        pool = float(pd.to_numeric(pd.Series([last.get(f"{tier}_pool")]),
                                   errors="coerce").fillna(0).iloc[0])
        carry = float(pd.to_numeric(pd.Series([last.get(f"{tier}_carry")]),
                                    errors="coerce").fillna(0).iloc[0])
        winners = float(pd.to_numeric(pd.Series([last.get(f"{tier}_winners")]),
                                      errors="coerce").fillna(0).iloc[0])
        carries[tier] = (pool + carry) if winners == 0 else 0.0

    expected_sales = predict_sales(sales_model, carries.get("jackpot", 0.0))
    n_tickets = expected_sales / TICKET_PRICE

    # 下一期各獎項總彩池 = 本期新分配 + 滾入的累積
    pools = {t: expected_sales * rates.get(t, 0.0) + carries.get(t, 0.0)
             for t in PARIMUTUEL_TIERS}

    return {
        "last_draw_term": int(last["draw_term"]),
        "last_draw_date": last["draw_date"],
        "jackpot_carry": carries.get("jackpot", 0.0),
        "carries": carries,
        "expected_sales": expected_sales,
        "n_tickets": n_tickets,
        "allocation_rates": rates,
        "pools": pools,
        "sales_model": sales_model,
    }


# ---------------------------------------------------------------------------
# 期望值
# ---------------------------------------------------------------------------

def compute_ev(
    combo,
    context: dict,
    popularity_model=None,
    include_pattern: bool = True,
    apply_taxes: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """計算某一注號碼的期望值

    Args:
        combo: 6 個號碼
        context: :func:`next_draw_context` 的輸出
        popularity_model: src.popularity.PopularityModel。None 表示假設所有人
            均勻隨機選號（分攤倍數一律 1.0）—— 這會低估熱門組合的分攤程度。
        apply_taxes: 是否扣稅

    Returns:
        (逐獎項明細 DataFrame, 彙總 dict)
    """
    combo = sorted(int(n) for n in combo)
    n_tickets = context["n_tickets"]
    pools = context["pools"]

    rows = []
    ev_total = 0.0

    for tier, info in TIER_INFO.items():
        p = info["probability"]

        if popularity_model is not None:
            mult = float(popularity_model.sharing_multiplier(
                [combo], tier=tier, include_pattern=include_pattern)[0])
        else:
            mult = 1.0

        if info["parimutuel"]:
            pool = pools.get(tier, 0.0)
            # 同期其他中獎注數的期望值
            lam = n_tickets * p * mult
            share = expected_share_factor(lam)
            gross = pool * share
        else:
            lam = n_tickets * p * mult
            gross = float(info["fixed_prize"])

        net = float(apply_tax(gross)) if apply_taxes else gross
        contrib = p * net
        ev_total += contrib

        rows.append({
            "獎項": info["name"],
            "條件": f"{info['n_main']} 主號" + (" + 特別號" if info["need_special"] else ""),
            "中獎機率": p,
            "每 N 期中一次": 1 / p if p > 0 else np.inf,
            "分攤倍數": mult,
            "預估同期中獎注數": lam,
            "預估實得金額": net,
            "EV 貢獻": contrib,
        })

    detail = pd.DataFrame(rows)
    summary = {
        "ev_gross": ev_total,
        "ticket_price": TICKET_PRICE,
        "ev_net": ev_total - TICKET_PRICE,
        "return_rate": ev_total / TICKET_PRICE,
        "combo": combo,
        "sharing_multiplier_jackpot": float(detail.loc[0, "分攤倍數"]),
    }
    return detail, summary


def compare_combos_ev(combos, context: dict, popularity_model=None,
                      apply_taxes: bool = True) -> pd.DataFrame:
    """比較多組號碼的期望值"""
    rows = []
    for c in combos:
        _, s = compute_ev(c, context, popularity_model, apply_taxes=apply_taxes)
        rows.append({
            "組合": ", ".join(f"{n:02d}" for n in s["combo"]),
            "頭獎分攤倍數": round(s["sharing_multiplier_jackpot"], 3),
            "期望回收 (元)": round(s["ev_gross"], 2),
            "淨期望值 (元)": round(s["ev_net"], 2),
            "回收率": s["return_rate"],
        })
    return pd.DataFrame(rows).sort_values("淨期望值 (元)", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 報酬分佈模擬（取代原本沒有資訊增益的 monte_carlo_simulation）
# ---------------------------------------------------------------------------

def simulate_payout_distribution(
    combos,
    context: dict,
    n_draws: int = 520,
    n_trials: int = 2000,
    popularity_model=None,
    apply_taxes: bool = True,
    seed: int | None = None,
) -> dict:
    """模擬「持續投注 N 期」的報酬分佈

    這才是有意義的蒙地卡羅：原本的 monte_carlo_simulation 只是把輸入機率
    重新抽樣一次再統計，輸出必然收斂回輸入，零資訊增益。這裡模擬的是
    真正有不確定性的東西 —— 實際開獎、實際分攤人數、實際報酬。

    Args:
        combos: 每期要投注的號碼組合清單（每組 6 個號碼）
        n_draws: 連續投注幾期（大樂透每週二、五開獎，520 期約 5 年）
        n_trials: 模擬幾條路徑

    Returns:
        dict: 總報酬分佈、破產機率、各獎項命中次數等
    """
    rng = np.random.default_rng(seed)
    combos = [sorted(int(n) for n in c) for c in combos]
    n_per_draw = len(combos)
    cost_total = n_per_draw * n_draws * TICKET_PRICE

    n_tickets = context["n_tickets"]
    pools = context["pools"]

    # 預先算好每組號碼在各獎項的 λ（同期其他中獎注數）
    lam_map: dict[int, dict[str, float]] = {}
    for i, c in enumerate(combos):
        lam_map[i] = {}
        for tier, info in TIER_INFO.items():
            mult = 1.0
            if popularity_model is not None:
                mult = float(popularity_model.sharing_multiplier([c], tier=tier)[0])
            lam_map[i][tier] = n_tickets * info["probability"] * mult

    all_numbers = np.arange(1, NUM_COUNT + 1)
    totals = np.zeros(n_trials)
    tier_hits = {t: 0 for t in TIER_INFO}

    for trial in range(n_trials):
        payout = 0.0
        for _ in range(n_draws):
            drawn = rng.choice(all_numbers, size=DRAW_SIZE + 1, replace=False)
            main, special = drawn[:DRAW_SIZE].tolist(), int(drawn[DRAW_SIZE])
            for i, c in enumerate(combos):
                tier = match_tier(c, main, special)
                if tier is None:
                    continue
                tier_hits[tier] += 1
                info = TIER_INFO[tier]
                if info["parimutuel"]:
                    others = rng.poisson(lam_map[i][tier])
                    gross = pools.get(tier, 0.0) / (1 + others)
                else:
                    gross = float(info["fixed_prize"])
                payout += float(apply_tax(gross)) if apply_taxes else gross
        totals[trial] = payout

    net = totals - cost_total
    return {
        "n_draws": n_draws,
        "n_trials": n_trials,
        "n_tickets_per_draw": n_per_draw,
        "total_cost": cost_total,
        "payouts": totals,
        "net": net,
        "mean_net": float(net.mean()),
        "median_net": float(np.median(net)),
        "p_profit": float((net > 0).mean()),
        "p_lose_all": float((totals == 0).mean()),
        "pct5": float(np.percentile(net, 5)),
        "pct95": float(np.percentile(net, 95)),
        "return_rate": float(totals.sum() / (cost_total * n_trials)) if cost_total else 0.0,
        "tier_hits": {TIER_INFO[t]["name"]: v / n_trials for t, v in tier_hits.items()},
    }


def historical_ev_series(df: pd.DataFrame, popularity_model=None) -> pd.DataFrame:
    """逐期回頭算「當期若買一注中性號碼」的期望值

    用來觀察 EV 隨累積獎金的變化，回答「哪些期別比較值得買」。
    使用該期實際的銷售額與實際彩池，不需預測。
    """
    d = df[df["sales_amount"].notna()].reset_index(drop=True)
    nums = get_numbers_array(d)
    sales = pd.to_numeric(d["sales_amount"], errors="coerce").astype(float)
    n_tickets = sales / TICKET_PRICE

    rows = []
    for i in range(len(d)):
        pools = {}
        for tier in PARIMUTUEL_TIERS:
            pool = float(pd.to_numeric(pd.Series([d.iloc[i].get(f"{tier}_pool")]),
                                       errors="coerce").fillna(0).iloc[0])
            carry = float(pd.to_numeric(pd.Series([d.iloc[i].get(f"{tier}_carry")]),
                                        errors="coerce").fillna(0).iloc[0])
            pools[tier] = pool + carry

        ev = 0.0
        for tier, info in TIER_INFO.items():
            p = info["probability"]
            if info["parimutuel"]:
                lam = n_tickets.iloc[i] * p
                gross = pools.get(tier, 0.0) * expected_share_factor(lam)
            else:
                gross = float(info["fixed_prize"])
            ev += p * float(apply_tax(gross))

        rows.append({
            "draw_term": int(d.iloc[i]["draw_term"]),
            "draw_date": d.iloc[i]["draw_date"],
            "jackpot_pool": pools.get("jackpot", 0.0),
            "sales_amount": sales.iloc[i],
            "ev": ev,
            "ev_net": ev - TICKET_PRICE,
            "return_rate": ev / TICKET_PRICE,
            "actual_numbers": nums[i],
        })
    return pd.DataFrame(rows)

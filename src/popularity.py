"""分攤規避模組 —— 用真實中獎注數校準玩家選號偏好

## 為什麼這是唯一能真正改善結果的方向

大樂透每期獨立、機械抽球，任何基於歷史號碼的預測方法期望中獎率都嚴格等於
隨機選號（本專案的 src/backtest.py 附有基準對照可自行驗證）。也就是說：

    EV = P(中獎) x 獎金

P 是常數，動不了。但頭獎/貳獎/參獎/肆獎是**彩池均分制** —— 中獎金額取決於
同期有多少人選了同一組號碼。**選冷門組合不會讓你更容易中，但中了之後分到的錢更多。**
這是唯一數學上站得住腳的優化。

## 資料從哪來

台彩 API 每期提供 `sellAmount`（銷售額）與 8 個獎項的 `winnerCount`。因此：

    實際中獎注數 / 理論期望注數 = 該期開出號碼的相對熱門度

若玩家均勻隨機選號，這個比值應恆為 1。實測 2155 期的普獎比值標準差達 0.088，
且能被開出號碼的組合特徵解釋 **R² = 0.61** —— 玩家選號嚴重偏離均勻。

## 實測到的台灣玩家偏好（2007-2026, n=2155）

以普獎（3 主號，中獎人數最多、雜訊最小）擬合，年份去趨勢後的 OLS：

    變數        係數      t 值      解讀
    n_le12    +0.0403   +15.96   1~12 的號碼超熱門（月份效應）
    n_le31    +0.0096    +4.24   1~31 偏熱門（生日效應）
    spread    -0.0036   -18.08   號碼分散的組合乏人問津
    sum       -0.0007    -6.19   總和越大越冷門
    tail8     +0.0171   +10.15   尾數 8「發」顯著受偏好
    tail4     -0.0067    -3.82   尾數 4「死」顯著被避開
    consec    -0.0075    -4.33   連號被避開

尾數 8 與尾數 4 的係數方向與台灣的吉凶數字文化完全一致，且高度顯著。

## 關鍵：效應會隨獎項層級放大

熱門度大致是「每個號碼的熱門度相乘」，所以命中越多號、效應複合得越厲害。
把普獎擬合出的熱門度拿去解釋更高獎項，實測傳導斜率：

    普獎 (3 主號)   1.00  (基準)
    參獎 (5 主號)   1.90  (t=25.6,  p=1e-126)
    頭獎 (6 主號)   2.98  (z=4.78,  p=1.7e-06,  以 500 注頭獎驗證)

因此普獎層級 0.87x ~ 1.32x 的熱門度差距，到**頭獎**層級會放大成
約 0.66x ~ 2.28x —— **分攤人數差距約 3.5 倍**。

## 限制（務必理解）

1. 模型擬合的是「開出號碼的邊際熱門度」，捕捉不到「特定整組號碼」的效應
   （例如 1-2-3-4-5-6 這種很多人專挑的圖案組合）。因此另外加上
   :func:`pattern_penalty` 的啟發式懲罰，該部分**未經資料校準**，已明確標示。
2. 熱門度是相對值，不改變中獎機率 —— 它只影響「中了之後分到多少」。
3. 即使完全避開分攤，大樂透的期望報酬仍為負（見 src/ev.py）。
   這個模組能做的是讓負的少一點，不是讓它變正。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from .crawler import get_numbers_array
from .utils import NUM_COUNT, DRAW_SIZE, TICKET_PRICE, TIER_INFO

# 擬合熱門度所用的基準獎項：普獎中獎人數最多（平均 5 萬注），Poisson 雜訊最小
BASE_TIER = "normal"

# 要估算熱門度傳導斜率的獎項（中獎人數需足夠多才估得準）
AMPLIFY_TIERS = ["third", "fourth", "fifth", "sixth", "jackpot"]

FEATURE_NAMES = ["n_le31", "n_le12", "sum", "consec", "spread", "tail8", "tail4"]


# ---------------------------------------------------------------------------
# 組合特徵
# ---------------------------------------------------------------------------

def combo_features(combos) -> pd.DataFrame:
    """把號碼組合轉成熱門度特徵

    Args:
        combos: 可迭代的號碼組合，每組 6 個號碼

    Returns:
        DataFrame，欄位為 FEATURE_NAMES
    """
    rows = []
    for c in combos:
        s = sorted(int(n) for n in c)
        rows.append({
            "n_le31": sum(1 for n in s if n <= 31),      # 生日日期
            "n_le12": sum(1 for n in s if n <= 12),      # 生日月份
            "sum": sum(s),
            "consec": sum(1 for i in range(len(s) - 1) if s[i + 1] == s[i] + 1),
            "spread": s[-1] - s[0],
            "tail8": sum(1 for n in s if n % 10 == 8),   # 「發」
            "tail4": sum(1 for n in s if n % 10 == 4),   # 「死」
        })
    return pd.DataFrame(rows, columns=FEATURE_NAMES).astype(float)


def pattern_penalty(combo) -> float:
    """整組號碼的「圖案性」懲罰（啟發式，未經資料校準）

    邊際熱門度模型看不到「整組」層級的效應：等差數列、彩券單上的直線、
    1-2-3-4-5-6 這類組合會被異常多人選中，但它們的個別號碼特徵可能很普通。

    回傳額外的 log 熱門度加項。**這些權重是主觀設定的先驗，不是從資料估出來的**，
    因此刻意設得保守；資料校準的部分請看 PopularityModel。
    """
    s = sorted(int(n) for n in combo)
    penalty = 0.0

    diffs = [s[i + 1] - s[i] for i in range(len(s) - 1)]

    # 等差數列（含全連號 1,2,3,4,5,6）
    if len(set(diffs)) == 1:
        penalty += 0.7 if diffs[0] == 1 else 0.5

    # 全部同尾數 / 只有兩種尾數
    tails = {n % 10 for n in s}
    if len(tails) <= 2:
        penalty += 0.25

    # 全部落在同一個十位段
    if len({(n - 1) // 10 for n in s}) == 1:
        penalty += 0.3

    # 大量連號（3 個以上連續）
    run = best = 1
    for i in range(len(s) - 1):
        run = run + 1 if diffs[i] == 1 else 1
        best = max(best, run)
    if best >= 4:
        penalty += 0.3
    elif best == 3:
        penalty += 0.15

    # 全為 1~9 的個位數（很多人只填小數字）
    if s[-1] <= 9:
        penalty += 0.4

    return penalty


# ---------------------------------------------------------------------------
# 熱門度模型
# ---------------------------------------------------------------------------

@dataclass
class PopularityModel:
    """校準後的玩家選號熱門度模型"""

    coef: pd.Series                  # 特徵係數（含 const）
    tvalues: pd.Series
    pvalues: pd.Series
    r_squared: float
    n_obs: int
    mean_log_pop: float              # 歷史開出組合的平均 log 熱門度（作為 1.0x 基準）
    tier_exponents: dict[str, float] = field(default_factory=dict)
    tier_exponent_se: dict[str, float] = field(default_factory=dict)
    marginal_corr: pd.Series | None = None   # 各特徵與 log(ratio) 的原始相關（供對照）

    # -- 預測 --------------------------------------------------------------

    def log_popularity_features(self, combos) -> np.ndarray:
        """僅由**資料校準**的組合特徵算出的 log 相對熱門度（0 = 歷史平均）"""
        F = combo_features(combos)
        X = np.column_stack([np.ones(len(F)), F[FEATURE_NAMES].to_numpy()])
        beta = np.concatenate([[self.coef["const"]],
                               self.coef[FEATURE_NAMES].to_numpy()])
        return X @ beta - self.mean_log_pop

    def log_popularity(self, combos, include_pattern: bool = True) -> np.ndarray:
        """普獎層級的 log 相對熱門度（0 = 平均熱門度）"""
        lp = self.log_popularity_features(combos)
        if include_pattern:
            lp = lp + np.array([pattern_penalty(c) for c in combos])
        return lp

    def sharing_multiplier(self, combos, tier: str = "jackpot",
                           include_pattern: bool = True) -> np.ndarray:
        """相對分攤倍數：1.0 = 平均，2.0 = 預計要跟兩倍的人分

        傳導斜率（頭獎約 2.98）只套用在**資料校準過**的特徵成分上。
        pattern_penalty 是未校準的主觀先驗，若也乘上 2.98 次方，等於在外推
        之上再外推 —— 例如 1,2,3,4,5,6 會被算成 443x 這種無法辯護的數字。
        因此圖案懲罰以原尺度加入，刻意保守。
        """
        exponent = self.tier_exponents.get(tier, 1.0)
        total = exponent * self.log_popularity_features(combos)
        if include_pattern:
            total = total + np.array([pattern_penalty(c) for c in combos])
        return np.exp(total)

    def expected_cowinners(self, combos, n_tickets: float,
                           tier: str = "jackpot", include_pattern: bool = True) -> np.ndarray:
        """預估同期「其他」中獎注數 λ

        基準期望注數 = 總注數 x 該獎項機率，再乘上分攤倍數。
        """
        base = n_tickets * TIER_INFO[tier]["probability"]
        return base * self.sharing_multiplier(combos, tier, include_pattern)


def _ols(y: np.ndarray, X: np.ndarray, names: list[str]):
    """最小平方法 + 標準誤（避免對 statsmodels 的硬相依）"""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    sigma2 = resid @ resid / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0))
    tvals = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / ss_tot if ss_tot > 0 else 0.0

    from scipy import stats as _st
    pvals = 2 * (1 - _st.t.cdf(np.abs(tvals), dof))

    idx = names
    return (pd.Series(beta, index=idx), pd.Series(se, index=idx),
            pd.Series(tvals, index=idx), pd.Series(pvals, index=idx), float(r2))


def fit_popularity_model(df: pd.DataFrame, base_tier: str = BASE_TIER) -> PopularityModel:
    """從歷史開獎 + 中獎注數擬合玩家熱門度模型

    Args:
        df: 需包含 sales_amount 與各獎項 *_winners 欄位（見 crawler.has_prize_data）
        base_tier: 用來擬合的基準獎項，預設普獎（中獎人數最多、雜訊最小）

    Raises:
        ValueError: 缺少獎金/中獎注數欄位
    """
    if "sales_amount" not in df.columns or df["sales_amount"].notna().sum() == 0:
        raise ValueError(
            "資料缺少銷售額與中獎注數欄位，無法校準分攤模型。"
            "請到首頁執行「重新抓取全部資料」以取得完整欄位。"
        )

    d = df[df["sales_amount"].notna()].reset_index(drop=True)
    nums = get_numbers_array(d)
    n_tickets = d["sales_amount"].astype(float) / TICKET_PRICE
    year = d["draw_date"].dt.year

    F = combo_features(nums)

    def _log_ratio(tier: str) -> pd.Series:
        expected = n_tickets * TIER_INFO[tier]["probability"]
        actual = pd.to_numeric(d[f"{tier}_winners"], errors="coerce").astype(float)
        ratio = (actual / expected).replace([0, np.inf, -np.inf], np.nan)
        return np.log(ratio)

    # 以年份去趨勢：吸收 19 年間銷售結構與玩法的變化，避免時間趨勢混入係數
    lr = _log_ratio(base_tier)
    lr_dt = lr - lr.groupby(year).transform("mean")

    mask = lr_dt.notna().to_numpy()
    y = lr_dt.to_numpy()[mask]
    X = np.column_stack([np.ones(mask.sum()), F.to_numpy()[mask]])
    names = ["const"] + FEATURE_NAMES
    beta, se, tvals, pvals, r2 = _ols(y, X, names)

    # 各特徵的原始（邊際）相關 —— 特徵彼此共線，OLS 偏係數不宜單獨解讀
    marg = pd.Series(
        {c: float(np.corrcoef(F[c].to_numpy()[mask], y)[0, 1]) for c in FEATURE_NAMES}
    )

    # 全樣本的 log 熱門度預測值，作為 1.0x 的基準
    full_pred = np.column_stack([np.ones(len(F)), F.to_numpy()]) @ beta.to_numpy()
    mean_log_pop = float(full_pred[mask].mean())
    centered = full_pred - mean_log_pop

    model = PopularityModel(
        coef=beta, tvalues=tvals, pvalues=pvals,
        r_squared=r2, n_obs=int(mask.sum()),
        mean_log_pop=mean_log_pop, marginal_corr=marg,
    )

    # ---- 估算各獎項的熱門度傳導斜率 ----
    # 熱門度大致隨命中號碼數複合，命中越多號放大越明顯。
    # 用普獎擬合出的 log 熱門度去解釋各獎項的 log(實際/理論)，斜率即為放大倍數。
    model.tier_exponents[base_tier] = 1.0
    model.tier_exponent_se[base_tier] = 0.0

    for tier in AMPLIFY_TIERS:
        col = f"{tier}_winners"
        if col not in d.columns:
            continue
        try:
            if tier == "jackpot":
                # 頭獎中獎注數極少（多為 0 或 1），用 Poisson 迴歸而非 OLS
                exp_j = n_tickets * TIER_INFO["jackpot"]["probability"]
                ok = exp_j.notna().to_numpy() & (exp_j.to_numpy() > 0)
                b, s = _poisson_slope(
                    pd.to_numeric(d[col], errors="coerce").astype(float).to_numpy()[ok],
                    centered[ok],
                    np.log(exp_j.to_numpy()[ok]),
                )
            else:
                lr_t = _log_ratio(tier)
                lr_t = lr_t - lr_t.groupby(year).transform("mean")
                ok = lr_t.notna().to_numpy()
                if ok.sum() < 50:
                    continue
                Xt = np.column_stack([np.ones(ok.sum()), centered[ok]])
                bt, st, *_ = _ols(lr_t.to_numpy()[ok], Xt, ["const", "slope"])
                b, s = float(bt["slope"]), float(st["slope"])
            if np.isfinite(b):
                model.tier_exponents[tier] = float(b)
                model.tier_exponent_se[tier] = float(s)
        except Exception:
            continue

    # 貳獎中獎人數太少、估不準，沿用頭獎的斜率（同為 5~6 主號等級）
    if "second" not in model.tier_exponents:
        model.tier_exponents["second"] = model.tier_exponents.get("jackpot", 1.0)
    if "seventh" not in model.tier_exponents:
        model.tier_exponents["seventh"] = 1.0

    return model


def _poisson_slope(counts: np.ndarray, x: np.ndarray, offset: np.ndarray,
                   n_iter: int = 50) -> tuple[float, float]:
    """單變數 Poisson 迴歸 (log link, 含 offset)，用 IRLS 求解

    回傳 (斜率, 標準誤)。頭獎注數幾乎都是 0 或 1，OLS 不適用。
    """
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2)
    for _ in range(n_iter):
        eta = X @ beta + offset
        mu = np.exp(np.clip(eta, -50, 50))
        W = mu
        z = eta - offset + np.divide(counts - mu, mu, out=np.zeros_like(mu), where=mu > 0)
        XtWX = X.T @ (X * W[:, None])
        XtWz = X.T @ (W * z)
        new = np.linalg.pinv(XtWX) @ XtWz
        if np.allclose(new, beta, atol=1e-10):
            beta = new
            break
        beta = new
    eta = X @ beta + offset
    mu = np.exp(np.clip(eta, -50, 50))
    cov = np.linalg.pinv(X.T @ (X * mu[:, None]))
    return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0)))


# ---------------------------------------------------------------------------
# 選號優化
# ---------------------------------------------------------------------------

def score_combos(model: PopularityModel, combos, tier: str = "jackpot",
                 include_pattern: bool = True) -> pd.DataFrame:
    """為一批組合評分，依分攤倍數由低到高排序"""
    combos = [sorted(int(n) for n in c) for c in combos]
    mult = model.sharing_multiplier(combos, tier=tier, include_pattern=include_pattern)
    F = combo_features(combos)
    out = pd.DataFrame({
        "combo": [", ".join(f"{n:02d}" for n in c) for c in combos],
        "numbers": combos,
        "sharing_multiplier": mult,
        "relative_payout": 1.0 / mult,   # 分攤越少 = 中獎時分到越多
    })
    return pd.concat([out, F], axis=1).sort_values("sharing_multiplier").reset_index(drop=True)


def optimize_combo(
    model: PopularityModel,
    n_combos: int = 5,
    number_probs: np.ndarray | None = None,
    must_include: list[int] | None = None,
    must_exclude: list[int] | None = None,
    n_candidates: int = 200_000,
    tier: str = "jackpot",
    seed: int | None = None,
) -> pd.DataFrame:
    """搜尋分攤倍數最低的號碼組合

    做法是隨機抽樣候選組合再排序 —— C(49,6)=1398 萬組全掃在互動式 UI 下太慢，
    而熱門度分佈平滑，抽樣 20 萬組已足以逼近最優區間。

    Args:
        n_combos: 回傳幾組
        number_probs: 各號碼的權重 (49,)，可接統計/ML 預測結果。None = 均勻。
            注意：既然預測無效，這個參數的作用是讓使用者表達偏好，不是提升中獎率。
        must_include: 必含號碼
        must_exclude: 必排除號碼
        n_candidates: 候選組合抽樣數
        tier: 以哪個獎項的分攤倍數來優化，預設頭獎
    """
    rng = np.random.default_rng(seed)
    must_include = sorted(set(must_include or []))
    must_exclude = set(must_exclude or [])

    if len(must_include) > DRAW_SIZE:
        raise ValueError(f"必含號碼不能超過 {DRAW_SIZE} 個")
    if set(must_include) & must_exclude:
        raise ValueError("必含與必排除號碼有衝突")

    pool = [n for n in range(1, NUM_COUNT + 1)
            if n not in must_exclude and n not in must_include]
    n_pick = DRAW_SIZE - len(must_include)

    if n_pick == 0:
        return score_combos(model, [must_include], tier=tier)
    if len(pool) < n_pick:
        raise ValueError("可用號碼不足以組成一注")

    if number_probs is not None:
        w = np.array([max(float(number_probs[n - 1]), 0.0) for n in pool])
        w = w / w.sum() if w.sum() > 0 else None
    else:
        w = None

    pool_arr = np.array(pool)
    total_possible = len(list(combinations(range(len(pool)), n_pick))) if len(pool) <= 20 else None

    seen: set[tuple[int, ...]] = set()
    if total_possible is not None and total_possible <= n_candidates:
        # 候選空間夠小，直接全掃，保證找到真正最優
        for idx in combinations(range(len(pool)), n_pick):
            seen.add(tuple(sorted(pool_arr[list(idx)].tolist() + must_include)))
    else:
        for _ in range(n_candidates):
            pick = rng.choice(pool_arr, size=n_pick, replace=False, p=w)
            seen.add(tuple(sorted(pick.tolist() + must_include)))

    return score_combos(model, [list(c) for c in seen], tier=tier).head(n_combos)


def popularity_report(model: PopularityModel) -> pd.DataFrame:
    """模型係數報表（同時列出邊際相關，因為特徵彼此共線，偏係數不宜單獨解讀）"""
    rows = []
    labels = {
        "n_le31": "1~31 的個數（生日日期）",
        "n_le12": "1~12 的個數（生日月份）",
        "sum": "號碼總和",
        "consec": "連號對數",
        "spread": "最大最小值差距",
        "tail8": "尾數 8 的個數（發）",
        "tail4": "尾數 4 的個數（死）",
    }
    for f in FEATURE_NAMES:
        rows.append({
            "特徵": labels[f],
            "OLS 係數": round(float(model.coef[f]), 5),
            "t 值": round(float(model.tvalues[f]), 2),
            "p 值": float(model.pvalues[f]),
            "邊際相關": round(float(model.marginal_corr[f]), 3) if model.marginal_corr is not None else np.nan,
            "方向": "越多越熱門" if model.coef[f] > 0 else "越多越冷門",
        })
    return pd.DataFrame(rows)


def tier_amplification_report(model: PopularityModel) -> pd.DataFrame:
    """各獎項的熱門度傳導斜率報表"""
    rows = []
    for tier, exp_ in model.tier_exponents.items():
        if tier not in TIER_INFO:
            continue
        se = model.tier_exponent_se.get(tier, np.nan)
        rows.append({
            "獎項": TIER_INFO[tier]["name"],
            "主號命中": TIER_INFO[tier]["n_main"],
            "傳導斜率": round(exp_, 3),
            "標準誤": round(se, 3) if np.isfinite(se) else np.nan,
            "z": round(exp_ / se, 2) if se and np.isfinite(se) and se > 0 else np.nan,
        })
    return pd.DataFrame(rows).sort_values("主號命中", ascending=False).reset_index(drop=True)

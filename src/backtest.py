"""回測模組 —— 一定要有隨機基準對照

## 為什麼舊版回測會誤導人

舊版回測只顯示「平均命中主號碼 0.77 / 6」。使用者看到會以為模型有效果。
但隨機選 6 個號的期望命中就是 6 x 6/49 = **0.7347** —— 0.77 完全落在雜訊範圍內。
沒有並排的隨機對照組，這個數字只會製造錯覺。

舊版還有三個問題，本模組一併處理：

1. 只回測統計方法，ML 完全沒被回測過。
2. 回測用的權重來自 UI 當前值，使用者可以一直調到數字好看 —— 教科書級的 p-hacking。
   本模組回傳 p 值，讓「調到好看」這件事無所遁形。
3. 期數太少（最多 100 期），標準誤約 0.08，根本無法區分 0.735 和 0.85。

## 本模組提供什麼

* **三條線並排**：策略 / 隨機選號 / 理論期望值，附雙尾 t 檢定
* **獎項分級命中次數**：不只看命中幾個號，還看實際中了哪些獎
* **真實報酬**：用該期實際的獎金池與中獎注數，算出「若當時多買這一注」實際會拿到多少錢
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .crawler import get_numbers_array
from .utils import (
    NUM_COUNT, DRAW_SIZE, TICKET_PRICE, TIER_INFO, match_tier,
)

# 隨機選號的理論期望命中數 = 6 x 6/49
THEORETICAL_HITS = DRAW_SIZE * DRAW_SIZE / NUM_COUNT


@dataclass
class BacktestResult:
    """回測結果"""

    n_periods: int
    n_tickets_per_draw: int
    hits_model: np.ndarray
    hits_random: np.ndarray
    theoretical_hits: float
    tiers_model: dict[str, int] = field(default_factory=dict)
    tiers_random: dict[str, int] = field(default_factory=dict)
    payout_model: float = 0.0
    payout_random: float = 0.0
    cost: float = 0.0
    sharing_multipliers: list[float] = field(default_factory=list)

    # -- 統計檢定 ---------------------------------------------------------

    @property
    def mean_model(self) -> float:
        return float(np.mean(self.hits_model)) if len(self.hits_model) else 0.0

    @property
    def mean_random(self) -> float:
        return float(np.mean(self.hits_random)) if len(self.hits_random) else 0.0

    @property
    def se_model(self) -> float:
        n = len(self.hits_model)
        return float(np.std(self.hits_model, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    def ttest_vs_theory(self) -> tuple[float, float]:
        """單樣本 t 檢定：策略命中數 vs 理論期望值"""
        if len(self.hits_model) < 2:
            return 0.0, 1.0
        t, p = stats.ttest_1samp(self.hits_model, THEORETICAL_HITS)
        return float(t), float(p)

    def ttest_vs_random(self) -> tuple[float, float]:
        """配對 t 檢定：策略 vs 同期的隨機選號"""
        if len(self.hits_model) < 2 or len(self.hits_model) != len(self.hits_random):
            return 0.0, 1.0
        t, p = stats.ttest_rel(self.hits_model, self.hits_random)
        return float(t), float(p)

    def verdict(self, alpha: float = 0.05) -> str:
        t, p = self.ttest_vs_theory()
        if p >= alpha:
            return f"與隨機無異 (p={p:.3f})"
        return (f"顯著{'優於' if self.mean_model > THEORETICAL_HITS else '劣於'}"
                f"隨機 (p={p:.4f})")

    def summary_table(self) -> pd.DataFrame:
        t_th, p_th = self.ttest_vs_theory()
        t_rd, p_rd = self.ttest_vs_random()
        return pd.DataFrame([
            {"項目": "策略平均命中", "數值": f"{self.mean_model:.4f} / 6",
             "備註": f"標準誤 {self.se_model:.4f}"},
            {"項目": "隨機平均命中", "數值": f"{self.mean_random:.4f} / 6",
             "備註": "同期對照組"},
            {"項目": "理論期望值", "數值": f"{THEORETICAL_HITS:.4f} / 6",
             "備註": "6 x 6/49"},
            {"項目": "策略 vs 理論", "數值": f"t={t_th:+.2f}, p={p_th:.3f}",
             "備註": self.verdict()},
            {"項目": "策略 vs 隨機", "數值": f"t={t_rd:+.2f}, p={p_rd:.3f}",
             "備註": "配對檢定"},
            {"項目": "投注成本", "數值": f"{self.cost:,.0f} 元",
             "備註": f"{self.n_periods} 期 x {self.n_tickets_per_draw} 注"},
            {"項目": "策略實際回收", "數值": f"{self.payout_model:,.0f} 元",
             "備註": f"回收率 {self.payout_model / self.cost * 100:.1f}%" if self.cost else ""},
            {"項目": "隨機實際回收", "數值": f"{self.payout_random:,.0f} 元",
             "備註": f"回收率 {self.payout_random / self.cost * 100:.1f}%" if self.cost else ""},
        ])

    def tier_table(self) -> pd.DataFrame:
        rows = []
        for key, info in TIER_INFO.items():
            exp = self.n_periods * self.n_tickets_per_draw * info["probability"]
            rows.append({
                "獎項": info["name"],
                "策略中獎次數": self.tiers_model.get(key, 0),
                "隨機中獎次數": self.tiers_random.get(key, 0),
                "理論期望次數": round(exp, 3),
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 實際獎金
# ---------------------------------------------------------------------------

def _actual_payout(row: pd.Series, tier: str) -> float:
    """若當期多買這一注並中了 tier，實際能拿到多少（稅前）

    彩池均分獎項：你的加入會讓中獎人數 +1，因此 = 總彩池 / (實際中獎注數 + 1)。
    固定獎金獎項：直接給固定金額。
    """
    info = TIER_INFO[tier]
    if not info["parimutuel"]:
        return float(info["fixed_prize"])

    pool = pd.to_numeric(pd.Series([row.get(f"{tier}_pool")]), errors="coerce").fillna(0).iloc[0]
    carry = pd.to_numeric(pd.Series([row.get(f"{tier}_carry")]), errors="coerce").fillna(0).iloc[0]
    winners = pd.to_numeric(pd.Series([row.get(f"{tier}_winners")]), errors="coerce").fillna(0).iloc[0]
    total_pool = float(pool) + float(carry)
    if total_pool <= 0:
        # 舊資料缺欄位時退回用單注獎金
        per = pd.to_numeric(pd.Series([row.get(f"{tier}_per_prize")]), errors="coerce").fillna(0).iloc[0]
        return float(per)
    return total_pool / (float(winners) + 1.0)


# ---------------------------------------------------------------------------
# 核心回測
# ---------------------------------------------------------------------------

def backtest_strategy(
    df: pd.DataFrame,
    strategy_fn,
    n_periods: int = 300,
    n_tickets: int = 1,
    seed: int = 42,
    popularity_model=None,
    progress_callback=None,
) -> BacktestResult:
    """走查式回測：每期只用該期之前的資料做決策

    Args:
        df: 完整歷史資料
        strategy_fn: callable(train_df, n_tickets) -> list[list[int]]
            回傳該期要投注的號碼組合。只會拿到該期之前的資料。
        n_periods: 回測最後幾期
        n_tickets: 每期投注幾注
        seed: 隨機基準組的亂數種子
        popularity_model: 若提供，會記錄每期所選組合的分攤倍數
    """
    numbers_list = get_numbers_array(df)
    specials = pd.to_numeric(df["special"], errors="coerce").astype(int).tolist()
    total = len(numbers_list)

    start = max(total - n_periods, 50)
    actual_periods = total - start
    if actual_periods <= 0:
        raise ValueError("資料期數不足以回測")

    rng = np.random.default_rng(seed)
    all_numbers = np.arange(1, NUM_COUNT + 1)

    hits_model, hits_random = [], []
    tiers_model: dict[str, int] = {}
    tiers_random: dict[str, int] = {}
    payout_model = payout_random = 0.0
    multipliers: list[float] = []

    for idx, t in enumerate(range(start, total)):
        if progress_callback and idx % 5 == 0:
            progress_callback(idx, actual_periods, f"回測第 {idx + 1}/{actual_periods} 期...")

        train_df = df.iloc[:t]
        actual_main = numbers_list[t]
        actual_special = specials[t]
        row = df.iloc[t]

        tickets = strategy_fn(train_df, n_tickets)
        rand_tickets = [
            sorted(rng.choice(all_numbers, size=DRAW_SIZE, replace=False).tolist())
            for _ in range(n_tickets)
        ]

        if popularity_model is not None:
            try:
                multipliers.extend(
                    popularity_model.sharing_multiplier(tickets, tier="jackpot").tolist()
                )
            except Exception:
                pass

        for tk in tickets:
            hits_model.append(len(set(tk) & set(actual_main)))
            tier = match_tier(tk, actual_main, actual_special)
            if tier:
                tiers_model[tier] = tiers_model.get(tier, 0) + 1
                payout_model += _actual_payout(row, tier)

        for tk in rand_tickets:
            hits_random.append(len(set(tk) & set(actual_main)))
            tier = match_tier(tk, actual_main, actual_special)
            if tier:
                tiers_random[tier] = tiers_random.get(tier, 0) + 1
                payout_random += _actual_payout(row, tier)

    if progress_callback:
        progress_callback(actual_periods, actual_periods, "回測完成")

    return BacktestResult(
        n_periods=actual_periods,
        n_tickets_per_draw=n_tickets,
        hits_model=np.array(hits_model),
        hits_random=np.array(hits_random),
        theoretical_hits=THEORETICAL_HITS,
        tiers_model=tiers_model,
        tiers_random=tiers_random,
        payout_model=payout_model,
        payout_random=payout_random,
        cost=actual_periods * n_tickets * TICKET_PRICE,
        sharing_multipliers=multipliers,
    )


# ---------------------------------------------------------------------------
# 現成策略
# ---------------------------------------------------------------------------

def make_statistical_strategy(momentum: float = 0.0, gap_weight: float = 0.0,
                              baseline_weight: float = 0.0, strength: float = 1.0):
    """統計綜合評分策略（取機率最高的 6 個號）"""
    from .statistical_analysis import composite_score

    def _fn(train_df, n_tickets):
        sc = composite_score(train_df, momentum=momentum, gap_weight=gap_weight,
                             baseline_weight=baseline_weight, strength=strength)
        ranked = sc.sort_values("composite_score", ascending=False)["number"].tolist()
        return [sorted(ranked[i * DRAW_SIZE:(i + 1) * DRAW_SIZE]) for i in range(n_tickets)]

    return _fn


def make_random_strategy(seed: int = 0):
    """純隨機選號（作為對照或健全性檢查）"""
    rng = np.random.default_rng(seed)

    def _fn(train_df, n_tickets):
        return [sorted(rng.choice(np.arange(1, NUM_COUNT + 1), size=DRAW_SIZE,
                                  replace=False).tolist()) for _ in range(n_tickets)]

    return _fn


def make_ml_strategy(refit_every: int = 50, model_params: dict | None = None,
                     n_splits: int = 2):
    """ML ensemble 策略

    每期重訓練太慢（單次訓練約數秒 x 數百期），因此每 refit_every 期重訓一次，
    中間期別沿用最近一次訓練好的模型重新算特徵預測。這是 walk-forward 的標準做法。
    """
    from .ml_models import train_traditional_models, ensemble_predictions

    state = {"last_fit": -10 ** 9, "probs": None}

    def _fn(train_df, n_tickets):
        n = len(train_df)
        if n - state["last_fit"] >= refit_every or state["probs"] is None:
            results = train_traditional_models(
                train_df, model_params=model_params or {"enable_svm": False},
                n_splits=n_splits,
            )
            state["probs"] = ensemble_predictions(results)
            state["last_fit"] = n
        probs = state["probs"]
        ranked = (np.argsort(probs)[::-1] + 1).tolist()
        return [sorted(ranked[i * DRAW_SIZE:(i + 1) * DRAW_SIZE]) for i in range(n_tickets)]

    return _fn


def make_popularity_strategy(popularity_model, n_candidates: int = 20_000,
                             seed: int | None = None):
    """分攤規避策略：挑預估分攤倍數最低的組合

    這個策略**不會提高命中率**（回測會顯示它與隨機無異，這是預期結果），
    它改善的是「中獎時能分到多少」。要看它的價值請看 sharing_multipliers。
    """
    from .popularity import optimize_combo

    def _fn(train_df, n_tickets):
        best = optimize_combo(popularity_model, n_combos=n_tickets,
                              n_candidates=n_candidates, seed=seed)
        return [list(c) for c in best["numbers"]]

    return _fn


def compare_strategies(
    df: pd.DataFrame,
    strategies: dict,
    n_periods: int = 300,
    n_tickets: int = 1,
    seed: int = 42,
    popularity_model=None,
    progress_callback=None,
) -> pd.DataFrame:
    """並排比較多個策略，附統計檢定與多重比較校正

    **為什麼一定要做 Bonferroni 校正**：同時測試 k 個策略時，就算全部都無效，
    至少有一個 p < 0.05 的機率是 1-(1-0.05)^k —— 測 5 個策略就有 23%。

    本專案實測過一個真實案例：「追熱號」策略在 400 期回測拿到 p=0.004，
    看起來像是找到訊號了。但把期數拉長：

        200 期  -> p=0.189
        400 期  -> p=0.004   <- 看起來顯著
        800 期  -> p=0.016
        1500 期 -> p=0.435
        2000 期 -> p=0.294

    再換 6 種觀察窗口在 1500 期下重跑，p 值介於 0.21~0.999 全部不顯著，
    平均命中數全部貼著理論值 0.7347。那個 p=0.004 純粹是挑期數挑出來的。
    """
    rows = []
    total = len(strategies)
    for i, (name, fn) in enumerate(strategies.items()):
        def cb(c, t, m, _i=i, _n=name):
            if progress_callback:
                progress_callback(_i * 100 + int(c / max(t, 1) * 100), total * 100,
                                  f"[{_n}] {m}")

        res = backtest_strategy(df, fn, n_periods=n_periods, n_tickets=n_tickets,
                                seed=seed, popularity_model=popularity_model,
                                progress_callback=cb)
        t_th, p_th = res.ttest_vs_theory()
        rows.append({
            "策略": name,
            "平均命中": round(res.mean_model, 4),
            "標準誤": round(res.se_model, 4),
            "vs 理論 p 值": round(p_th, 4),
            "_p_raw": p_th,
            "平均分攤倍數": (round(float(np.mean(res.sharing_multipliers)), 3)
                       if res.sharing_multipliers else np.nan),
            "實際回收率": (round(res.payout_model / res.cost, 3) if res.cost else np.nan),
        })

    out = pd.DataFrame(rows)
    # Bonferroni 校正：同時測 k 個策略，門檻要除以 k
    k = max(len(strategies), 1)
    out["校正後 p 值"] = (out["_p_raw"] * k).clip(upper=1.0).round(4)
    out["結論"] = np.where(
        out["校正後 p 值"] < 0.05,
        "顯著（校正後仍成立）",
        "與隨機無異",
    )
    return out.drop(columns=["_p_raw"])

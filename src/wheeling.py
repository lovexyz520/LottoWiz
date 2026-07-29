"""包牌輪盤系統 (Wheeling / Covering Design)

## 這是整個專案唯一能寫出「保證」兩個字的功能

預測做不到的事，組合設計做得到。輪盤系統的命題是：

    從 N 個號碼的池子裡挑出 K 注，使得「若 6 個中獎主號有 m 個落在池子內，
    則這 K 注中**必定**至少有一注命中 t 個號」。

這在數學上是 **covering design** C(N, 6, t, m) 問題。它**不會提高中獎機率** ——
6 個中獎號是否落在你的池子裡，機率完全由運氣決定。它做的是：

* 把小獎的變異數壓低，讓「池子猜對了卻什麼都沒中」不會發生
* 用遠少於全包的注數，換取確定的保底回報

例如 12 個號碼全包要 C(12,6) = 924 注 (46,200 元)，但若只要求
「6 中有 4 個在池內就保證中一組 4 星」，用貪婪法通常 20 注上下就夠。

## 誠實聲明

* 貪婪演算法找到的是**可行解**，不保證是**最小**注數解。已知最優解請查
  La Jolla Covering Repository。本模組的 :func:`verify_guarantee` 會用暴力法
  窮舉所有 C(N, m) 種情況實際驗證，**沒驗證過的保證不會回報給使用者**。
* 保底回報的期望值仍然是負的。包牌降低的是變異數，不是提高期望報酬。
  要改善期望報酬請看 src/popularity.py 的分攤規避。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from .utils import NUM_COUNT, DRAW_SIZE, TICKET_PRICE, TIER_INFO, match_tier

# 池子上限：C(24,6) 已有 13 萬組，再大在互動式 UI 下不切實際
MAX_POOL_SIZE = 24


@dataclass
class Wheel:
    """一組包牌方案"""

    pool: list[int]
    tickets: list[list[int]]
    if_hits: int              # 假設 6 個中獎號有幾個落在池內
    guarantee_match: int      # 則保證至少中幾個號
    verified: bool            # 是否已用暴力法驗證通過
    worst_case_match: int     # 實際驗證出的最差情況命中數
    coverage: float           # 達成保證的情況佔比（verified=True 時為 1.0）

    @property
    def n_tickets(self) -> int:
        return len(self.tickets)

    @property
    def cost(self) -> int:
        return self.n_tickets * TICKET_PRICE

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "注序": range(1, len(self.tickets) + 1),
            "號碼": [", ".join(f"{n:02d}" for n in t) for t in self.tickets],
        })

    def describe(self) -> str:
        if self.verified:
            return (f"{self.n_tickets} 注（{self.cost:,} 元）："
                    f"若 6 個中獎號有 {self.if_hits} 個落在這 {len(self.pool)} 個號碼內，"
                    f"**保證**至少一注中 {self.guarantee_match} 個號")
        return (f"{self.n_tickets} 注（{self.cost:,} 元）：未達成完整保證，"
                f"最差情況只中 {self.worst_case_match} 個號，"
                f"達成率 {self.coverage * 100:.1f}%")


# ---------------------------------------------------------------------------
# 全包
# ---------------------------------------------------------------------------

def full_wheel(pool: list[int]) -> Wheel:
    """全包：池子裡所有 C(N,6) 種組合

    若 6 個中獎號全部落在池內，必中頭獎。注數隨 N 爆炸成長：
        N=10 -> 210 注     N=12 -> 924 注     N=15 -> 5,005 注
        N=18 -> 18,564 注  N=20 -> 38,760 注
    """
    pool = sorted(set(int(n) for n in pool))
    _validate_pool(pool)
    tickets = [list(c) for c in combinations(pool, DRAW_SIZE)]
    return Wheel(pool=pool, tickets=tickets, if_hits=DRAW_SIZE,
                 guarantee_match=DRAW_SIZE, verified=True,
                 worst_case_match=DRAW_SIZE, coverage=1.0)


def _validate_pool(pool: list[int]) -> None:
    if len(pool) < DRAW_SIZE:
        raise ValueError(f"號碼池至少要 {DRAW_SIZE} 個號碼")
    if len(pool) > MAX_POOL_SIZE:
        raise ValueError(f"號碼池最多 {MAX_POOL_SIZE} 個號碼（再大注數會爆炸）")
    if any(n < 1 or n > NUM_COUNT for n in pool):
        raise ValueError(f"號碼必須在 1~{NUM_COUNT} 之間")


# ---------------------------------------------------------------------------
# 精簡包牌（covering design，貪婪法）
# ---------------------------------------------------------------------------

def abbreviated_wheel(
    pool: list[int],
    if_hits: int = 4,
    guarantee_match: int = 4,
    max_tickets: int = 100,
    n_candidates: int = 4000,
    seed: int | None = 0,
    progress_callback=None,
) -> Wheel:
    """精簡包牌：用貪婪集合覆蓋找出滿足保證的最少注數

    Args:
        pool: 號碼池
        if_hits: 假設 6 個中獎主號有幾個落在池內
        guarantee_match: 則保證至少一注命中幾個號
        max_tickets: 注數上限（達到上限仍未完全覆蓋時會回報實際達成率）
        n_candidates: 候選注數上限。池子大時全枚舉 C(N,6) 太慢，改為隨機抽樣。
            抽樣會讓解變差（注數變多），但保證的正確性由 verify_guarantee 把關。

    Returns:
        Wheel。`verified` 欄位代表保證是否經暴力驗證通過。
    """
    pool = sorted(set(int(n) for n in pool))
    _validate_pool(pool)

    if guarantee_match > if_hits:
        raise ValueError("保證命中數不能大於落在池內的號碼數")
    if if_hits > DRAW_SIZE:
        raise ValueError(f"落在池內的號碼數不能超過 {DRAW_SIZE}")
    if guarantee_match > DRAW_SIZE:
        raise ValueError(f"保證命中數不能超過 {DRAW_SIZE}")

    N = len(pool)
    idx = np.arange(N)

    # 要覆蓋的情況：池子裡所有 if_hits 個號碼的子集
    scenarios = list(combinations(idx, if_hits))
    S = np.zeros((len(scenarios), N), dtype=np.int8)
    for i, s in enumerate(scenarios):
        S[i, list(s)] = 1

    # 候選注：池子裡所有 6 個號碼的組合（太多則抽樣）
    total_tickets = comb(N, DRAW_SIZE)
    rng = np.random.default_rng(seed)
    if total_tickets <= n_candidates:
        cand = [list(c) for c in combinations(idx, DRAW_SIZE)]
    else:
        seen = set()
        while len(seen) < n_candidates:
            seen.add(tuple(sorted(rng.choice(N, size=DRAW_SIZE, replace=False).tolist())))
        cand = [list(c) for c in seen]

    T = np.zeros((len(cand), N), dtype=np.int8)
    for i, c in enumerate(cand):
        T[i, c] = 1

    # covers[i, j] = 第 i 注是否讓第 j 種情況達成保證
    inter = T @ S.T                       # (n_cand, n_scenarios) 交集大小
    covers = (inter >= guarantee_match)

    # ---- 貪婪集合覆蓋 ----
    uncovered = np.ones(len(scenarios), dtype=bool)
    chosen: list[int] = []
    for step in range(max_tickets):
        if not uncovered.any():
            break
        gains = covers[:, uncovered].sum(axis=1)
        best = int(np.argmax(gains))
        if gains[best] == 0:
            break
        chosen.append(best)
        uncovered &= ~covers[best]
        if progress_callback:
            done = len(scenarios) - int(uncovered.sum())
            progress_callback(done, len(scenarios),
                              f"已選 {len(chosen)} 注，覆蓋 {done}/{len(scenarios)} 種情況")

    tickets = [sorted(pool[i] for i in cand[c]) for c in chosen]
    coverage = 1.0 - float(uncovered.mean()) if len(scenarios) else 1.0

    # ---- 一律以暴力法實際驗證，不採信演算法自己的宣稱 ----
    verified, worst = verify_guarantee(tickets, pool, if_hits, guarantee_match)

    return Wheel(pool=pool, tickets=tickets, if_hits=if_hits,
                 guarantee_match=guarantee_match, verified=verified,
                 worst_case_match=worst, coverage=coverage)


def verify_guarantee(
    tickets: list[list[int]], pool: list[int], if_hits: int, guarantee_match: int
) -> tuple[bool, int]:
    """暴力驗證保證是否成立

    窮舉池子裡**所有** C(N, if_hits) 種「中獎號落點」情況，對每一種找出
    所有注當中的最高命中數，取全域最小值即為最差情況。

    這是本模組唯一有資格宣稱「保證」的依據 —— 貪婪法可能因候選抽樣而漏掉情況，
    所以絕不採信演算法自己的宣稱。

    Returns:
        (是否所有情況都達成保證, 最差情況的命中數)
    """
    if not tickets:
        return False, 0

    pool = sorted(set(int(n) for n in pool))
    pos = {n: i for i, n in enumerate(pool)}
    N = len(pool)

    T = np.zeros((len(tickets), N), dtype=np.int8)
    for i, t in enumerate(tickets):
        for n in t:
            if n in pos:
                T[i, pos[n]] = 1

    worst = DRAW_SIZE
    for s in combinations(range(N), if_hits):
        v = np.zeros(N, dtype=np.int8)
        v[list(s)] = 1
        best_for_scenario = int((T @ v).max())
        worst = min(worst, best_for_scenario)
        if worst < guarantee_match and worst == 0:
            break

    return bool(worst >= guarantee_match), int(worst)


# ---------------------------------------------------------------------------
# 評估
# ---------------------------------------------------------------------------

def evaluate_wheel_on_history(wheel: Wheel, df: pd.DataFrame,
                              n_periods: int | None = None) -> pd.DataFrame:
    """把這組包牌套到歷史開獎上，統計實際會中哪些獎

    注意這是「若過去每期都投注同一組包牌」的結果，屬於事後統計，
    不代表未來表現 —— 每期開獎獨立。
    """
    from .crawler import get_numbers_array

    nums = get_numbers_array(df)
    specials = pd.to_numeric(df["special"], errors="coerce").astype(int).tolist()
    if n_periods:
        nums, specials = nums[-n_periods:], specials[-n_periods:]

    counts = {k: 0 for k in TIER_INFO}
    for main, sp in zip(nums, specials):
        for t in wheel.tickets:
            tier = match_tier(t, main, sp)
            if tier:
                counts[tier] += 1

    n_draws = len(nums)
    rows = []
    for k, info in TIER_INFO.items():
        exp = n_draws * wheel.n_tickets * info["probability"]
        rows.append({
            "獎項": info["name"],
            "實際中獎次數": counts[k],
            "理論期望次數": round(exp, 3),
        })
    return pd.DataFrame(rows)


def wheel_size_reference() -> pd.DataFrame:
    """常見包牌規格的注數與成本參考表"""
    rows = []
    for n in [7, 8, 9, 10, 12, 15, 18, 20]:
        k = comb(n, DRAW_SIZE)
        rows.append({
            "號碼池大小": n,
            "全包注數": k,
            "全包成本": f"{k * TICKET_PRICE:,} 元",
            "6 個全中的機率": f"1 / {comb(NUM_COUNT, DRAW_SIZE) / k:,.0f}",
        })
    return pd.DataFrame(rows)

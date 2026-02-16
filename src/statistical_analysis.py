"""統計分析預測模組"""

import numpy as np
import pandas as pd
from scipy import stats

from .utils import NUM_COUNT, DRAW_SIZE
from .crawler import get_numbers_array


def frequency_analysis(df: pd.DataFrame, last_n: int | None = None) -> pd.DataFrame:
    """頻率分析：各號碼歷史/近期出現頻率"""
    numbers_list = get_numbers_array(df)
    if last_n:
        numbers_list = numbers_list[-last_n:]
    total = len(numbers_list)

    counts = np.zeros(NUM_COUNT)
    for nums in numbers_list:
        for n in nums:
            counts[n - 1] += 1

    freq = counts / total if total > 0 else counts
    expected = DRAW_SIZE / NUM_COUNT

    result = pd.DataFrame({
        "number": range(1, NUM_COUNT + 1),
        "count": counts.astype(int),
        "frequency": freq,
        "expected": expected,
        "deviation": freq - expected,
    })
    result = result.sort_values("frequency", ascending=False).reset_index(drop=True)
    return result


def hot_cold_analysis(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """熱門/冷門號碼分析"""
    numbers_list = get_numbers_array(df)
    recent = numbers_list[-window:] if len(numbers_list) >= window else numbers_list
    total_recent = len(recent)

    counts = np.zeros(NUM_COUNT)
    for nums in recent:
        for n in nums:
            counts[n - 1] += 1

    freq = counts / total_recent if total_recent > 0 else counts
    avg = DRAW_SIZE / NUM_COUNT

    result = pd.DataFrame({
        "number": range(1, NUM_COUNT + 1),
        "recent_count": counts.astype(int),
        "recent_freq": freq,
        "status": ["熱門" if f > avg * 1.2 else "冷門" if f < avg * 0.5 else "普通" for f in freq],
        "score": freq / avg,
    })
    return result.sort_values("score", ascending=False).reset_index(drop=True)


def gap_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """間隔分析：基於歷史間隔分佈計算「到期」機率"""
    numbers_list = get_numbers_array(df)
    total = len(numbers_list)

    records = []
    for num in range(1, NUM_COUNT + 1):
        appeared = [i for i, nums in enumerate(numbers_list) if num in nums]

        if len(appeared) >= 2:
            gaps = [appeared[j] - appeared[j - 1] for j in range(1, len(appeared))]
            avg_gap = np.mean(gaps)
            std_gap = np.std(gaps)
            current_gap = total - 1 - appeared[-1] if appeared else total

            # 用 CDF 估算到期機率
            if std_gap > 0:
                due_prob = stats.norm.cdf(current_gap, loc=avg_gap, scale=std_gap)
            else:
                due_prob = 1.0 if current_gap >= avg_gap else 0.0
        else:
            avg_gap = total / 2
            std_gap = 0
            current_gap = total - 1 - appeared[-1] if appeared else total
            due_prob = 0.5

        records.append({
            "number": num,
            "current_gap": current_gap,
            "avg_gap": round(avg_gap, 2),
            "gap_std": round(std_gap, 2),
            "due_probability": round(due_prob, 4),
        })

    return pd.DataFrame(records).sort_values("due_probability", ascending=False).reset_index(drop=True)


def bayesian_analysis(df: pd.DataFrame, prior_alpha: float = 1, prior_beta: float = 1) -> pd.DataFrame:
    """貝氏推論：Beta 分佈先驗 → 後驗機率"""
    numbers_list = get_numbers_array(df)
    total = len(numbers_list)

    counts = np.zeros(NUM_COUNT)
    for nums in numbers_list:
        for n in nums:
            counts[n - 1] += 1

    records = []
    for num in range(1, NUM_COUNT + 1):
        alpha_post = prior_alpha + counts[num - 1]
        beta_post = prior_beta + (total - counts[num - 1])
        posterior_mean = alpha_post / (alpha_post + beta_post)
        posterior_var = (alpha_post * beta_post) / ((alpha_post + beta_post) ** 2 * (alpha_post + beta_post + 1))

        records.append({
            "number": num,
            "appearances": int(counts[num - 1]),
            "alpha_post": round(alpha_post, 2),
            "beta_post": round(beta_post, 2),
            "posterior_mean": round(posterior_mean, 6),
            "posterior_std": round(np.sqrt(posterior_var), 6),
            "ci_lower": round(stats.beta.ppf(0.025, alpha_post, beta_post), 6),
            "ci_upper": round(stats.beta.ppf(0.975, alpha_post, beta_post), 6),
        })

    return pd.DataFrame(records).sort_values("posterior_mean", ascending=False).reset_index(drop=True)


def markov_chain_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """馬可夫鏈：號碼的狀態轉移 (出現→未出現)

    Returns:
        (result_df, transition_matrix_per_number)
    """
    numbers_list = get_numbers_array(df)
    total = len(numbers_list)

    records = []
    all_transitions = []

    for num in range(1, NUM_COUNT + 1):
        # 狀態序列: 1=出現, 0=未出現
        states = [1 if num in nums else 0 for nums in numbers_list]

        # 2x2 轉移矩陣
        trans = np.zeros((2, 2))
        for i in range(1, len(states)):
            trans[states[i - 1], states[i]] += 1

        # 轉為機率
        for s in range(2):
            row_sum = trans[s].sum()
            if row_sum > 0:
                trans[s] /= row_sum

        # 最新狀態 → 下期出現機率
        last_state = states[-1] if states else 0
        next_prob = trans[last_state, 1]

        records.append({
            "number": num,
            "last_state": "出現" if last_state == 1 else "未出現",
            "p_appear_after_appear": round(trans[1, 1], 4),
            "p_appear_after_absent": round(trans[0, 1], 4),
            "next_appear_prob": round(next_prob, 4),
        })
        all_transitions.append(trans)

    result = pd.DataFrame(records).sort_values("next_appear_prob", ascending=False).reset_index(drop=True)
    return result, np.array(all_transitions)


def poisson_analysis(df: pd.DataFrame, recent_n: int = 50) -> pd.DataFrame:
    """泊松分佈分析"""
    numbers_list = get_numbers_array(df)
    recent = numbers_list[-recent_n:] if len(numbers_list) >= recent_n else numbers_list
    total_recent = len(recent)

    counts = np.zeros(NUM_COUNT)
    for nums in recent:
        for n in nums:
            counts[n - 1] += 1

    records = []
    for num in range(1, NUM_COUNT + 1):
        lam = counts[num - 1] / total_recent if total_recent > 0 else 0
        # P(X >= 1) = 1 - P(X=0) = 1 - e^(-lambda)
        prob_appear = 1 - stats.poisson.pmf(0, lam) if lam > 0 else 0

        records.append({
            "number": num,
            "lambda": round(lam, 4),
            "prob_appear": round(prob_appear, 4),
            "recent_count": int(counts[num - 1]),
        })

    return pd.DataFrame(records).sort_values("prob_appear", ascending=False).reset_index(drop=True)


def monte_carlo_simulation(
    probabilities: np.ndarray,
    n_simulations: int = 10000,
    draw_size: int = DRAW_SIZE,
) -> pd.DataFrame:
    """蒙地卡羅模擬

    Args:
        probabilities: 49 個號碼的機率 (index 0 = 號碼 1)
        n_simulations: 模擬次數
        draw_size: 每次抽幾個號碼

    Returns:
        各號碼被選中的次數 & 比例
    """
    probs = probabilities / probabilities.sum()
    counts = np.zeros(NUM_COUNT)

    for _ in range(n_simulations):
        chosen = np.random.choice(NUM_COUNT, size=draw_size, replace=False, p=probs)
        counts[chosen] += 1

    result = pd.DataFrame({
        "number": range(1, NUM_COUNT + 1),
        "sim_count": counts.astype(int),
        "sim_freq": counts / n_simulations,
        "input_prob": probabilities,
    })
    return result.sort_values("sim_freq", ascending=False).reset_index(drop=True)


def regression_to_mean(df: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    """回歸均值分析"""
    numbers_list = get_numbers_array(df)
    recent = numbers_list[-window:] if len(numbers_list) >= window else numbers_list
    total_recent = len(recent)

    counts = np.zeros(NUM_COUNT)
    for nums in recent:
        for n in nums:
            counts[n - 1] += 1

    freq = counts / total_recent if total_recent > 0 else counts
    expected = DRAW_SIZE / NUM_COUNT
    deviations = freq - expected

    # 回歸調整: 偏離越大 → 回歸越強
    adjusted = expected - deviations * 0.3  # 回歸因子
    adjusted = np.clip(adjusted, 0.01, 0.99)
    adjusted = adjusted / adjusted.sum() * DRAW_SIZE  # normalize

    result = pd.DataFrame({
        "number": range(1, NUM_COUNT + 1),
        "recent_freq": freq,
        "deviation": deviations,
        "adjusted_prob": adjusted,
    })
    return result.sort_values("adjusted_prob", ascending=False).reset_index(drop=True)


def weighted_composite_score(
    df: pd.DataFrame,
    weights: dict | None = None,
) -> pd.DataFrame:
    """加權綜合評分：所有統計方法的加權平均

    Args:
        weights: 各方法權重，默認均等
    """
    if weights is None:
        weights = {
            "frequency": 1.0,
            "hot_cold": 1.0,
            "gap": 1.5,
            "bayesian": 1.0,
            "markov": 1.2,
            "poisson": 1.0,
            "regression": 0.8,
        }

    # 各方法的機率
    scores = np.zeros(NUM_COUNT)
    total_weight = 0

    # 頻率分析
    freq_df = frequency_analysis(df, last_n=50)
    freq_probs = np.zeros(NUM_COUNT)
    for _, row in freq_df.iterrows():
        freq_probs[int(row["number"]) - 1] = row["frequency"]
    freq_probs = freq_probs / freq_probs.sum() if freq_probs.sum() > 0 else freq_probs
    scores += weights["frequency"] * freq_probs
    total_weight += weights["frequency"]

    # 冷熱分析
    hc_df = hot_cold_analysis(df)
    hc_probs = np.zeros(NUM_COUNT)
    for _, row in hc_df.iterrows():
        hc_probs[int(row["number"]) - 1] = row["score"]
    hc_probs = hc_probs / hc_probs.sum() if hc_probs.sum() > 0 else hc_probs
    scores += weights["hot_cold"] * hc_probs
    total_weight += weights["hot_cold"]

    # 間隔分析
    gap_df = gap_analysis(df)
    gap_probs = np.zeros(NUM_COUNT)
    for _, row in gap_df.iterrows():
        gap_probs[int(row["number"]) - 1] = row["due_probability"]
    gap_probs = gap_probs / gap_probs.sum() if gap_probs.sum() > 0 else gap_probs
    scores += weights["gap"] * gap_probs
    total_weight += weights["gap"]

    # 貝氏
    bay_df = bayesian_analysis(df)
    bay_probs = np.zeros(NUM_COUNT)
    for _, row in bay_df.iterrows():
        bay_probs[int(row["number"]) - 1] = row["posterior_mean"]
    bay_probs = bay_probs / bay_probs.sum() if bay_probs.sum() > 0 else bay_probs
    scores += weights["bayesian"] * bay_probs
    total_weight += weights["bayesian"]

    # 馬可夫
    mk_df, _ = markov_chain_analysis(df)
    mk_probs = np.zeros(NUM_COUNT)
    for _, row in mk_df.iterrows():
        mk_probs[int(row["number"]) - 1] = row["next_appear_prob"]
    mk_probs = mk_probs / mk_probs.sum() if mk_probs.sum() > 0 else mk_probs
    scores += weights["markov"] * mk_probs
    total_weight += weights["markov"]

    # 泊松
    poi_df = poisson_analysis(df)
    poi_probs = np.zeros(NUM_COUNT)
    for _, row in poi_df.iterrows():
        poi_probs[int(row["number"]) - 1] = row["prob_appear"]
    poi_probs = poi_probs / poi_probs.sum() if poi_probs.sum() > 0 else poi_probs
    scores += weights["poisson"] * poi_probs
    total_weight += weights["poisson"]

    # 回歸均值
    reg_df = regression_to_mean(df)
    reg_probs = np.zeros(NUM_COUNT)
    for _, row in reg_df.iterrows():
        reg_probs[int(row["number"]) - 1] = row["adjusted_prob"]
    reg_probs = reg_probs / reg_probs.sum() if reg_probs.sum() > 0 else reg_probs
    scores += weights["regression"] * reg_probs
    total_weight += weights["regression"]

    # 正規化
    final_scores = scores / total_weight
    final_scores = final_scores / final_scores.sum()

    result = pd.DataFrame({
        "number": range(1, NUM_COUNT + 1),
        "composite_score": final_scores,
        "rank": 0,
    })
    result = result.sort_values("composite_score", ascending=False).reset_index(drop=True)
    result["rank"] = range(1, NUM_COUNT + 1)
    return result


def get_all_method_probabilities(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """取得所有統計方法的機率向量 (用於視覺化)"""
    methods = {}

    freq_df = frequency_analysis(df, last_n=50)
    probs = np.zeros(NUM_COUNT)
    for _, row in freq_df.iterrows():
        probs[int(row["number"]) - 1] = row["frequency"]
    methods["頻率分析"] = probs / probs.sum() if probs.sum() > 0 else probs

    hc_df = hot_cold_analysis(df)
    probs = np.zeros(NUM_COUNT)
    for _, row in hc_df.iterrows():
        probs[int(row["number"]) - 1] = row["score"]
    methods["冷熱分析"] = probs / probs.sum() if probs.sum() > 0 else probs

    gap_df = gap_analysis(df)
    probs = np.zeros(NUM_COUNT)
    for _, row in gap_df.iterrows():
        probs[int(row["number"]) - 1] = row["due_probability"]
    methods["間隔分析"] = probs / probs.sum() if probs.sum() > 0 else probs

    bay_df = bayesian_analysis(df)
    probs = np.zeros(NUM_COUNT)
    for _, row in bay_df.iterrows():
        probs[int(row["number"]) - 1] = row["posterior_mean"]
    methods["貝氏推論"] = probs / probs.sum() if probs.sum() > 0 else probs

    mk_df, _ = markov_chain_analysis(df)
    probs = np.zeros(NUM_COUNT)
    for _, row in mk_df.iterrows():
        probs[int(row["number"]) - 1] = row["next_appear_prob"]
    methods["馬可夫鏈"] = probs / probs.sum() if probs.sum() > 0 else probs

    poi_df = poisson_analysis(df)
    probs = np.zeros(NUM_COUNT)
    for _, row in poi_df.iterrows():
        probs[int(row["number"]) - 1] = row["prob_appear"]
    methods["泊松分佈"] = probs / probs.sum() if probs.sum() > 0 else probs

    reg_df = regression_to_mean(df)
    probs = np.zeros(NUM_COUNT)
    for _, row in reg_df.iterrows():
        probs[int(row["number"]) - 1] = row["adjusted_prob"]
    methods["回歸均值"] = probs / probs.sum() if probs.sum() > 0 else probs

    return methods

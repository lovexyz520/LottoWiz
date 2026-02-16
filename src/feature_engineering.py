"""特徵工程模組 - 號碼層級 & 期別層級特徵"""

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import entropy as sp_entropy

from .utils import (
    NUM_COUNT,
    DRAW_SIZE,
    is_prime,
    calc_ac_value,
    calc_entropy,
    get_decade_group,
    get_tail_digit,
)
from .crawler import get_numbers_array


# ---------------------------------------------------------------------------
# 號碼層級特徵 (per number, 1~49)
# ---------------------------------------------------------------------------

def build_number_features(df: pd.DataFrame, current_idx: int | None = None) -> pd.DataFrame:
    """為 1~49 每個號碼建立特徵

    Args:
        df: 歷史資料 DataFrame
        current_idx: 計算到第幾期 (None=全部)。用於回測時只看到某一期。

    Returns:
        DataFrame with columns: number, feat1, feat2, ...
    """
    if current_idx is not None:
        df = df.iloc[: current_idx + 1]

    numbers_list = get_numbers_array(df)
    specials = df["special"].tolist()
    total_draws = len(numbers_list)

    # 預計算: 每個號碼出現的期 index
    appeared_at = {n: [] for n in range(1, NUM_COUNT + 1)}
    appeared_at_with_special = {n: [] for n in range(1, NUM_COUNT + 1)}
    for i, nums in enumerate(numbers_list):
        for n in nums:
            appeared_at[n].append(i)
            appeared_at_with_special[n].append(i)
        appeared_at_with_special[specials[i]].append(i)

    records = []
    for num in range(1, NUM_COUNT + 1):
        rec = {"number": num}
        indices = appeared_at[num]

        # freq_last_n
        for n_window in [10, 20, 50, 100]:
            start = max(0, total_draws - n_window)
            count = sum(1 for i in indices if i >= start)
            rec[f"freq_last_{n_window}"] = count / min(n_window, total_draws) if total_draws > 0 else 0

        # gap: 距離上次出現的期數
        if indices:
            rec["gap"] = total_draws - 1 - indices[-1]
        else:
            rec["gap"] = total_draws

        # avg_gap & gap_std
        if len(indices) >= 2:
            gaps = [indices[j] - indices[j - 1] for j in range(1, len(indices))]
            rec["avg_gap"] = np.mean(gaps)
            rec["gap_std"] = np.std(gaps)
        else:
            rec["avg_gap"] = total_draws / 2
            rec["gap_std"] = 0

        # EMA frequency (alpha=0.1)
        alpha = 0.1
        ema = 0.0
        for i in range(total_draws):
            appeared = 1.0 if i in set(indices) else 0.0
            ema = alpha * appeared + (1 - alpha) * ema
        rec["ema_freq"] = ema

        # z_score
        expected_freq = DRAW_SIZE / NUM_COUNT
        actual_freq = len(indices) / total_draws if total_draws > 0 else 0
        freq_std = np.sqrt(expected_freq * (1 - expected_freq) / total_draws) if total_draws > 0 else 1
        rec["z_score"] = (actual_freq - expected_freq) / freq_std if freq_std > 0 else 0

        # entropy (sliding window = 50)
        window = 50
        start = max(0, total_draws - window)
        recent_counts = np.zeros(window if total_draws >= window else total_draws)
        for i in indices:
            if i >= start:
                recent_counts[i - start] = 1
        rec["entropy"] = calc_entropy(np.array([recent_counts.sum(), len(recent_counts) - recent_counts.sum()]))

        # is_hot / is_cold
        recent_freq = rec["freq_last_20"]
        avg_freq = DRAW_SIZE / NUM_COUNT
        rec["is_hot"] = int(recent_freq > avg_freq)
        rec["is_cold"] = int(recent_freq < avg_freq * 0.5)

        # trend: 比較近10期 vs 前10期的頻率
        if total_draws >= 20:
            recent_10 = sum(1 for i in indices if i >= total_draws - 10)
            prev_10 = sum(1 for i in indices if total_draws - 20 <= i < total_draws - 10)
            if recent_10 > prev_10:
                rec["trend"] = 1  # 上升
            elif recent_10 < prev_10:
                rec["trend"] = -1  # 下降
            else:
                rec["trend"] = 0  # 持平
        else:
            rec["trend"] = 0

        # 靜態屬性
        rec["odd_even"] = num % 2  # 1=奇, 0=偶
        rec["size_group"] = 0 if num <= 24 else 1  # 0=小, 1=大
        rec["decade_group"] = get_decade_group(num)
        rec["tail_digit"] = get_tail_digit(num)

        records.append(rec)

    result = pd.DataFrame(records)

    # co_occurrence_centrality - 需要共現矩陣
    co_matrix = build_co_occurrence_matrix(df)
    G = nx.from_numpy_array(co_matrix)
    centrality = nx.degree_centrality(G)
    result["co_occurrence_centrality"] = [centrality.get(n - 1, 0) for n in range(1, NUM_COUNT + 1)]

    return result


# ---------------------------------------------------------------------------
# 期別層級特徵 (per draw)
# ---------------------------------------------------------------------------

def build_draw_features(df: pd.DataFrame) -> pd.DataFrame:
    """為每一期建立期別層級特徵"""
    numbers_list = get_numbers_array(df)
    records = []

    for i, nums in enumerate(numbers_list):
        nums_sorted = sorted(nums)
        rec = {}

        # 基本統計
        rec["sum_value"] = sum(nums_sorted)
        rec["mean_value"] = np.mean(nums_sorted)
        rec["median_value"] = np.median(nums_sorted)
        rec["max_value"] = max(nums_sorted)
        rec["min_value"] = min(nums_sorted)
        rec["range_span"] = max(nums_sorted) - min(nums_sorted)
        rec["std_value"] = np.std(nums_sorted)

        # 奇偶
        odd = sum(1 for n in nums_sorted if n % 2 == 1)
        rec["odd_count"] = odd
        rec["even_count"] = 6 - odd
        rec["odd_even_ratio"] = odd / 6

        # 大小
        big = sum(1 for n in nums_sorted if n >= 25)
        rec["big_count"] = big
        rec["small_count"] = 6 - big
        rec["big_small_ratio"] = big / 6

        # 連號
        consec_count = 0
        consec_max = 1
        current_len = 1
        for j in range(1, len(nums_sorted)):
            if nums_sorted[j] == nums_sorted[j - 1] + 1:
                current_len += 1
                consec_max = max(consec_max, current_len)
            else:
                if current_len >= 2:
                    consec_count += 1
                current_len = 1
        if current_len >= 2:
            consec_count += 1
        rec["consecutive_count"] = consec_count
        rec["consecutive_max_len"] = consec_max if consec_count > 0 else 0

        # 相鄰差值
        diffs = [nums_sorted[j] - nums_sorted[j - 1] for j in range(1, len(nums_sorted))]
        rec["adj_diff_mean"] = np.mean(diffs)
        rec["adj_diff_std"] = np.std(diffs)

        # 十位段分佈熵
        decade_counts = np.zeros(5)
        for n in nums_sorted:
            decade_counts[get_decade_group(n)] += 1
        rec["decade_dist"] = sp_entropy(decade_counts + 1e-10)

        # 尾數分佈熵
        tail_counts = np.zeros(10)
        for n in nums_sorted:
            tail_counts[get_tail_digit(n)] += 1
        rec["tail_dist"] = sp_entropy(tail_counts + 1e-10)

        # AC 值
        rec["ac_value"] = calc_ac_value(nums_sorted)

        # 質數個數
        rec["prime_count"] = sum(1 for n in nums_sorted if is_prime(n))

        # 時間特徵
        rec["day_of_week"] = df.iloc[i]["draw_date"].dayofweek
        rec["month"] = df.iloc[i]["draw_date"].month

        records.append(rec)

    return pd.DataFrame(records, index=df.index)


# ---------------------------------------------------------------------------
# 共現矩陣 & 關聯分析
# ---------------------------------------------------------------------------

def build_co_occurrence_matrix(df: pd.DataFrame) -> np.ndarray:
    """建立 49x49 共現矩陣"""
    matrix = np.zeros((NUM_COUNT, NUM_COUNT), dtype=int)
    numbers_list = get_numbers_array(df)
    for nums in numbers_list:
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                a, b = nums[i] - 1, nums[j] - 1
                matrix[a][b] += 1
                matrix[b][a] += 1
    return matrix


def compute_association_rules(
    df: pd.DataFrame, min_support: float = 0.01, top_n: int = 50
) -> pd.DataFrame:
    """計算號碼間的關聯規則"""
    numbers_list = get_numbers_array(df)
    total = len(numbers_list)

    # 單一號碼支持度
    single_count = np.zeros(NUM_COUNT)
    pair_count = np.zeros((NUM_COUNT, NUM_COUNT))

    for nums in numbers_list:
        for n in nums:
            single_count[n - 1] += 1
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                a, b = nums[i] - 1, nums[j] - 1
                pair_count[a][b] += 1
                pair_count[b][a] += 1

    rules = []
    for a in range(NUM_COUNT):
        for b in range(a + 1, NUM_COUNT):
            support = pair_count[a][b] / total
            if support < min_support:
                continue
            conf_a_to_b = pair_count[a][b] / single_count[a] if single_count[a] > 0 else 0
            conf_b_to_a = pair_count[a][b] / single_count[b] if single_count[b] > 0 else 0
            expected = (single_count[a] / total) * (single_count[b] / total)
            lift = support / expected if expected > 0 else 0
            rules.append({
                "num_a": a + 1,
                "num_b": b + 1,
                "support": round(support, 4),
                "confidence_a_to_b": round(conf_a_to_b, 4),
                "confidence_b_to_a": round(conf_b_to_a, 4),
                "lift": round(lift, 4),
            })

    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values("lift", ascending=False).head(top_n).reset_index(drop=True)
    return rules_df


def build_network_metrics(co_matrix: np.ndarray) -> pd.DataFrame:
    """計算共現網路的網路指標"""
    G = nx.from_numpy_array(co_matrix)
    metrics = pd.DataFrame({
        "number": list(range(1, NUM_COUNT + 1)),
        "degree_centrality": [nx.degree_centrality(G).get(i, 0) for i in range(NUM_COUNT)],
        "betweenness_centrality": [nx.betweenness_centrality(G).get(i, 0) for i in range(NUM_COUNT)],
        "clustering_coefficient": [nx.clustering(G, i) for i in range(NUM_COUNT)],
    })
    return metrics


# ---------------------------------------------------------------------------
# ML 用特徵：為每期每號碼建立訓練資料
# ---------------------------------------------------------------------------

def build_ml_dataset(df: pd.DataFrame, lookback: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """建立 ML 訓練資料 (向量化版本)

    對每一期，為 49 個號碼各建立特徵向量 + label (是否出現)。
    使用前 lookback 期的歷史來建特徵。

    Returns:
        X: shape (n_samples * 49, n_features)
        y: shape (n_samples * 49,)  binary labels
    """
    numbers_list = get_numbers_array(df)
    specials = df["special"].tolist()
    total = len(numbers_list)

    if total <= lookback:
        return np.array([]), np.array([])

    # 預計算: binary matrix (total, 49) - 向量化
    binary = np.zeros((total, NUM_COUNT), dtype=np.float32)
    for i, nums in enumerate(numbers_list):
        for n in nums:
            binary[i, n - 1] = 1

    # 預計算: 各窗口的累積頻率 (用 cumsum 一次算完)
    cumsum = np.cumsum(binary, axis=0)  # (total, 49)

    def _window_freq(t: int, w: int) -> np.ndarray:
        """用 cumsum 快速算窗口內頻率"""
        start = max(0, t - w)
        if start == 0:
            return cumsum[t - 1] / min(w, t)
        return (cumsum[t - 1] - cumsum[start - 1]) / min(w, t)

    # 預計算: EMA (逐期累積，只算一次)
    alpha = 0.1
    ema_all = np.zeros((total, NUM_COUNT), dtype=np.float32)
    ema_all[0] = alpha * binary[0]
    for i in range(1, total):
        ema_all[i] = alpha * binary[i] + (1 - alpha) * ema_all[i - 1]

    # 預計算: gap (每個號碼距離上次出現的期數)
    last_seen = np.full(NUM_COUNT, -1, dtype=np.int32)
    gap_all = np.zeros((total, NUM_COUNT), dtype=np.float32)
    for i in range(total):
        gap_all[i] = i - last_seen
        for n in numbers_list[i]:
            last_seen[n - 1] = i

    # 預計算: 靜態特徵 (49,) - 只算一次
    nums_range = np.arange(1, NUM_COUNT + 1)
    static_odd = (nums_range % 2).astype(np.float32)
    static_size = (nums_range > 24).astype(np.float32)
    static_decade = np.array([get_decade_group(n) / 4 for n in nums_range], dtype=np.float32)
    static_tail = np.array([get_tail_digit(n) / 9 for n in nums_range], dtype=np.float32)
    static_prime = np.array([1.0 if is_prime(n) else 0.0 for n in nums_range], dtype=np.float32)
    static_norm = (nums_range / NUM_COUNT).astype(np.float32)

    # 預計算: 前一期統計
    prev_sums = np.zeros(total, dtype=np.float32)
    prev_stds = np.zeros(total, dtype=np.float32)
    prev_odds = np.zeros(total, dtype=np.float32)
    for i, nums in enumerate(numbers_list):
        s = sorted(nums)
        prev_sums[i] = sum(s) / 294
        prev_stds[i] = np.std(s) / 20
        prev_odds[i] = sum(1 for n in s if n % 2 == 1) / 6

    # 建立標籤 binary matrix (含特別號)
    label_binary = binary.copy()
    for i, s in enumerate(specials):
        label_binary[i, s - 1] = 1

    # 組裝特徵矩陣
    n_samples = total - lookback
    n_features = 15  # freq_lb, gap, freq5, freq10, freq20, ema, odd, size, decade, tail, prime, norm, psum, pstd, podd
    X = np.zeros((n_samples * NUM_COUNT, n_features), dtype=np.float32)
    y = np.zeros(n_samples * NUM_COUNT, dtype=np.float32)

    for t_idx, t in enumerate(range(lookback, total)):
        row_start = t_idx * NUM_COUNT

        # 窗口頻率 (向量化)
        X[row_start:row_start + NUM_COUNT, 0] = _window_freq(t, lookback)
        X[row_start:row_start + NUM_COUNT, 1] = gap_all[t]
        X[row_start:row_start + NUM_COUNT, 2] = _window_freq(t, 5)
        X[row_start:row_start + NUM_COUNT, 3] = _window_freq(t, 10)
        X[row_start:row_start + NUM_COUNT, 4] = _window_freq(t, 20)
        X[row_start:row_start + NUM_COUNT, 5] = ema_all[t - 1]

        # 靜態特徵 (直接填入)
        X[row_start:row_start + NUM_COUNT, 6] = static_odd
        X[row_start:row_start + NUM_COUNT, 7] = static_size
        X[row_start:row_start + NUM_COUNT, 8] = static_decade
        X[row_start:row_start + NUM_COUNT, 9] = static_tail
        X[row_start:row_start + NUM_COUNT, 10] = static_prime
        X[row_start:row_start + NUM_COUNT, 11] = static_norm

        # 前一期統計 (broadcast)
        X[row_start:row_start + NUM_COUNT, 12] = prev_sums[t - 1]
        X[row_start:row_start + NUM_COUNT, 13] = prev_stds[t - 1]
        X[row_start:row_start + NUM_COUNT, 14] = prev_odds[t - 1]

        # 標籤
        y[row_start:row_start + NUM_COUNT] = label_binary[t]

    return X, y


def build_sequence_dataset(
    df: pd.DataFrame, seq_len: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """為 LSTM/Transformer 建立序列資料

    每期表示為 49 維 binary vector (哪些號碼出現)。
    用前 seq_len 期預測下一期。

    Returns:
        X: shape (n_samples, seq_len, 49)
        y: shape (n_samples, 49) binary labels (含特別號)
    """
    numbers_list = get_numbers_array(df)
    specials = df["special"].tolist()
    total = len(numbers_list)

    if total <= seq_len:
        return np.array([]), np.array([])

    # 轉為 binary matrix
    binary = np.zeros((total, NUM_COUNT), dtype=np.float32)
    for i, nums in enumerate(numbers_list):
        for n in nums:
            binary[i, n - 1] = 1

    # 加上特別號
    binary_with_special = binary.copy()
    for i, s in enumerate(specials):
        binary_with_special[i, s - 1] = 1

    X_seqs = []
    y_seqs = []
    for t in range(seq_len, total):
        X_seqs.append(binary[t - seq_len: t])
        y_seqs.append(binary_with_special[t])

    return np.array(X_seqs, dtype=np.float32), np.array(y_seqs, dtype=np.float32)

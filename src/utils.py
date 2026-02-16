"""工具函式模組"""

import numpy as np

# 大樂透號碼範圍
NUM_RANGE = range(1, 50)  # 1~49
NUM_COUNT = 49
DRAW_SIZE = 6  # 每期開 6 個號碼
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47}


def is_prime(n: int) -> bool:
    return n in PRIMES


def calc_ac_value(numbers: list[int]) -> int:
    """計算 AC 值 (Arithmetic Complexity)
    AC = 所有兩兩差值的不同值數量 - (n-1)
    """
    diffs = set()
    nums = sorted(numbers)
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            diffs.add(abs(nums[j] - nums[i]))
    return len(diffs) - (len(nums) - 1)


def calc_entropy(counts: np.ndarray) -> float:
    """計算資訊熵"""
    probs = counts / counts.sum() if counts.sum() > 0 else counts
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs)) if len(probs) > 0 else 0.0


def get_decade_group(n: int) -> int:
    """取得十位段: 0x, 1x, 2x, 3x, 4x"""
    return (n - 1) // 10


def get_tail_digit(n: int) -> int:
    """取得尾數 0-9"""
    return n % 10

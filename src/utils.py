"""工具函式模組"""

from math import comb

import numpy as np

# 大樂透號碼範圍
NUM_RANGE = range(1, 50)  # 1~49
NUM_COUNT = 49
DRAW_SIZE = 6  # 每期開 6 個號碼
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47}

# 每注售價 (新台幣)
TICKET_PRICE = 50

# 全部組合數 C(49,6)
TOTAL_COMBINATIONS = comb(NUM_COUNT, DRAW_SIZE)  # 13,983,816


# ---------------------------------------------------------------------------
# 獎項結構
# ---------------------------------------------------------------------------
# 每個獎項的 (中文名, 主號命中數, 是否需特別號, API 欄位名, 是否為固定獎金)
# ways = 符合該獎項的組合數，由組合數學精確算出（見 _tier_ways）
#
# 推導：開獎後有 6 個主號 W、1 個特別號 s、其餘 42 個號碼。
#   命中 k 個主號、是否含 s、剩下的從 42 個非中獎號中選。
#   ways = C(6,k) * (含s? 1 : 1) * C(42, 6-k-(含s?1:0))

PRIZE_TIERS = [
    # key,        名稱,   主號命中, 需特別號, API 欄位,          固定獎金(None=彩池均分)
    ("jackpot", "頭獎", 6, False, "jackpotAssign", None),
    ("second", "貳獎", 5, True, "secondAssign", None),
    ("third", "參獎", 5, False, "thirdAssign", None),
    ("fourth", "肆獎", 4, True, "fourthAssign", None),
    ("fifth", "伍獎", 4, False, "fifthAssign", 2000),
    ("sixth", "陸獎", 3, True, "sixthAssign", 1000),
    ("seventh", "柒獎", 2, True, "seventhAssign", 400),
    ("normal", "普獎", 3, False, "normalAssign", 400),
]

# 彩池均分的獎項（中獎人數越多，每人分越少）
PARIMUTUEL_TIERS = {"jackpot", "second", "third", "fourth"}


def _tier_ways(n_main: int, need_special: bool) -> int:
    """某獎項對應的組合數"""
    n_special = 1 if need_special else 0
    rest = DRAW_SIZE - n_main - n_special
    if rest < 0:
        return 0
    # 非中獎號碼池：49 - 6(主號) - 1(特別號) = 42
    return comb(DRAW_SIZE, n_main) * comb(42, rest)


# key -> {name, n_main, need_special, ways, probability, fixed_prize, api_field}
TIER_INFO: dict[str, dict] = {}
for _key, _name, _nm, _ns, _field, _fixed in PRIZE_TIERS:
    _ways = _tier_ways(_nm, _ns)
    TIER_INFO[_key] = {
        "name": _name,
        "n_main": _nm,
        "need_special": _ns,
        "ways": _ways,
        "probability": _ways / TOTAL_COMBINATIONS,
        "fixed_prize": _fixed,
        "api_field": _field,
        "parimutuel": _key in PARIMUTUEL_TIERS,
    }


def match_tier(ticket: list[int] | set[int], main: list[int], special: int) -> str | None:
    """判斷一注號碼中了哪個獎項

    Args:
        ticket: 投注的 6 個號碼
        main: 該期開出的 6 個主號
        special: 該期的特別號

    Returns:
        獎項 key，未中獎回傳 None
    """
    t = set(ticket)
    n_main = len(t & set(main))
    has_special = special in t

    for key, info in TIER_INFO.items():
        if n_main == info["n_main"] and has_special == info["need_special"]:
            return key
    return None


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

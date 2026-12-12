"""点検に使う代表値と、その出典。

代表値は「正解」ではない。測定の番号ずれを拾い出し、人が見る候補を絞るために使う。
別の方言・年齢・発話様式の話者にそのまま当てはめて、値を直したり捨てたりしない。
"""
from __future__ import annotations

import math

# Yazawa & Kondo (2019), Proc. ICPhS 19, 671-675, Table 3 (p. 674)。
# 東京とその周辺で育った 21〜30 歳の16名（男女8名ずつ）、2音節の無意味語、無響室、母音中点、
# Praat の Burg 法（上限周波数などの設定は論文に記載が無い）。値は (F1 Hz, F2 Hz, 持続時間 ms)。
YAZAWA2019 = {
    "male": {
        "i": (301, 2154, 68), "e": (443, 1947, 76), "a": (687, 1283, 78),
        "o": (462, 949, 74), "u": (348, 1435, 68),
        "ii": (306, 2293, 147), "ee": (460, 2043, 156), "aa": (744, 1237, 166),
        "oo": (455, 813, 153), "uu": (352, 1442, 150),
    },
    "female": {
        "i": (346, 2639, 64), "e": (516, 2302, 71), "a": (801, 1530, 73),
        "o": (526, 1127, 70), "u": (434, 1645, 63),
        "ii": (355, 2794, 153), "ee": (555, 2378, 166), "aa": (889, 1474, 171),
        "oo": (535, 996, 159), "uu": (459, 1653, 154),
    },
}
SHORT = ("i", "e", "a", "o", "u")


def nearest_vowel(f1: float, f2: float, sex: str, vowels=SHORT) -> str:
    """F1・F2 の対数の距離で、代表値がいちばん近い母音を返す。

    ラベルと違う母音が返った例は、「誤り」ではなく「人が見る候補」である。
    """
    if math.isnan(f1) or math.isnan(f2):
        raise ValueError("F1/F2 is NaN; handle missing values before screening")
    table = YAZAWA2019[sex]
    return min(vowels, key=lambda v: math.hypot(math.log(f1 / table[v][0]),
                                                math.log(f2 / table[v][1])))

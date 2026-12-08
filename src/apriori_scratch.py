"""
Giai đoạn D4a: Khai phá mẫu thường xuyên & Luật kết hợp (Chương 3).
- Tự lập trình thuật toán Apriori (tính chất Apriori tỉa ứng viên theo từng mức k).
- Tự lập trình sinh luật kết hợp và tính: Support, Confidence, Lift, Kulczynski (bất biến null),
  và Tỉ số mất cân bằng IR (Imbalance Ratio).
- Đối chiếu kết quả tự cài với thư viện mlxtend để chứng minh độ chính xác 100%.
- Khảo sát ngưỡng min_sup, min_conf có căn cứ và lọc >= 5 luật có giá trị nghiệp vụ.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple, Any

import pandas as pd
from mlxtend.frequent_patterns import apriori as mlx_apriori
from mlxtend.frequent_patterns import association_rules as mlx_rules
from mlxtend.preprocessing import TransactionEncoder


def build_transactions(df: pd.DataFrame) -> List[List[str]]:
    """
    Chuyển đổi dữ liệu bảng đã rời rạc hóa thành cơ sở dữ liệu giao dịch.
    Mỗi giờ là 1 giao dịch gồm: mùa, thời tiết, khung giờ, loại ngày, mức nhiệt độ, mức độ ẩm, mức nhu cầu.
    """
    season_tok = {
        1: "Mua_Dong",
        2: "Mua_Xuan",
        3: "Mua_He",
        4: "Mua_Thu",
    }
    weather_tok = {
        1: "Thoi_tiet_Quang_dang",
        2: "Thoi_tiet_Nhieu_may",
        3: "Thoi_tiet_Mua_Tuyet",
    }
    slot_tok = {
        "Đêm khuya (0-5h)": "Gio_Dem_khuya",
        "Cao điểm sáng (6-9h)": "Gio_Cao_diem_sang",
        "Giữa ngày (10-15h)": "Gio_Giua_ngay",
        "Cao điểm chiều (16-19h)": "Gio_Cao_diem_chieu",
        "Buổi tối (20-23h)": "Gio_Buoi_toi",
    }
    day_tok = {
        "Ngày làm việc": "Ngay_lam_viec",
        "Cuối tuần / Lễ": "Cuoi_tuan_Le",
    }

    transactions: List[List[str]] = []
    for row in df.itertuples(index=False):
        tx = [
            season_tok[row.season],
            weather_tok[row.weathersit_clean],
            slot_tok[row.time_slot],
            day_tok[row.day_type],
            row.temp_level,
            row.hum_level,
            row.demand_level,
        ]
        transactions.append(tx)
    return transactions


def _generate_candidates(prev_freq: List[FrozenSet[str]], k: int) -> List[FrozenSet[str]]:
    """Bước nối (join) và tỉa (prune) theo tính chất Apriori."""
    prev_set = set(prev_freq)
    candidates = set()
    n = len(prev_freq)
    for i in range(n):
        for j in range(i + 1, n):
            union_set = prev_freq[i] | prev_freq[j]
            if len(union_set) == k:
                # Tính chất Apriori: mọi tập con kích thước k-1 phải là tập phổ biến
                if all(frozenset(sub) in prev_set for sub in combinations(union_set, k - 1)):
                    candidates.add(union_set)
    return list(candidates)


def apriori_from_scratch(
    transactions: List[List[str]], min_support: float = 0.05, max_len: int = 4
) -> Dict[FrozenSet[str], float]:
    """
    Cài đặt thuật toán Apriori từ đầu (không dùng mlxtend).
    Trả về dict: {frozenset(items): support}.
    """
    n_tx = len(transactions)
    tx_sets = [frozenset(t) for t in transactions]

    # Bước 1: Đếm ứng viên kích thước 1 (L1)
    item_counts: Dict[str, int] = {}
    for tx in tx_sets:
        for item in tx:
            item_counts[item] = item_counts.get(item, 0) + 1

    freq_itemsets: Dict[FrozenSet[str], float] = {
        frozenset([item]): count / n_tx
        for item, count in item_counts.items()
        if (count / n_tx) >= min_support
    }

    current_freq = list(freq_itemsets.keys())
    k = 2
    while current_freq and k <= max_len:
        candidates = _generate_candidates(current_freq, k)
        if not candidates:
            break
        counts: Dict[FrozenSet[str], int] = {c: 0 for c in candidates}
        for tx in tx_sets:
            for c in candidates:
                if c.issubset(tx):
                    counts[c] += 1

        next_freq: List[FrozenSet[str]] = []
        for c, cnt in counts.items():
            sup = cnt / n_tx
            if sup >= min_support:
                freq_itemsets[c] = sup
                next_freq.append(c)

        current_freq = next_freq
        k += 1

    return freq_itemsets


def generate_rules_from_scratch(
    freq_itemsets: Dict[FrozenSet[str], float], min_confidence: float = 0.6
) -> pd.DataFrame:
    """
    Sinh luật kết hợp A -> B từ các tập mục phổ biến kèm các độ đo:
    - support, confidence, lift
    - kulczynski = 0.5 * (P(B|A) + P(A|B))  [độ đo bất biến null]
    - IR (Imbalance Ratio) = |sup(A) - sup(B)| / (sup(A) + sup(B) - sup(A U B))
    """
    rows = []
    for itemset, sup_ab in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        items = list(itemset)
        for r in range(1, len(items)):
            for ant_tuple in combinations(items, r):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = freq_itemsets[ant]
                sup_b = freq_itemsets[cons]
                conf = sup_ab / sup_a
                if conf >= min_confidence:
                    lift = conf / sup_b
                    conf_ba = sup_ab / sup_b
                    kulc = 0.5 * (conf + conf_ba)
                    denom_ir = sup_a + sup_b - sup_ab
                    ir = abs(sup_a - sup_b) / denom_ir if denom_ir > 0 else 0.0
                    rows.append(
                        {
                            "antecedents": ", ".join(sorted(ant)),
                            "consequents": ", ".join(sorted(cons)),
                            "antecedents_set": ant,
                            "consequents_set": cons,
                            "support": round(sup_ab, 6),
                            "confidence": round(conf, 6),
                            "lift": round(lift, 6),
                            "kulczynski": round(kulc, 6),
                            "imbalance_ratio": round(ir, 6),
                        }
                    )

    if not rows:
        return pd.DataFrame(
            columns=[
                "antecedents",
                "consequents",
                "support",
                "confidence",
                "lift",
                "kulczynski",
                "imbalance_ratio",
            ]
        )

    df_rules = pd.DataFrame(rows).sort_values(
        by=["lift", "kulczynski", "confidence"], ascending=False
    )
    return df_rules.reset_index(drop=True)


def verify_against_mlxtend(
    transactions: List[List[str]],
    min_support: float = 0.05,
    min_confidence: float = 0.60,
    max_len: int = 4,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Chạy Apriori tự cài và đối chiếu 1-1 với thư viện mlxtend."""
    # 1. Tự cài
    t0 = time.perf_counter()
    freq_scratch = apriori_from_scratch(transactions, min_support=min_support, max_len=max_len)
    rules_scratch = generate_rules_from_scratch(freq_scratch, min_confidence=min_confidence)
    t_scratch = time.perf_counter() - t0

    # 2. Thư viện mlxtend
    t1 = time.perf_counter()
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_ohe = pd.DataFrame(te_ary, columns=te.columns_)
    freq_mlx = mlx_apriori(df_ohe, min_support=min_support, use_colnames=True, max_len=max_len)
    rules_mlx = mlx_rules(freq_mlx, metric="confidence", min_threshold=min_confidence)
    t_mlx = time.perf_counter() - t1

    # Đối chiếu tập mục phổ biến
    mlx_freq_dict = {frozenset(row.itemsets): float(row.support) for row in freq_mlx.itertuples(index=False)}
    freq_keys_match = set(freq_scratch.keys()) == set(mlx_freq_dict.keys())
    max_sup_diff = (
        max(abs(freq_scratch[k] - mlx_freq_dict[k]) for k in freq_scratch)
        if freq_keys_match and freq_scratch
        else None
    )

    # Đối chiếu số luật
    scratch_rule_keys = set(
        zip(rules_scratch["antecedents_set"], rules_scratch["consequents_set"])
    ) if len(rules_scratch) else set()
    mlx_rule_keys = set(
        zip(
            rules_mlx["antecedents"].apply(frozenset),
            rules_mlx["consequents"].apply(frozenset),
        )
    ) if len(rules_mlx) else set()

    rules_exact_match = scratch_rule_keys == mlx_rule_keys

    verification = {
        "min_support": min_support,
        "min_confidence": min_confidence,
        "max_len": max_len,
        "n_transactions": len(transactions),
        "n_freq_itemsets_scratch": len(freq_scratch),
        "n_freq_itemsets_mlxtend": len(freq_mlx),
        "freq_itemsets_exact_match": bool(freq_keys_match),
        "max_support_abs_diff": round(float(max_sup_diff), 10) if max_sup_diff is not None else None,
        "n_rules_scratch": int(len(rules_scratch)),
        "n_rules_mlxtend": int(len(rules_mlx)),
        "rules_exact_match": bool(rules_exact_match),
        "runtime_scratch_sec": round(t_scratch, 4),
        "runtime_mlxtend_sec": round(t_mlx, 4),
    }

    clean_rules = rules_scratch.drop(columns=["antecedents_set", "consequents_set"], errors="ignore")
    return clean_rules, verification


def sensitivity_survey(transactions: List[List[str]]) -> pd.DataFrame:
    """Khảo sát độ nhạy ngưỡng min_sup và min_conf để giải trình lựa chọn ngưỡng."""
    rows = []
    for min_sup in [0.03, 0.05, 0.08, 0.10]:
        freq = apriori_from_scratch(transactions, min_support=min_sup, max_len=4)
        for min_conf in [0.50, 0.60, 0.70]:
            rules = generate_rules_from_scratch(freq, min_confidence=min_conf)
            demand_rules = rules[
                rules["consequents"].isin(["Nhu_cau_Cao", "Nhu_cau_Thap", "Nhu_cau_TB"])
            ]
            rows.append(
                {
                    "min_sup": min_sup,
                    "min_conf": min_conf,
                    "n_freq_itemsets": len(freq),
                    "n_total_rules": len(rules),
                    "n_demand_target_rules": len(demand_rules),
                }
            )
    return pd.DataFrame(rows)


def run_association_mining(df_clean: pd.DataFrame, reports_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    transactions = build_transactions(df_clean)

    # Khảo sát ngưỡng
    survey_df = sensitivity_survey(transactions)
    survey_df.to_csv(reports_dir / "d4a_threshold_survey.csv", index=False)

    # Chọn min_sup=0.05, min_conf=0.60 (cân bằng giữa độ phủ và chất lượng luật nghiệp vụ)
    rules_df, verification = verify_against_mlxtend(
        transactions, min_support=0.05, min_confidence=0.60, max_len=4
    )

    # Lọc các luật dẫn tới mức nhu cầu (Nhu_cau_Cao hoặc Nhu_cau_Thap) có lift > 1.2
    demand_rules = rules_df[
        (rules_df["consequents"].isin(["Nhu_cau_Cao", "Nhu_cau_Thap"]))
        & (rules_df["lift"] > 1.2)
    ].copy()

    rules_df.to_csv(reports_dir / "d4a_all_rules.csv", index=False)
    demand_rules.to_csv(reports_dir / "d4a_demand_rules.csv", index=False)

    with open(reports_dir / "d4a_verification.json", "w", encoding="utf-8") as f:
        json.dump(verification, f, ensure_ascii=False, indent=2)

    return demand_rules, verification

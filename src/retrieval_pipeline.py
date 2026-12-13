"""
Retrieval & Lexical/Window Similarity Pipeline for Arabic Benchmark Contamination.

Provides the core windowing, similarity scoring, passage evaluation, and
worker functions (`METRICS`, `MODES`, `score_pair`, `maxima`, `evaluate_passage`,
`work`) expected by the ArabicMMLU, DialectalArabicMMLU, and controlled
injection retrieval notebooks.
"""

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

try:
    from src.arabic_text_and_metrics import (
        compute_chrf,
        compute_containment,
        compute_exact_match,
        compute_rougeL,
        normalize_arabic_text,
    )
except ImportError:
    from arabic_text_and_metrics import (
        compute_chrf,
        compute_containment,
        compute_exact_match,
        compute_rougeL,
        normalize_arabic_text,
    )

METRICS: List[str] = ["rougeL", "chrf", "em", "containment3", "containment13"]
MODES: List[str] = ["fixed13", "adaptive"]
FIXED_WINDOW_WORDS: int = 13


def norm_text(text: str) -> str:
    """Normalize Arabic text without stripping prefixes."""
    return normalize_arabic_text(str(text), strip_prefix=False)


def score_pair(query: str, candidate: str) -> Dict[str, Optional[float]]:
    """
    Compute lexical and n-gram containment similarity metrics between a query
    and a candidate passage/window using the shared Arabic metrics module.
    """
    q_str = str(query)
    c_str = str(candidate)
    return {
        "rougeL": float(compute_rougeL(c_str, q_str, strip_prefix=False)),
        "chrf": float(compute_chrf(c_str, q_str, strip_prefix=False)),
        "em": float(compute_exact_match(c_str, q_str, strip_prefix=False)),
        "containment3": _safe_containment(q_str, c_str, n=3),
        "containment13": _safe_containment(q_str, c_str, n=13),
    }


def _safe_containment(query: str, candidate: str, n: int) -> Optional[float]:
    """Compute n-gram containment, returning None when undefined (e.g., short query)."""
    q_norm = norm_text(query)
    if len(q_norm.split()) < n:
        return None
    val = compute_containment(query, candidate, n=n, strip_prefix=False)
    if val is None:
        return None
    return float(val)


@lru_cache(maxsize=65536)
def _cached_windows(norm_passage: str, width: int) -> Tuple[str, ...]:
    """Generate unique sliding word windows (stride 1) over a normalized passage."""
    tokens = norm_passage.split()
    if not tokens:
        return ("",)
    w = max(1, int(width))
    if len(tokens) <= w:
        return (" ".join(tokens),)
    seen = {}
    for idx in range(len(tokens) - w + 1):
        win = " ".join(tokens[idx : idx + w])
        if win not in seen:
            seen[win] = None
    return tuple(seen.keys())


def get_windows(passage: str, mode: str, query: str) -> Tuple[str, ...]:
    """
    Return deduplicated word windows for a passage under 'fixed13' or
    'adaptive' (query-length word window) mode with stride 1.
    """
    assert mode in MODES, f"Unsupported window mode: {mode}"
    q_tokens = norm_text(query).split()
    width = FIXED_WINDOW_WORDS if mode == "fixed13" else max(1, len(q_tokens))
    return _cached_windows(norm_text(passage), width)


def maxima(query: str, passage: str, mode: str = "adaptive") -> Dict[str, Optional[float]]:
    """
    Evaluate all sliding windows of a passage for the given mode ('fixed13' or
    'adaptive') and return the independent maximum score for each metric.
    """
    wins = get_windows(passage, mode=mode, query=query)
    best_vals: Dict[str, Optional[float]] = {m: None for m in METRICS}

    for win in wins:
        pair_scores = score_pair(query, win)
        for m in METRICS:
            val = pair_scores[m]
            if val is None:
                continue
            if best_vals[m] is None or val > best_vals[m]:
                best_vals[m] = val

    return best_vals


def evaluate_passage(query: str, passage: str) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Evaluate a single passage across all supported window modes ('fixed13' and
    'adaptive'), returning per-metric maxima and best matching windows.
    """
    result: Dict[str, Dict[str, Optional[float]]] = {}
    for mode in MODES:
        wins = get_windows(passage, mode=mode, query=query)
        mode_res: Dict[str, Optional[float]] = {}
        best_wins: Dict[str, Optional[str]] = {}

        for m in METRICS:
            best_score: Optional[float] = None
            best_win: Optional[str] = None
            for win in wins:
                sc = score_pair(query, win)[m]
                if sc is None:
                    continue
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_win = win
            mode_res[m] = best_score
            best_wins[m + "_window"] = best_win

        mode_res.update(best_wins)
        result[mode] = mode_res
    return result


def work(task: Tuple[int, str, List[dict]]) -> Tuple[int, List[dict]]:
    """
    Multiprocessing worker for similarity scoring over a query's retrieved passages.

    Expected task tuple: `(query_idx, query_text, retrieved_rows)` where each row in
    `retrieved_rows` contains `'ID'`, `'rank'`, `'doc_id'`, and `'raw'`.
    """
    query_idx, query_text, retrieved_rows = task
    rows_out: List[dict] = []

    for hit in retrieved_rows:
        raw_passage = hit.get("raw", "")
        evaluated = evaluate_passage(query_text, raw_passage)
        for mode in MODES:
            m_dict = evaluated[mode]
            entry = {
                "ID": hit["ID"],
                "rank": int(hit["rank"]),
                "doc_id": int(hit["doc_id"]),
                "mode": mode,
            }
            for m in METRICS:
                entry[m] = m_dict[m]
                entry[m + "_window"] = m_dict[m + "_window"]
            rows_out.append(entry)

    return query_idx, rows_out

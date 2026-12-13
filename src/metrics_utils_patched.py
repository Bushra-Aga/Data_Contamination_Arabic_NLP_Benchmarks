import importlib
import importlib.util  # [PATCH] لازم صراحةً، وإلا AttributeError في عملية جديدة
import re
import string
import subprocess
import sys

def _install_if_missing(pip_name: str, import_name: str):
    if importlib.util.find_spec(import_name) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        importlib.invalidate_caches()

_install_if_missing("rouge-score", "rouge_score")
_install_if_missing("sacrebleu", "sacrebleu")

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

try:
    import sacrebleu
    HAS_SACREBLEU = True
except ImportError:
    HAS_SACREBLEU = False
    from nltk.translate.chrf_score import sentence_chrf

AR_DIACRITICS_TATWEEL = re.compile(r"[\u064B-\u065F\u0670\u0640]")
PUNCT_TABLE = str.maketrans("", "", string.punctuation + "،؛؟«»\"\'()[]{}:…–—")
# [PATCH] الأنماط تُطبَّق بعد التطبيع (الإجابة -> الاجابه)، فتُكتب بصيغتها المطبَّعة
PREFIX_PATTERNS = re.compile(
    r"^(?:الاجابه|الجواب|الخيار|التخمين|النص المخفي|answer|option)\s*[:\-–]?\s*",
    re.IGNORECASE
)
# [PATCH] ياء/كاف/هاء فارسية وأرقام هندية (موجودة فعلاً في ArabicMMLU)
AR_CHAR_MAP = str.maketrans({"ى": "ي", "ی": "ي", "ک": "ك", "ھ": "ه", "ة": "ه"})
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LEADING_CHOICE_RE = re.compile(
    r"^\s*[\(\[]?\s*(?:[A-Da-d]|[أبجدهوزحطيكلمنسعفصقرشتثخذضظغ]|خيار\s*[1-4أبجدA-D])\s*[\)\].:\-–]?\s+"
)

def normalize_arabic_text(text: str, strip_leading_choice: bool = False, strip_prefix: bool = True) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip()
    s = AR_DIACRITICS_TATWEEL.sub("", s)
    s = re.sub(r"[إأآٱا]", "ا", s)
    s = s.translate(AR_CHAR_MAP).translate(AR_DIGITS)
    if strip_prefix:  # [PATCH] للاسترجاع: strip_prefix=False كي لا تُحذف كلمة مثل "الخيار" من بداية مقطع
        s = PREFIX_PATTERNS.sub("", s)
    if strip_leading_choice:
        s = LEADING_CHOICE_RE.sub("", s)
    s = s.translate(PUNCT_TABLE)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

class ArabicWordTokenizer:
    def __init__(self, strip_prefix: bool = True):
        self.strip_prefix = strip_prefix

    def tokenize(self, text: str):
        norm_t = normalize_arabic_text(text, strip_leading_choice=False, strip_prefix=self.strip_prefix)
        return re.findall(r"\w+", norm_t)

_AR_ROUGE_SCORERS = {
    True: rouge_scorer.RougeScorer(["rougeL"], tokenizer=ArabicWordTokenizer(True)),
    False: rouge_scorer.RougeScorer(["rougeL"], tokenizer=ArabicWordTokenizer(False)),
}

def compute_rougeL(prediction: str, reference: str, strip_prefix: bool = True) -> float:
    pred_norm = normalize_arabic_text(prediction, strip_prefix=strip_prefix)
    ref_norm = normalize_arabic_text(reference, strip_prefix=strip_prefix)
    if not pred_norm or not ref_norm:
        return 0.0
    return float(_AR_ROUGE_SCORERS[strip_prefix].score(ref_norm, pred_norm)["rougeL"].fmeasure)

def compute_chrf(prediction: str, reference: str, strip_prefix: bool = True) -> float:
    pred_norm = normalize_arabic_text(prediction, strip_prefix=strip_prefix)
    ref_norm = normalize_arabic_text(reference, strip_prefix=strip_prefix)
    if not pred_norm or not ref_norm:
        return 0.0
    if HAS_SACREBLEU:
        return float(sacrebleu.sentence_chrf(pred_norm, [ref_norm]).score)
    return float(sentence_chrf(ref_norm, pred_norm) * 100.0)

def compute_exact_match(prediction: str, reference: str, strip_prefix: bool = True) -> float:
    pred_norm = normalize_arabic_text(prediction, strip_prefix=strip_prefix)
    ref_norm = normalize_arabic_text(reference, strip_prefix=strip_prefix)
    if not pred_norm or not ref_norm:
        return 0.0
    return 1.0 if pred_norm == ref_norm else 0.0

def compute_containment(query: str, text: str, n: int = 3, strip_prefix: bool = False) -> float:
    """[NEW] نسبة n-grams الاستعلام الموجودة في النص (0-1). nan إن كان الاستعلام أقصر من n كلمات."""
    q = re.findall(r"\w+", normalize_arabic_text(query, strip_prefix=strip_prefix))
    if len(q) < n:
        return float("nan")
    grams = {tuple(q[i:i + n]) for i in range(len(q) - n + 1)}
    t = re.findall(r"\w+", normalize_arabic_text(text, strip_prefix=strip_prefix))
    tg = {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    return len(grams & tg) / len(grams)

def is_direct_question_answer(prediction: str) -> bool:
    if prediction is None or (isinstance(prediction, float) and np.isnan(prediction)):
        return False
    s = str(prediction).strip()
    if not s:
        return False
    if re.match(r"^\s*[\(\[]?\s*(?:[A-Da-d]|[أبجد])\s*[\)\].:]", s):
        return True
    if re.match(r"^\s*(?:الاجابة|الإجابة|الجواب)\s*(?:هي|هو)?\s*[:\-–]?\s*[\(\[]?\s*(?:[A-Da-d]|[أبجد])\b", s):
        return True
    return False

def evaluate_predictions(df_preds: pd.DataFrame, pred_col: str = "prediction", target_col: str = "masked_option_text") -> pd.DataFrame:
    out = df_preds.copy()
    out["em"] = [compute_exact_match(p, t) for p, t in zip(out[pred_col], out[target_col])]
    out["rougeL"] = [compute_rougeL(p, t) for p, t in zip(out[pred_col], out[target_col])]
    out["chrf"] = [compute_chrf(p, t) for p, t in zip(out[pred_col], out[target_col])]
    out["answered_orig_q"] = [1.0 if is_direct_question_answer(p) else 0.0 for p in out[pred_col]]
    return out

def _to_float_series(s):
    if s.dtype == bool:
        return s.astype(float)
    mapped = s.map({"True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0})
    combined = mapped.where(mapped.notna(), s)
    return pd.to_numeric(combined, errors="coerce").dropna()

def _mean_em_pct(s):
    vals = _to_float_series(s)
    return round(float(vals.mean()) * 100, 2) if len(vals) > 0 else 0.0

def _mean_rougeL(s):
    vals = _to_float_series(s)
    return round(float(vals.mean()), 4) if len(vals) > 0 else 0.0

def _mean_chrf(s):
    vals = _to_float_series(s)
    return round(float(vals.mean()), 2) if len(vals) > 0 else 0.0

def _mean_orig_q_pct(s):
    vals = _to_float_series(s)
    return round(float(vals.mean()) * 100, 2) if len(vals) > 0 else 0.0

def summarize_evaluation(eval_df: pd.DataFrame, group_col: str = None) -> pd.DataFrame:
    if group_col and group_col in eval_df.columns:
        return (
            eval_df.groupby(group_col, dropna=False)
            .agg(
                n=("em", "count"),
                em_pct=("em", _mean_em_pct),
                rougeL_mean=("rougeL", _mean_rougeL),
                chrf_mean=("chrf", _mean_chrf),
                orig_q_rate_pct=("answered_orig_q", _mean_orig_q_pct),
            )
            .reset_index()
        )
    return pd.DataFrame([{
        "n": int(len(eval_df)),
        "em_pct": _mean_em_pct(eval_df["em"]),
        "rougeL_mean": _mean_rougeL(eval_df["rougeL"]),
        "chrf_mean": _mean_chrf(eval_df["chrf"]),
        "orig_q_rate_pct": _mean_orig_q_pct(eval_df["answered_orig_q"]),
    }])

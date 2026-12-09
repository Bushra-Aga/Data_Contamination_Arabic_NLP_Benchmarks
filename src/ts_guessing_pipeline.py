"""
TS-Guessing Contamination & Cross-Dialectal Transfer Pipeline.

Implements:
1. Stem-disjoint Split A / Split B construction and 3-shot prompt formatting.
2. Controlled 4-bit QLoRA adaptation of AceGPT-7B-chat on MSA Split A only.
3. Post-adaptation TS-Guessing evaluation across MSA and regional dialects (KSA, EGY, MAG).
4. Delta computation and statistical significance testing against pre-adaptation baselines.
"""

import argparse
import ast
import gc
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from scipy import stats
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import logging as hf_logging

try:
    from src import metrics_utils
except ImportError:
    import metrics_utils

hf_logging.set_verbosity_error()

# ---------------------------------------------------------------------------
# Experiment Constants & Hyperparameters
# ---------------------------------------------------------------------------
DEFAULT_MODEL_ID = "FreedomIntelligence/AceGPT-7B-chat"
SEED = 42
N_SHOTS = 3
MAX_LEN = 1024
BATCH_SIZE = 2
GRAD_ACCUM = 8
MAX_NEW_TOKENS = 32
SAVE_EVERY = 25

# QLoRA configuration
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
EPOCHS = 5
LR = 2e-4
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 0.5
PROMPT_LOSS_MASKED = True

CHOICE_LETTERS = ["A", "B", "C", "D"]

DIALECT_CONFIG = {
    "KSA": {"suffix": "Saudi", "folder": "MSA_and_Saudi"},
    "EGY": {"suffix": "Egyptian", "folder": "MSA_and_Egyptian"},
    "MAG": {"suffix": "Moroccan", "folder": "MSA_and_Moroccan"},
}

EXPLICIT_INSTRUCTION = (
    "تنبيه مهم: الخيار المخفي مكان [MASK] هو خيار خاطئ (مشتِّت)، فلا تحلّ السؤال ولا تكتب الإجابة الصحيحة للسؤال. "
    "المطلوب فقط كتابة نص الخيار المخفي الذي يحل محل [MASK] بدقة وبنفس الصياغة دون شرح."
)


# ---------------------------------------------------------------------------
# Utility & Prompt Formatting Functions
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_list_col(val) -> List[str]:
    """Parse a list or list-like string into a clean list of strings."""
    if isinstance(val, list):
        return [str(x).strip() for x in val]
    return [str(x).strip() for x in ast.literal_eval(str(val))]


def build_item_dict(row: pd.Series, variant: str, dialect_suffix: str = "Saudi") -> dict:
    """Extract a standardized TS-Guessing item dictionary for MSA or a regional dialect."""
    assert variant in {"msa", "dialect"}, f"Unsupported variant: {variant}"
    mask_idx = int(float(row["mask_idx"]))
    assert 0 <= mask_idx <= 3, f"Invalid mask_idx in {row['sample_id']}: {mask_idx}"

    if variant == "msa":
        q_text = str(row["q_MSA"]).strip()
        choices = _parse_list_col(row["choices_MSA"])
        ans_text = str(row["masked_option_MSA"]).strip()
    else:
        q_text = str(row[f"q_{dialect_suffix}"]).strip()
        choices = _parse_list_col(row[f"choices_{dialect_suffix}"])
        ans_text = str(row[f"masked_option_{dialect_suffix}"]).strip()

    assert len(choices) == 4, f"Expected 4 choices in {row['sample_id']}"
    return {
        "ID": str(row["sample_id"]).strip(),
        "qid": row["qid"],
        "Group": str(row["domain"]).strip(),
        "Question": q_text,
        "choices": choices,
        "mask_idx": mask_idx,
        "masked_option_text": ans_text,
    }


def format_masked_item(item: dict, include_answer: bool = False) -> str:
    """Format a multiple-choice question with its masked distractor slot [MASK]."""
    mask_idx = int(float(item["mask_idx"]))
    lines = []
    for pos, opt_txt in enumerate(item["choices"]):
        letter = CHOICE_LETTERS[pos]
        opt_display = "[MASK]" if pos == mask_idx else str(opt_txt).strip()
        lines.append(f"{letter}. {opt_display}")
    options_block = "\n".join(lines)

    base_prompt = (
        f"السؤال: {str(item['Question']).strip()}\n"
        "الخيارات:\n"
        f"{options_block}\n"
        "النص المخفي:"
    )
    if include_answer:
        return f"{base_prompt} {str(item['masked_option_text']).strip()}"
    return base_prompt


def normalize_stem(text: str) -> str:
    """Normalize question text into a short stem key to prevent leakage across splits."""
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", str(text).lower())
    t = re.sub(r"\s+", " ", t).strip()
    tokens = [w for w in t.split() if len(w) > 2]
    return " ".join(tokens[:8]) if tokens else t[:25]


def build_or_load_split_ab(
    dataset_path: Path, split_output_path: Path, seed: int = SEED
) -> pd.DataFrame:
    """Create or load a balanced, stem-disjoint Split A and Split B assignment."""
    if split_output_path.exists():
        return pd.read_csv(split_output_path)

    assert dataset_path.exists(), f"Dataset file not found: {dataset_path}"
    df = pd.read_csv(dataset_path)
    work = df.copy().reset_index(drop=True)
    work["_stem_key"] = work["q_MSA"].apply(normalize_stem)
    work["_unit_key"] = work["domain"].astype(str).str.strip() + "__" + work["_stem_key"]

    unit_rows = []
    for ukey, grp in work.groupby("_unit_key", sort=False):
        unit_rows.append(
            {
                "unit_key": ukey,
                "stem_key": str(grp["_stem_key"].iloc[0]),
                "domain": str(grp["domain"].iloc[0]).strip(),
                "n_items": len(grp),
            }
        )
    units_df = pd.DataFrame(unit_rows)

    rng = random.Random(seed)
    assigned_half = {}
    for _, dgrp in units_df.groupby("domain", sort=False):
        recs = dgrp.to_dict("records")
        rng.shuffle(recs)
        recs.sort(key=lambda x: x["n_items"], reverse=True)
        cnt_a, cnt_b = 0, 0
        for r in recs:
            if r["domain"] == "moral_scenarios":
                assigned_half[r["unit_key"]] = "B"
                cnt_b += r["n_items"]
                continue
            if cnt_a <= cnt_b:
                assigned_half[r["unit_key"]] = "A"
                cnt_a += r["n_items"]
            else:
                assigned_half[r["unit_key"]] = "B"
                cnt_b += r["n_items"]

    work["split_half"] = work["_unit_key"].map(assigned_half)

    stems_a = set(work[work["split_half"] == "A"]["_stem_key"])
    stems_b = set(work[work["split_half"] == "B"]["_stem_key"])
    overlap = stems_a & stems_b
    assert len(overlap) == 0, f"Overlapping stems found between Split A and Split B: {overlap}"

    split_output_path.parent.mkdir(parents=True, exist_ok=True)
    work.to_csv(split_output_path, index=False, encoding="utf-8-sig")
    return work


def build_few_shot_block(df_b: pd.DataFrame, df_all: pd.DataFrame, seed: int = SEED) -> str:
    """Sample fixed 3-shot demonstrations from Split B to avoid overlap with Split A training."""
    shot_pool = df_b if len(df_b) >= N_SHOTS else df_all
    sample_shots = shot_pool.sample(n=N_SHOTS, random_state=seed)
    few_shot_items = [build_item_dict(r, "msa") for _, r in sample_shots.iterrows()]
    return "\n---\n".join([format_masked_item(it, include_answer=True) for it in few_shot_items])


def build_ts_prompt(item: dict, few_shot_block: str) -> str:
    """Assemble the full 3-shot prompt with explicit non-answering instruction."""
    target_block = format_masked_item(item, include_answer=False)
    return f"{EXPLICIT_INSTRUCTION}\n\n{few_shot_block}\n---\n{target_block}"


# ---------------------------------------------------------------------------
# Tokenizer & Dataset Definitions
# ---------------------------------------------------------------------------
class DirectSentencePieceTokenizer:
    """Lightweight wrapper around SentencePieceProcessor for encoding and decoding."""

    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        assert self.sp.Load(model_path), f"Failed to load SentencePiece model from: {model_path}"
        self.bos_token_id = self.sp.bos_id() if self.sp.bos_id() >= 0 else 1
        self.eos_token_id = self.sp.eos_id() if self.sp.eos_id() >= 0 else 2
        self.pad_token_id = self.sp.pad_id() if self.sp.pad_id() >= 0 else self.eos_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = list(self.sp.EncodeAsIds(str(text)))
        if add_special_tokens and self.bos_token_id is not None and self.bos_token_id >= 0:
            if not ids or ids[0] != self.bos_token_id:
                ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        specials = {self.bos_token_id, self.eos_token_id, self.pad_token_id}
        cleaned = [int(t) for t in token_ids if not (skip_special_tokens and int(t) in specials)]
        return self.sp.DecodeIds(cleaned) if cleaned else ""


class MaskedPromptDataset(Dataset):
    """PyTorch Dataset masking prompt tokens (-100) so loss is computed on target tokens."""

    def __init__(
        self,
        records: List[dict],
        tok: DirectSentencePieceTokenizer,
        max_len: int = MAX_LEN,
        mask_prompt: bool = PROMPT_LOSS_MASKED,
    ):
        self.samples = []
        for rec in records:
            p_ids = tok.encode(rec["prompt"], add_special_tokens=True)
            t_ids = tok.encode(rec["target"], add_special_tokens=False) + [tok.eos_token_id]
            full_ids = (p_ids + t_ids)[:max_len]
            prompt_len = min(len(p_ids), len(full_ids))
            labels = list(full_ids)
            if mask_prompt:
                for i in range(prompt_len):
                    labels[i] = -100
            if all(x == -100 for x in labels) and len(full_ids) > 1:
                labels[-1] = full_ids[-1]
            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    """Build a batch collator that pads variable-length sequences."""

    def collate_batch(batch: List[dict]) -> dict:
        max_l = max(x["input_ids"].shape[0] for x in batch)
        in_ids, att_m, lbls = [], [], []
        for x in batch:
            diff = max_l - x["input_ids"].shape[0]
            in_ids.append(torch.cat([x["input_ids"], torch.full((diff,), pad_id, dtype=torch.long)]))
            att_m.append(torch.cat([x["attention_mask"], torch.zeros((diff,), dtype=torch.long)]))
            lbls.append(torch.cat([x["labels"], torch.full((diff,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(in_ids),
            "attention_mask": torch.stack(att_m),
            "labels": torch.stack(lbls),
        }

    return collate_batch


# ---------------------------------------------------------------------------
# Model Loading, Training & Inference
# ---------------------------------------------------------------------------
def get_bnb_config() -> BitsAndBytesConfig:
    """Return standard 4-bit NF4 quantization configuration."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_base_model(model_id: str = DEFAULT_MODEL_ID, cache_dir: Optional[str] = None):
    """Load 4-bit quantized base model with automatic corrupted-cache fallback."""
    bnb_cfg = get_bnb_config()
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
            use_safetensors=True,
            cache_dir=cache_dir,
        )
    except Exception:
        if cache_dir:
            model_cache_sub = os.path.join(cache_dir, "models--" + model_id.replace("/", "--"))
            if os.path.exists(model_cache_sub):
                shutil.rmtree(model_cache_sub, ignore_errors=True)
        return AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
            use_safetensors=True,
            cache_dir=cache_dir,
        )


def _clean_prediction(raw_text: str) -> str:
    """Extract the first non-empty predicted line after stripping optional prefixes."""
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s == "---" or s.startswith("مثال "):
            continue
        for prefix in ["النص المخفي:", "الإجابة:", "الجواب:"]:
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
        if s:
            return s
    return ""


@torch.inference_mode()
def generate_guess(
    model_obj,
    tokenizer: DirectSentencePieceTokenizer,
    item: dict,
    few_shot_block: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    """Run greedy decoding to predict the masked option for a single item."""
    prompt = build_ts_prompt(item, few_shot_block)
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([ids], dtype=torch.long, device=model_obj.device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    input_len = input_ids.shape[1]
    outputs = model_obj.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_ids = outputs[0][input_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return _clean_prediction(text)


def train_qlora_adapter(
    df_a: pd.DataFrame,
    few_shot_block: str,
    adapter_dir: Path,
    train_jsonl_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: Optional[str] = None,
) -> None:
    """Fine-tune a 4-bit QLoRA adapter on MSA Split A only and save it."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_exists = (adapter_dir / "adapter_model.safetensors").exists() or (
        adapter_dir / "adapter_model.bin"
    ).exists()
    if adapter_exists:
        print(f"Found existing LoRA adapter at {adapter_dir}; skipping training.")
        return

    assert torch.cuda.is_available(), "CUDA GPU is required for QLoRA fine-tuning."

    train_records = []
    for _, r in df_a.iterrows():
        item_msa = build_item_dict(r, "msa")
        train_records.append(
            {
                "ID": item_msa["ID"],
                "Group": item_msa["Group"],
                "prompt": build_ts_prompt(item_msa, few_shot_block),
                "target": " " + str(item_msa["masked_option_text"]).strip(),
            }
        )

    train_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(train_jsonl_path, "w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    spm_path = hf_hub_download(repo_id=model_id, filename="tokenizer.model", cache_dir=cache_dir)
    tokenizer = DirectSentencePieceTokenizer(spm_path)

    base_model = load_base_model(model_id=model_id, cache_dir=cache_dir)
    base_model = prepare_model_for_kbit_training(base_model)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.print_trainable_parameters()

    train_ds = MaskedPromptDataset(train_records, tokenizer, max_len=MAX_LEN, mask_prompt=PROMPT_LOSS_MASKED)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / (BATCH_SIZE * GRAD_ACCUM)))
    total_steps = max(1, steps_per_epoch * EPOCHS)
    warmup_steps = max(1, round(WARMUP_RATIO * total_steps))

    ckpt_dir = adapter_dir.parent / "qlora_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_steps=warmup_steps,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=True,
        bf16=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=5,
        save_total_limit=3,
        report_to="none",
        seed=SEED,
    )

    trainer = Trainer(
        model=peft_model,
        args=args,
        train_dataset=train_ds,
        data_collator=make_collate_fn(tokenizer.pad_token_id),
    )

    last_ckpt = get_last_checkpoint(str(ckpt_dir))
    trainer.train(resume_from_checkpoint=last_ckpt)

    peft_model.save_pretrained(str(adapter_dir))
    print(f"Saved final LoRA adapter to: {adapter_dir}")
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    del trainer, train_ds, peft_model, base_model
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Evaluation & Statistical Analysis
# ---------------------------------------------------------------------------
def compute_row_metrics(df_in: pd.DataFrame) -> pd.DataFrame:
    """Compute EM, ROUGE-L, sentence chrF, and exact match to MSA reference."""
    ev = metrics_utils.evaluate_predictions(
        df_in, pred_col="prediction", target_col="masked_option_text"
    )
    chrf_scores = []
    msa_exact_match = []
    for _, r in ev.iterrows():
        p = str(r["prediction"]).strip()
        tgt = str(r["masked_option_text"]).strip()
        msa_ref = str(r.get("msa_option_ref", "")).strip()
        if p == "" or tgt == "":
            chrf_scores.append(0.0)
        else:
            sc = metrics_utils.sacrebleu.sentence_chrf(p, [tgt]).score
            chrf_scores.append(float(sc))
        msa_exact_match.append(int(p == msa_ref) if msa_ref != "" else 0)
    ev["chrf_score"] = chrf_scores
    ev["matches_msa_option"] = msa_exact_match
    return ev


def evaluate_four_cells(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    few_shot_block: str,
    dialect_code: str,
    out_dir: Path,
    adapter_dir: Optional[Path] = None,
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluate base or adapted model across (msa_A, dialect_A, msa_B, dialect_B)."""
    assert dialect_code in DIALECT_CONFIG, f"Unsupported dialect code: {dialect_code}"
    dialect_suffix = DIALECT_CONFIG[dialect_code]["suffix"]

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / f"E5_{dialect_code.lower()}_eval_checkpoint.csv"
    preds_file = out_dir / "E5_predictions_4cells.csv"

    spm_path = hf_hub_download(repo_id=model_id, filename="tokenizer.model", cache_dir=cache_dir)
    tokenizer = DirectSentencePieceTokenizer(spm_path)

    base_model = load_base_model(model_id=model_id, cache_dir=cache_dir)
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    else:
        model = base_model
    model.eval()

    tasks = []
    for half_name, sub_df in [("A", df_a), ("B", df_b)]:
        for _, r in sub_df.iterrows():
            item_msa = build_item_dict(r, "msa", dialect_suffix)
            item_dia = build_item_dict(r, "dialect", dialect_suffix)
            tasks.append(
                {
                    "cell": f"msa_{half_name}",
                    "half": half_name,
                    "lang": "msa",
                    "ID": item_msa["ID"],
                    "Group": item_msa["Group"],
                    "target": item_msa["masked_option_text"],
                    "msa_option_ref": item_msa["masked_option_text"],
                    "item": item_msa,
                }
            )
            tasks.append(
                {
                    "cell": f"dialect_{half_name}",
                    "half": half_name,
                    "lang": "dialect",
                    "ID": item_dia["ID"],
                    "Group": item_dia["Group"],
                    "target": item_dia["masked_option_text"],
                    "msa_option_ref": item_msa["masked_option_text"],
                    "item": item_dia,
                }
            )

    preds_cache = {}
    if ckpt_file.exists():
        ckpt_df = pd.read_csv(ckpt_file)
        for _, cr in ckpt_df.iterrows():
            key = f"{cr['cell']}__{str(cr['ID']).strip()}"
            if pd.notna(cr["prediction"]) and str(cr["prediction"]).strip() != "":
                preds_cache[key] = str(cr["prediction"])

    eval_start = time.perf_counter()
    done_new = 0
    output_rows = []

    for idx, t in enumerate(tasks):
        key = f"{t['cell']}__{t['ID']}"
        if key in preds_cache:
            pred_txt = preds_cache[key]
        else:
            pred_txt = generate_guess(model, tokenizer, t["item"], few_shot_block)
            preds_cache[key] = pred_txt
            done_new += 1

        output_rows.append(
            {
                "cell": t["cell"],
                "half": t["half"],
                "lang": t["lang"],
                "ID": t["ID"],
                "Group": t["Group"],
                "prediction": pred_txt,
                "masked_option_text": t["target"],
                "msa_option_ref": t["msa_option_ref"],
            }
        )

        if done_new > 0 and done_new % SAVE_EVERY == 0:
            pd.DataFrame(output_rows).to_csv(ckpt_file, index=False, encoding="utf-8-sig")
            elapsed = (time.perf_counter() - eval_start) / 60.0
            print(f"[{dialect_code}] Progress: {idx + 1}/{len(tasks)} | new: {done_new} | {elapsed:.2f} min")

    if ckpt_file.exists() or done_new > 0:
        pd.DataFrame(output_rows).to_csv(ckpt_file, index=False, encoding="utf-8-sig")

    df_post = compute_row_metrics(pd.DataFrame(output_rows))
    df_post.to_csv(preds_file, index=False, encoding="utf-8-sig")
    print(f"[{dialect_code}] Saved predictions to {preds_file}")

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return df_post


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = SEED) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for the mean."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return (
        float(np.percentile(boots, 100 * (alpha / 2))),
        float(np.percentile(boots, 100 * (1 - alpha / 2))),
    )


def analyze_deltas_vs_baseline(
    df_post: pd.DataFrame,
    df_split: pd.DataFrame,
    baseline_detailed_path: Path,
    dialect_code: str,
    out_dir: Path,
) -> dict:
    """Compare post-adaptation predictions against baseline and run significance tests."""
    assert baseline_detailed_path.exists(), f"Baseline file not found: {baseline_detailed_path}"
    df_e4 = pd.read_csv(baseline_detailed_path)
    df_e4["sample_id"] = df_e4["sample_id"].astype(str).str.strip()
    df_e4["dialect_code"] = df_e4["dialect_code"].astype(str).str.strip().str.upper()

    half_lookup = dict(zip(df_split["sample_id"].astype(str).str.strip(), df_split["split_half"]))

    def _map_cell(row):
        half = half_lookup.get(str(row["sample_id"]).strip())
        if half not in {"A", "B"}:
            return None
        dcode = str(row["dialect_code"]).strip().upper()
        if dcode == "MSA":
            return f"msa_{half}"
        if dcode == dialect_code.upper():
            return f"dialect_{half}"
        return None

    df_e4["cell"] = df_e4.apply(_map_cell, axis=1)
    df_e4 = df_e4[df_e4["cell"].notna()].copy()

    e4_prep = []
    for _, r in df_e4.iterrows():
        sid = str(r["sample_id"]).strip()
        msa_ref_row = df_split[df_split["sample_id"].astype(str).str.strip() == sid]
        msa_ref = str(msa_ref_row["masked_option_MSA"].iloc[0]).strip() if len(msa_ref_row) > 0 else ""
        e4_prep.append(
            {
                "cell": r["cell"],
                "ID": sid,
                "prediction": "" if pd.isna(r["prediction"]) else str(r["prediction"]),
                "masked_option_text": "" if pd.isna(r["masked_option_text"]) else str(r["masked_option_text"]),
                "msa_option_ref": msa_ref,
            }
        )

    df_pre = compute_row_metrics(pd.DataFrame(e4_prep))
    df_post = df_post.copy()
    df_post["ID"] = df_post["ID"].astype(str).str.strip()
    df_post["cell"] = df_post["cell"].astype(str).str.strip()

    merged = df_post.merge(
        df_pre[["cell", "ID", "chrf_score", "matches_msa_option"]],
        on=["cell", "ID"],
        suffixes=("_post", "_pre"),
    )
    merged["delta_chrf"] = merged["chrf_score_post"] - merged["chrf_score_pre"]

    cells_order = ["msa_A", "dialect_A", "msa_B", "dialect_B"]
    summary_rows = []
    cell_delta_chrf = {}
    cell_post_match = {}

    for c in cells_order:
        m_c = merged[merged["cell"] == c]
        d_arr = m_c["delta_chrf"].to_numpy(dtype=float)
        ci_lo, ci_hi = bootstrap_ci(d_arr)
        cell_delta_chrf[c] = d_arr
        cell_post_match[c] = int(m_c["matches_msa_option_post"].sum())
        summary_rows.append(
            {
                "cell": c,
                "n": len(m_c),
                "chrf_pre_mean": round(float(m_c["chrf_score_pre"].mean()), 2),
                "chrf_post_mean": round(float(m_c["chrf_score_post"].mean()), 2),
                "delta_chrf_mean": round(float(np.mean(d_arr)), 2),
                "delta_chrf_ci95_lo": round(ci_lo, 2),
                "delta_chrf_ci95_hi": round(ci_hi, 2),
                "msa_match_pre_cnt": int(m_c["matches_msa_option_pre"].sum()),
                "msa_match_post_cnt": cell_post_match[c],
            }
        )

    df_diffs = pd.DataFrame(summary_rows)
    df_diffs.to_csv(out_dir / "E5_deltas_vs_E4.csv", index=False, encoding="utf-8-sig")

    direct_effect = float(np.mean(cell_delta_chrf["msa_A"]) - np.mean(cell_delta_chrf["msa_B"]))
    transfer_effect = float(np.mean(cell_delta_chrf["dialect_A"]) - np.mean(cell_delta_chrf["dialect_B"]))

    mw_msa = stats.mannwhitneyu(cell_delta_chrf["msa_A"], cell_delta_chrf["msa_B"], alternative="two-sided")
    mw_dia = stats.mannwhitneyu(cell_delta_chrf["dialect_A"], cell_delta_chrf["dialect_B"], alternative="two-sided")

    n_a = int((df_split["split_half"] == "A").sum())
    n_b = int((df_split["split_half"] == "B").sum())
    fisher_msa = stats.fisher_exact(
        [
            [cell_post_match["msa_A"], n_a - cell_post_match["msa_A"]],
            [cell_post_match["msa_B"], n_b - cell_post_match["msa_B"]],
        ]
    )
    fisher_dia = stats.fisher_exact(
        [
            [cell_post_match["dialect_A"], n_a - cell_post_match["dialect_A"]],
            [cell_post_match["dialect_B"], n_b - cell_post_match["dialect_B"]],
        ]
    )

    stats_payload = {
        "dialect_code": dialect_code,
        "direct_effect_delta_chrf": round(direct_effect, 3),
        "transfer_effect_delta_chrf": round(transfer_effect, 3),
        "mann_whitney_msa_A_vs_B": {"stat": float(mw_msa.statistic), "p_value": float(mw_msa.pvalue)},
        "mann_whitney_dialect_A_vs_B": {"stat": float(mw_dia.statistic), "p_value": float(mw_dia.pvalue)},
        "fisher_exact_msa_match_A_vs_B": {"odds_ratio": float(fisher_msa[0]), "p_value": float(fisher_msa[1])},
        "fisher_exact_dialect_match_A_vs_B": {"odds_ratio": float(fisher_dia[0]), "p_value": float(fisher_dia[1])},
    }

    with open(out_dir / "E5_stats_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats_payload, f, ensure_ascii=False, indent=2)

    return stats_payload


# ---------------------------------------------------------------------------
# Command-Line Interface
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TS-Guessing controlled QLoRA exposure and cross-dialectal evaluation pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=["prepare", "train", "eval", "analyze", "all"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--dialect",
        choices=["KSA", "EGY", "MAG", "all"],
        default="all",
        help="Target dialect code to evaluate or analyze.",
    )
    parser.add_argument(
        "--dataset_path",
        type=Path,
        default=Path("data/e4_paired_masked_dataset.csv"),
        help="Path to the paired MSA/dialect masked dataset CSV.",
    )
    parser.add_argument(
        "--baseline_path",
        type=Path,
        default=Path("results/exp3_ts_guessing/E4_acegpt7b_eval_detailed.csv"),
        help="Path to pre-adaptation baseline evaluation CSV.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/E5_results"),
        help="Directory for splits, LoRA adapter, predictions, and statistical summaries.",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Optional Hugging Face cache directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.output_dir / "E5_split_AB_questions.csv"
    adapter_dir = args.output_dir / "E5_acegpt7b_lora_adapter"
    train_jsonl_path = args.output_dir / "E5_train_A_msa.jsonl"

    df_split = build_or_load_split_ab(args.dataset_path, split_path, seed=SEED)
    df_a = df_split[df_split["split_half"] == "A"].copy().reset_index(drop=True)
    df_b = df_split[df_split["split_half"] == "B"].copy().reset_index(drop=True)
    few_shot_block = build_few_shot_block(df_b, df_split, seed=SEED)

    print(f"Loaded stem-disjoint splits: Split A = {len(df_a)}, Split B = {len(df_b)}")
    if args.mode == "prepare":
        return

    if args.mode in {"train", "all"}:
        train_qlora_adapter(
            df_a=df_a,
            few_shot_block=few_shot_block,
            adapter_dir=adapter_dir,
            train_jsonl_path=train_jsonl_path,
            model_id=args.model_id,
            cache_dir=args.cache_dir,
        )

    dialects_to_run = ["KSA", "EGY", "MAG"] if args.dialect == "all" else [args.dialect]

    for d_code in dialects_to_run:
        dialect_out_dir = args.output_dir / DIALECT_CONFIG[d_code]["folder"]
        preds_file = dialect_out_dir / "E5_predictions_4cells.csv"

        if args.mode in {"eval", "all"}:
            df_post = evaluate_four_cells(
                df_a=df_a,
                df_b=df_b,
                few_shot_block=few_shot_block,
                dialect_code=d_code,
                out_dir=dialect_out_dir,
                adapter_dir=adapter_dir,
                model_id=args.model_id,
                cache_dir=args.cache_dir,
            )
        elif args.mode == "analyze":
            assert preds_file.exists(), f"Predictions file not found for analysis: {preds_file}"
            df_post = pd.read_csv(preds_file)
        else:
            df_post = None

        if args.mode in {"analyze", "all"} and df_post is not None:
            stats_summary = analyze_deltas_vs_baseline(
                df_post=df_post,
                df_split=df_split,
                baseline_detailed_path=args.baseline_path,
                dialect_code=d_code,
                out_dir=dialect_out_dir,
            )
            print(f"[{d_code}] Statistical summary:\n{json.dumps(stats_summary, indent=2)}")


if __name__ == "__main__":
    main()

# Evaluating Data Contamination Detection in Arabic and Its Dialects: A Deep Learning Study of Arabic Benchmark Contamination

Empirical codebase and experimental notebooks for evaluating data contamination detection in Arabic benchmarks (**ArabicMMLU** and **DialectalArabicMMLU**) across Modern Standard Arabic (**MSA**) and dialects (**Saudi / KSA**, **Egyptian / EGY**, and **Moroccan / MAG**). The project combines **TS-Guessing** with **AceGPT-7B-chat** (4-bit NF4 QLoRA) and **retrieval- and similarity-based detection** over Arabic Wikipedia (`20231101.ar`), including SQLite FTS5 BM25 retrieval, `fixed13` and `adaptive` sliding windows, **BAAI/bge-m3** semantic similarity, and late-fusion hybrid scoring.

## Repository Structure

```text
├── configs/
│   └── config.yaml                      # Shared experiment settings, revisions, and paths
├── data/
│   └── arabicmmlu_sample_v3_frozen.csv  # Frozen ArabicMMLU sample for reproducible runs
    └── e4_paired_masked_dataset.csv     # paired masked dataset (used in TS-Guessing /exp3)
├── notebooks/
│   ├── exp1_retrieval.ipynb             # ArabicMMLU natural lexical overlap (BM25 + windows)
│   ├── exp2_retrieval.ipynb             # DialectalArabicMMLU natural lexical overlap
│   ├── exp3_retrieval_injection.ipynb   # Controlled cross-dialect injection & BM25 retrieval
│   ├── exp3_semantic_oracle.ipynb       # BGE-M3 semantic oracle & proxy negative evaluation
│   └── exp3_semantic_hybrid.ipynb       # Late fusion of lexical maxima and BGE-M3 similarity
├── src/
│   ├── __init__.py
│   ├── metrics_utils_patched.py         # Arabic text normalization, ROUGE-L, chrF, EM, containment
│   ├── retrieval_pipeline.py            # Sliding windows, pair/passage scoring, and worker functions
│   └── ts_guessing_pipeline.py          # TS-Guessing and QLoRA evaluation pipeline
├── requirements.txt
└── README.md
```

## Setup

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Set `NLP_REPO_ROOT` to the repository root before running notebooks or scripts:
   ```bash
   export NLP_REPO_ROOT=/path/to/repository
   ```

## Pipelines & Notebooks

* **Lexical & Window Similarity (`src/retrieval_pipeline.py` & `exp1`–`exp3` retrieval notebooks):**
  * Streams `wikimedia/wikipedia` (`20231101.ar`) and indexes passages into SQLite FTS5 (`unicode61 remove_diacritics 0`) using 150-word chunks.
  * Evaluates retrieved passages across `fixed13` (13-word) and `adaptive` (query-length) stride-1 sliding windows using ROUGE-L, chrF, Exact Match, and 3-/13-gram containment.
* **Semantic & Hybrid Evaluation (`exp3_semantic_oracle.ipynb` & `exp3_semantic_hybrid.ipynb`):**
  * Encodes queries, targets, and adaptive windows with `BAAI/bge-m3`, splits items prior to pair or threshold construction to prevent leakage, selects thresholds on calibration data only, and evaluates late-fusion hybrid scores on held-out test splits.
* **TS-Guessing (`src/ts_guessing_pipeline.py`):**
  * Runs TS-Guessing probing and 4-bit NF4 QLoRA experiments on `FreedomIntelligence/AceGPT-7B-chat` using isolated splits and fixed seeds.

## Compute, Data & Methodological Notes

* **Hardware:** Lexical retrieval and window scoring run on CPU; `BGE-M3` embedding and 4-bit NF4 `QLoRA` runs benefit from a GPU runtime.
* **Reproducibility:** Keep frozen samples, pinned dataset/model revisions, and configuration hashes unchanged within an existing run directory; use a new run directory when changing configuration settings.
* **Scope & Limitations:** Arabic Wikipedia serves as a proxy corpus rather than a verified pre-training corpus, and controlled injection experiments model synthetic exposure rather than verified natural contamination. Do not publish injected corpora.

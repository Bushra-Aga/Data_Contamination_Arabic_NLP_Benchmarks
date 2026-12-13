# Evaluating Data Contamination Detection in Arabic and Its Dialects: A Deep Learning Study of Arabic Benchmark Contamination

Empirical codebase and experimental notebooks for evaluating data contamination detection in Arabic benchmarks (**ArabicMMLU** and **DialectalArabicMMLU**) across Modern Standard Arabic (**MSA**) and dialects (**Saudi / KSA**, **Egyptian / EGY**, and **Moroccan / MAG**). The project combines **TS-Guessing** with **AceGPT-7B-chat** (4-bit NF4 QLoRA) and **retrieval- and similarity-based detection** over Arabic Wikipedia (`20231101.ar`), including SQLite FTS5 BM25 retrieval, `fixed13` and `adaptive` sliding windows, **BAAI/bge-m3** semantic similarity, and late-fusion hybrid scoring.

## Repository Structure

```text
├── configs/
│   └── config.yaml                      # Shared experiment settings, revisions, and paths
├── data/
│   └── arabicmmlu_sample_v3_frozen.csv  # Frozen ArabicMMLU sample for reproducible runs
├── notebooks/
│   ├── exp1_retrieval.ipynb             # ArabicMMLU natural lexical overlap (BM25 + windows)
│   ├── exp2_retrieval.ipynb             # DialectalArabicMMLU natural lexical overlap
│   ├── exp3_retrieval_injection.ipynb   # Controlled cross-dialect injection & BM25 retrieval
│   ├── exp3_semantic_oracle.ipynb       # BGE-M3 semantic oracle & proxy negative evaluation
│   └── exp3_semantic_hybrid.ipynb       # Late fusion of lexical maxima and BGE-M3 similarity
├── src/
│   ├── __init__.py
│   ├── arabic_text_and_metrics.py       # Arabic text normalization, ROUGE-L, chrF, EM, containment
│   ├── retrieval_pipeline.py            # Sliding windows, pair/passage scoring, and worker functions
│   └── ts_guessing_pipeline.py          # TS-Guessing and QLoRA evaluation pipeline
├── requirements.txt
└── README.md

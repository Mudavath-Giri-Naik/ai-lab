# Day 13 — Advanced RAG
Use the original Day 12 exercise policy files included here. The local comparison uses TF-IDF cosine and extractive answers; it does not call a language model. This is a re-indexed local baseline, not a reproduction of a prior Gemini/Chroma run.

Run from the ai-lab project root:
```
uv add numpy scikit-learn
uv run python day13/evaluate.py
uv run pytest day13/test_evaluate.py -q
```
For the curriculum's exact BM25 package and cross-encoder experiment, install dependencies and run (downloads model weights if not cached):
```
uv add rank-bm25 sentence-transformers
uv run python day13/evaluate.py --cross-encoder
```
The default local BM25 implementation uses the standard positive-IDF formula; rank_bm25 may produce different rankings. The cross-encoder reranks the hybrid top 10. No cross-encoder or LLM-generation result is claimed for the supplied run. Compare the complete generated results.json after execution. The local extractive answer score is a phrase-and-citation check, not human-rated LLM faithfulness. The 30 questions are a small, manually labelled exercise set, not a production benchmark. Review and demo remain instructor activities.

## Cross-encoder and Gemini results (added after the original local run)
The original `outputs/` files above are unchanged. New runs are in separate folders:
```
uv run python day13/evaluate.py --cross-encoder --out-dir day13/outputs/cross_encoder
uv run python day13/gemini_eval.py        # needs GEMINI_API_KEY in .env; cached, repeat runs make 0 API calls
```
- **Cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, real weights, `rank_bm25` BM25): hit@3 = MRR@3 = recall@3 = 1.0 for all four variants, so reranking showed no retrieval-metric gain on this set (it is at ceiling; P@3 = 0.333 is the maximum with one relevant chunk). Reranking added latency: p50 about 76 ms versus under 1 ms for the others.
- **Gemini generation** (`gemini_eval.py`, model `gemini-3.5-flash-lite`, top-3 context): see `outputs/gemini/summary.txt` and `results.json`. Grading is a strict phrase + citation check; one baseline answer ("approved by the employee's manager") is a correct paraphrase the strict check marks wrong.
- Cost is estimated from `day11/pricing.json` rates and token counts, not from an invoice. `.env` `MODEL=gemini-3.8-flash` has no recorded price, so it was not used.
- The 30 questions are a small exercise set; the 27 answerable ones have a single relevant chunk each, so differences between pipelines are not statistically meaningful.

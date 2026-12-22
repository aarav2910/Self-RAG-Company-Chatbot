# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Employee-handbook Q&A assistant built as an application-level Self-RAG workflow (LangGraph + LLM-judged reflection steps, not the paper's trained reflection tokens). Uses OpenAI `gpt-4o-mini` for all LLM steps and `text-embedding-3-small` for embeddings. `README.md` has the full node-by-node description and saved eval scores.

## Commands

No build, lint, or unit-test setup exists. Python 3.10+, `OPENAI_API_KEY` in a root `.env` (gitignored).

```bash
pip install -r requirements.txt
streamlit run app.py                              # chat UI (API key can be entered in sidebar)
python src/self_rag.py                            # CLI loop over the Self-RAG graph
python src/doc_preprocessing.py                   # (re)index docs/ into chroma_db/
python eval/eval_code/evaluate_retriever.py       # any single eval; run from repo root
```

Evals in `eval/eval_code/` (retriever, reranker, generator, self_rag_{quality,scope,toxicity,leakage,latency,cost}) use DeepEval, call OpenAI (cost money), read `eval/golden/*.jsonl`, and write to `eval/results/`. Running one is the "single test" equivalent. Note that results JSON files are tracked in git, so re-running an eval modifies them.

## Architecture

- `src/self_rag.py` — the LangGraph state machine (`State` TypedDict; nodes `decide_retrieval → retrieve → is_relevant → generate_from_context → is_sup ⇄ revise_answer → is_use`, with `rewrite_question` / `no_answer_found` fallbacks). Retry limits: 3 query rewrites (shared by relevance and usefulness failures), 2 answer revisions. `invoke_self_rag` is the entry point; it also appends a decline for any unrelated sub-request that `decide_retrieval` split off.
- `src/retriever.py` — `create_hybrid_retriever()`: equal-weight BM25 + Chroma `EnsembleRetriever`, K=5.
- `src/reranker.py` — optional cross-encoder rerank on top of the hybrid retriever. Experimental; adds heavy latency, and saved latency baselines were measured without it.
- `src/generator.py` — grounded answer generation, imported lazily by `generate_from_context`.
- `src/doc_preprocessing.py` — loads PDF/TXT/MD/DOCX from `docs/`, chunks (1300 chars, 200 overlap), embeds in batches of 32 into the persistent Chroma collection `document_chunks` at `chroma_db/` (gitignored). Self-RAG auto-indexes `docs/` when the collection is empty.
- `app.py` — Streamlit frontend; supports uploaded docs indexed for the session only.
- `extra/visualize_self_rag.ipynb` — graph visualization notebook.

## Gotchas

- Modules are imported normally (`import self_rag`, `import doc_preprocessing`) after inserting `src/` into `sys.path`; scripts do this themselves, so run them from any directory.
- Sibling modules in `src/` (`retriever`, `generator`, `reranker`) are imported by bare name after inserting `src/` into `sys.path`.
- The golden file `faithfullness_golden.jsonl` is misspelled intentionally; scripts reference that name.
- LangSmith tracing is wired via `@traceable`; `self_rag.py` maps legacy `LANGCHAIN_*` env vars to `LANGSMITH_*`.

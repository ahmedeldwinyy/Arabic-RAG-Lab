# Technical write-up: what I chose, why, and what failed

## The problem

Arabic retrieval breaks in ways English retrieval does not:

- the same word is written with or without diacritics (`إدارة` / `إِدَارَة`);
- alef, hamza and ya come in variants that people mix freely (`أ إ آ ا`, `ى ي`);
- ta-marbuta is written as ha in casual text (`الجودة` / `الجوده`);
- clitics are glued to the stem (`وإدارة`, `بالجودة`, `للجودة`);
- numbers appear in Arabic-Indic and Latin digits (`٢٠٢٤` / `2024`);
- PDF text layers often store Arabic shaped and mirrored.

A pipeline built on English assumptions treats every one of those as a different
string. That is the gap this project is built around.

## Design

Every stage is a separate module with a config block, so the ablation changes one
thing at a time:

1. **normalisation** (`text.py`): NFKC, diacritics, tatweel, letter unification,
   digit unification, punctuation removal, plus a light clitic stripper for
   lexical matching.
2. **chunking** (`chunking.py`): fixed window or sentence-aware packing, same
   520-character budget for both.
3. **embeddings** (`embeddings.py`): a real multilingual model
   (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dims, ONNX, CPU) with a
   deterministic hashing embedder as the no-download fallback.
4. **retrieval** (`store.py`, `lexical.py`, `rerank.py`): exact cosine search over
   a numpy matrix, BM25 over normalized tokens, reciprocal rank fusion, then a
   five-feature reranker (dense, lexical, IDF-weighted term coverage, phrase run,
   character 3-gram overlap).
5. **generation** (`generate.py`): Ollama if a local model answers, otherwise an
   extractive generator that quotes real sentences and cites the chunk.
6. **evaluation** (`evaluate.py`): a committed 50-question set with a gold
   document and a gold answer span per question.

## Results

See the README table. Summary of the ablation, hit@1:

- baseline 0.800
- + normalisation 0.800 (no change)
- + structure chunking 0.880
- + hybrid retrieval 0.940
- + reranking 0.960

## What failed, and what that taught me

**Normalisation alone changed nothing.** The row is identical to the baseline.
With a multilingual sentence encoder, `إدارة` and `إِدَارَة` already land close
together in vector space, so normalising the text adds no dense-retrieval signal.
It earns its place later: BM25 and the reranker's coverage feature are exact token
matchers, and that is where the gain shows up. If I had only measured the stage in
isolation I would have deleted a component that matters downstream. The lesson:
measure a component where it is used, not where it is convenient.

**PDF text extraction for Arabic is not solved by a heuristic.** Raw extraction of
Arabic PDFs produced in this environment came back mirrored, with 0.5 to 1.0
percent token overlap against the source. The repair heuristic raises that to
17 to 40 percent. Useful, not good enough, so the evaluation corpus is plain text
and `docs/pdf_notes.md` reports the numbers.

**No local LLM was available.** Ollama's download endpoints return 404 from this
environment, so every answer in the table was produced by the extractive
fallback. The Ollama path is implemented and tested against a stub HTTP server
(`tests/test_generate.py`) that speaks the same request and response shape, but I
did not run a real model and I am not going to pretend the LLM numbers exist.

**The offline embedder beat the model.** The deterministic hashing embedder scored
0.980 hit@1 against the multilingual model's 0.960 on this question set. That is
not evidence that feature hashing is better in general. Most of these questions
hinge on a name, a number or a date, and lexical matching is strong exactly there.
On paraphrase-heavy questions the model should win, and this question set does not
test that. I kept both backends and reported both numbers instead of quietly
picking the flattering one.

**Reranker weights are hand-set.** The five feature weights were chosen by
reasoning about the features, not tuned on a dev split. Tuning them on the same 50
questions that produce the headline number would be overfitting, so the weights
stay at round numbers and the honest statement is: this is an untuned reranker.

**Fifty questions is a small sample.** With n=50, the 95% Wilson interval around
0.96 hit@1 is roughly [0.87, 0.99] and around 0.80 it is [0.67, 0.89]. The overall
gain is well outside the noise; the individual 2-point steps are not, which is why
the README reports intervals and does not claim every stage is significant.

## What I would do next

1. Grow the question set to 300+ with paraphrase-heavy and multi-hop questions,
   and split dev/test so reranker weights and `max_chars` can be tuned honestly.
2. Replace the flat numpy index with FAISS or Qdrant and add incremental ingest.
3. Add a cross-encoder reranker over the top 20 candidates, then compare it
   against the feature model on the same questions.
4. Add an Arabic morphology analyzer (AraBERT or a light stemmer from
   Farasa/CAMeL) for the lexical side, and measure whether it beats clitic
   stripping.
5. Wire a real local model (Ollama or llama.cpp) and report LLM-mode grounding
   next to extractive grounding.
6. Add a regression gate in CI: the eval script already writes JSON, so a pull
   request that drops hit@1 below a threshold should fail.

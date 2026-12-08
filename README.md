# Arabic RAG Lab

Arabic-first retrieval-augmented question answering: Arabic-aware normalisation,
two chunking strategies, hybrid retrieval with reranking, answers that cite the
passage they came from, and a 50-question evaluation that regenerates every number
below with one command.

No API keys, no paid services, no accounts. The pipeline runs offline on a laptop;
if a local model is available it is used, and if it is not the extractive fallback
answers from real sentences.

## Results

50 Arabic questions, 43 documents, the same question set for every row. One CPU
core. Answers produced by the labelled extractive fallback (see
[what this does not do](#what-this-does-not-do)).

| configuration | hit@1 | hit@5 | mrr@10 | evidence@5 | answer accuracy |
|---|---|---|---|---|---|
| baseline: fixed chunks, no normalisation, dense only | 0.800 | 0.920 | 0.854 | 0.820 | 0.700 |
| + Arabic normalisation | 0.800 | 0.920 | 0.854 | 0.820 | 0.700 |
| + structure-aware chunking | 0.880 | 0.960 | 0.908 | 0.880 | 0.800 |
| + hybrid dense + BM25 retrieval | 0.940 | 0.980 | 0.960 | 0.940 | 0.900 |
| + feature reranking (full system) | **0.960** | **1.000** | **0.980** | **0.960** | **0.920** |
| full system, offline hashing embedder | 0.980 | 1.000 | 0.984 | 0.960 | 0.940 |

- `hit@k`: the gold document appears in the top k retrieved chunks.
- `evidence@k`: a retrieved chunk literally contains the gold answer string.
- `answer accuracy`: the generated answer contains the gold answer string.
- `mrr@10`: mean reciprocal rank of the first chunk from the gold document.

Steady-state cost per question on one CPU core: **54 ms median** with the
multilingual embedding model (100 ms at p90), 184 ms with the hashing embedder.
That covers embedding the query, retrieval, reranking and answering.

Two results worth reading before the table means anything to you:

1. **Normalisation on its own changed nothing.** With a multilingual sentence
   encoder, `إدارة` and `إِدَارَة` are already close in vector space. Normalisation
   pays off in BM25 and in the reranker's term-coverage feature, which are exact
   token matchers. Measured where it is used, it is part of a +16 point gain;
   measured alone, it is a no-op.
2. **The offline embedder beat the 384-dimensional model** on this set. Most of
   these questions hinge on a name, a number or a date, and lexical matching is
   strong exactly there. The question set has no paraphrase-heavy questions, so
   this is a statement about this set, not about embeddings in general. Both
   backends ship, and both numbers are reported.

With n=50, the 95% Wilson interval around 0.96 hit@1 is [0.87, 0.99] and around
0.80 it is [0.67, 0.89]. The overall gain is well outside that noise; individual
two-point steps are not.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # numpy + pypdf, and the `arabic_rag` package itself

# answer a question (uses the hashing embedder if no model is installed)
python -m arabic_rag.cli ask "كم يبلغ طول نهر النيل؟" --config configs/full.json
```

`pip install -e .` also puts an `arabic-rag` command on the path, so
`arabic-rag ask "..." --config configs/full.json` works the same way.

```
Q: كم يبلغ طول نهر النيل؟
A: يبلغ طول نهر النيل حوالي 6,650 كم (4,130 ميل) ... [1]
   نهر النيل هو المصدر الرئيسي للمياه في مصر والسودان ... [1]
mode=extractive model=extractive latency=1673 ms
sources:
 *[1] نهر-النيل :: يبلغ طول نهر النيل حوالي 6,650 كم (4,130 ميل) ...
  [2] نهر-النيل :: نهر النيل ... هُو نهرٌ تاريخي يتدفق في شمال شرق إفريقيا ...
```

The real output prints the full answer and every retrieved chunk, with the cited
ones marked `*`; it is shortened here for width.

Optional extras:

```bash
pip install -r requirements-embeddings.txt   # real multilingual embeddings (ONNX, CPU, ~470 MB download)

python -m arabic_rag.cli eval --config configs/full.json          # one configuration
python -m arabic_rag.cli ablate --presets configs/ablation.json   # the whole table above
python -m arabic_rag.cli search "ضمان الجودة" -k 3                # retrieval only
python -m arabic_rag.cli questions                                # validate the question set
python -m pytest                                                  # 52 tests
```

A local model is used automatically when Ollama is running on
`localhost:11434`; set `generation.backend` to `ollama` to require it, or to
`extractive` to force the fallback.

## How it works

```
data/corpus/*.txt,*.pdf
        |
        v
  loaders.py      plain text + PDF, with an Arabic PDF repair pass
        |
        v
  chunking.py     fixed windows  |  sentence-aware packing (+title, +overlap)
        |
        +--> embeddings.py ----> store.py      384-d vectors, exact cosine search
        |                       lexical.py     BM25 over normalised, clitic-stripped tokens
        v
  retrieval: top 40 dense  +  top 40 BM25  ->  reciprocal rank fusion
        |
        v
  rerank.py       dense .30 | lexical .20 | term coverage .25 | phrase .15 | char 3-gram .10
        |
        v
  generate.py     Ollama (if running)  |  extractive fallback that quotes and cites
        |
        v
  answer + citations + the passages it used
```

Every stage is a module with a config block in `configs/`, so the ablation changes
one thing at a time. `python -m arabic_rag.cli info --config configs/full.json`
prints what the index contains and which embedder built it.

## Why Arabic first

Almost every public RAG portfolio is English, and Arabic retrieval breaks in ways
English does not:

- diacritics are optional: `إدارة` and `إِدَارَة` are the same word;
- alef with or without hamza counts as one letter when matching, and so does alef
  maqsura against ya;
- ta-marbuta is often written as ha: `الجودة` / `الجوده`;
- clitics are glued to the stem: `وإدارة`, `بالجودة`, `للجودة`;
- numbers appear as `٢٠٢٤` and `2024`;
- PDF text layers store Arabic shaped and mirrored.

`text.py` handles the first five explicitly. The sixth is the honest weak spot,
documented in [docs/pdf_notes.md](docs/pdf_notes.md) with measured numbers.

## Chunking: two strategies, measured

Both strategies use the same 520-character budget, so the comparison isolates the
strategy rather than the size.

| strategy | chunks | mean chars | shortest | effect on hit@1 |
|---|---|---|---|---|
| `fixed` 520, no overlap | 636 | 478 | 4 | 0.800 |
| `structure` 520, 1-sentence overlap, title prefix | 995 | 407 | 12 | 0.880 |

`structure` splits on sentence boundaries, glues headings onto the next sentence,
packs sentences until the next would overflow, carries the last sentence into the
next chunk, and prefixes the document title to the text that gets embedded (the
cited text stays raw). It costs more chunks and a slightly larger index; it buys
boundary integrity. Knobs, trade-offs and what I did not test are in
[docs/chunking.md](docs/chunking.md).

## Evaluation

- **Question set**: `data/eval/questions.jsonl`, 50 questions, committed. Each has a
  gold document and a gold answer string that is verified to appear verbatim in
  that document (`python -m arabic_rag.cli questions` fails otherwise).
- **Corpus**: 43 Arabic Wikipedia articles, committed, with a provenance manifest
  (`data/corpus/manifest.json`, CC BY-SA 4.0).
- **Regenerate**: `python scripts/run_evaluation.py --offline` writes
  `reports/eval_results.json` and prints the table.
- **Metrics**: hit@k, mrr@10, evidence@k, answer accuracy, and AGS (answer
  grounding score: the share of the answer's content words that occur in the
  passages it cites). Definitions live at the top of `src/arabic_rag/evaluate.py`.
- **Caveat on AGS**: extractive answers are verbatim quotes, so their grounding is
  1.0 by construction. The number becomes informative in LLM mode, which is why the
  LLM path exists in the code even though it did not run here.

## What this does not do

- **No LLM numbers.** Ollama's download endpoints return 404 from the machine this
  was built on, so every answer in the table comes from the extractive fallback.
  The Ollama path is implemented and tested against a stub HTTP server that speaks
  the same request and response shape (`tests/test_generate.py`); no real model was
  run and no LLM result is claimed.
- **Arabic PDF extraction is weak.** Raw extraction of Arabic PDFs came back
  mirrored, at 0.5 to 1.0 percent token overlap with the source. The repair pass
  raises that to 17 to 40 percent. Usable as a fallback, not good enough to build
  an evaluation on, so the evaluation corpus is plain text.
- **The question set is factoid and small.** 50 questions, one corpus, no
  paraphrase or multi-hop questions. See the intervals above.
- **The reranker is hand-weighted.** Five features with round weights chosen by
  reasoning, not tuned on a dev split. Tuning them on the same 50 questions that
  produce the headline number would be overfitting.
- **Extractive selection is greedy.** It picks the best-covering sentences, so it
  sometimes adds a weakly related sentence from a neighbouring passage. A real LLM
  or a cross-encoder reranker fixes that.
- **The vector store is exact and in memory.** Fine for a few thousand chunks,
  wrong for millions.
- **One language pair.** Arabic documents, Arabic questions. Cross-lingual
  retrieval (English question, Arabic corpus) is untested.

## How it would scale

1. Swap the numpy index for FAISS or Qdrant, keep the same interface in `store.py`.
2. Incremental ingest: content-hash chunks so a changed document only re-embeds
   what changed (`embeddings.py` already caches by text hash).
3. Batch embeddings and run ingestion as a job; today it is a single process.
4. Add a cross-encoder reranker over the top 20 candidates, compare it against the
   feature model on the same questions.
5. Grow the question set to 300+ with a dev/test split, tune weights and
   `max_chars` on dev, and gate pull requests on hit@1 in CI.
6. Add an Arabic morphology analyzer (AraBERT or Farasa/CAMeL stemming) for the
   lexical side, and measure whether it beats clitic stripping.
7. Serve it: FastAPI endpoint, request-level caching, per-query tracing of the
   retrieved chunk ids so a bad answer can be debugged from logs.

## Talking about it in an interview

[docs/how-it-works.md](docs/how-it-works.md) explains retrieval and chunking in
plain language and lists the questions an interviewer will ask, with answers. The
short version:

- **Why hybrid?** Dense retrieval alone scored 0.880 hit@1 here; adding BM25 took it
  to 0.940. The two methods fail on different questions, so fusion helps.
- **Why these metrics?** `hit@k` can look good while the chunk that holds the answer
  is missing, so `evidence@k` checks the answer string itself, and `answer accuracy`
  checks the generated text. Grounding catches a model that invents facts.
- **Where does it break?** Arabic PDFs, paraphrase-heavy questions, and a small
  sample. Each one is measured above rather than hand-waved.

The full reasoning, including what failed and why, is in
[docs/writeup.md](docs/writeup.md).

## Repository layout

```
src/arabic_rag/
  text.py         normalisation, tokenisation, sentence splitting, clitic stripping
  loaders.py      txt + pdf loading, Arabic PDF repair
  chunking.py     fixed and structure-aware chunkers
  embeddings.py   fastembed backend + deterministic hashing backend + disk cache
  store.py        exact cosine vector store
  lexical.py      BM25
  rerank.py       RRF fusion + five-feature reranker
  generate.py     Ollama backend + extractive fallback
  pipeline.py     build / search / ask
  evaluate.py     metrics, question validation, ablation runner
  cli.py          ingest | search | ask | eval | ablate | questions | info
configs/          baseline, one config per ablation step, full, offline-hashing
data/corpus/      43 documents + manifest.json (CC BY-SA 4.0)
data/eval/        50-question evaluation set
data/pdf_samples/ two generated PDFs used to test the PDF loader
docs/             chunking trade-offs, technical write-up, PDF notes, interview guide
scripts/          corpus fetch, PDF sample generation, evaluation runner
tests/            52 tests, no network, no model download
reports/          eval_results.json (regenerated by scripts/run_evaluation.py)
```

## Corpus and licence

The corpus is Arabic Wikipedia text under CC BY-SA 4.0. Titles, page ids and URLs
are in `data/corpus/manifest.json`; see `data/NOTICE.md`. Code is MIT licensed
(`LICENSE`).

# How this works, explained plainly (interview prep)

Read this until you can say it without notes. Every number here comes from
`reports/eval_results.json`, which `python scripts/run_evaluation.py` regenerates.

## The one-sentence version

A question comes in, we turn it into a vector and also into keywords, we pull the
twenty to forty most likely passages from the corpus with both methods, we merge
and re-score them, and then we answer using only those passages, with a citation
on every sentence.

## Retrieval, step by step

**1. Normalise the question.** Arabic writes the same word several ways. We strip
diacritics, unify `أ إ آ ا` to `ا`, `ى` to `ي`, `ة` to `ه`, convert `٢٠٢٤` to
`2024`, and drop punctuation. Two identical words written differently now match.

**2. Dense retrieval.** The question goes through a multilingual sentence
embedding model and becomes a 384-number vector. Every chunk in the corpus already
has one. We compare by cosine similarity, which is just the dot product of
normalised vectors, and keep the top 40. This catches paraphrases: the question
says "كم عمر الجامعة" and the document says "تأسست عام 1908", and the vectors are
close even though no words match.

**3. Lexical retrieval (BM25).** At the same time we score the same chunks with
BM25, which is TF-IDF with a length correction: a chunk scores high when it
contains the question's rare words often, and rare words count more than common
ones. This catches exact names, numbers and dates that embeddings sometimes blur.

**4. Fusion.** The two ranked lists are merged with reciprocal rank fusion:
each chunk gets `sum(1 / (60 + rank))` over the lists it appears in. RRF is used
because a cosine score of 0.72 and a BM25 score of 11 are not on the same scale,
but "rank 2 in both lists" is meaningful without any calibration.

**5. Reranking.** The top 40 fused candidates are scored by five features, each
normalised to 0..1:

| feature | weight | what it asks |
|---|---|---|
| dense | 0.30 | how close are the vectors |
| lexical | 0.20 | how strong is the BM25 score |
| coverage | 0.25 | what share of the question's IDF-weighted terms appear in the chunk |
| phrase | 0.15 | how long a run of consecutive question words appears in the chunk |
| ngram | 0.10 | character 3-gram overlap, which survives spelling variants |

The top 5 go to the answer stage. This is a hand-weighted linear model, not a
trained cross-encoder, and the write-up says so.

**6. Answer.** If a local model answers on `localhost:11434`, it gets the five
passages and is told to answer in three sentences with a `[n]` citation and to say
it does not know when the passages do not contain the answer. If no model is
running, the extractive generator picks the sentences with the best IDF-weighted
term coverage, quotes them verbatim and cites the chunk they came from. That
fallback is why the demo always runs, and why every number in the README exists.

## Chunking, explained

A chunk is what gets embedded and retrieved. Too small and it holds half a fact.
Too big and the vector averages several topics, so it matches everything weakly.

`fixed` cuts every 520 characters. Simple, and it slices sentences in half.

`structure` splits into sentences first, glues heading lines onto the next
sentence, packs sentences until the next one would overflow, repeats the last
sentence of the previous chunk so context is not lost at the boundary, and
prepends the document title to the text that gets embedded (not to the text that
gets cited). Same 520-character budget, so the comparison isolates the strategy.

Measured effect of that one change, same questions, same embedder:
hit@1 from 0.800 to 0.880, evidence@5 from 0.820 to 0.880.

## Questions you will be asked, and how to answer them

**"Why not just use a bigger model or an API?"**
Cost, privacy and reproducibility. The whole pipeline runs offline on a laptop,
the numbers are regenerated with one command, and nothing leaves the machine. The
model is a swap-in point, not the architecture.

**"Why hybrid retrieval? Isn't vector search enough?"**
Vector search alone scored 0.880 hit@1 here. Adding BM25 took it to 0.940. Arabic
proper nouns, numbers and dates are exactly where dense retrieval blurs and exact
matching wins. The two fail on different questions, which is why fusion helps.

**"What does your evaluation actually measure?"**
Fifty questions, each with a gold document and a gold answer string. `hit@k` is
whether the gold document shows up in the top k. `evidence@k` is stricter: does a
retrieved chunk literally contain the gold answer. `answer accuracy` is whether the
answer text contains it. `AGS` is the share of the answer's content words that
appear in the passages the answer cites, so a model that invents facts scores low.

**"Where does it break?"**
Three honest answers: Arabic PDFs (extraction comes back mirrored, 0.5 to 1.0
percent token overlap before repair, 17 to 40 percent after, so the eval corpus is
plain text); paraphrase-heavy questions (the question set is factoid, so the
lexical-heavy design looks better than it would on a harder set); and fifty
questions is a small sample, so single-stage deltas of two points are inside the
noise.

**"What would you do with another week?"**
Grow the question set to 300+ with a dev/test split, tune the reranker weights on
dev only, add a cross-encoder reranker, swap the numpy index for FAISS or Qdrant,
and run a real local LLM to get LLM-mode grounding numbers next to the extractive
ones.

**"Why is the offline embedder as good as the model?"**
Because most of these questions hinge on a name, a number or a date, and feature
hashing over words and character n-grams is strong exactly there. On paraphrases
the model should win, and this question set does not test that. I report both
numbers rather than the flattering one.

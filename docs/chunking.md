# Two chunking strategies, and what the choice costs

`arabic_rag/chunking.py` ships two strategies. Both are driven by the same
`max_chars` budget (520 by default), so the comparison isolates the strategy
rather than the chunk size.

## `fixed`: fixed character windows

```json
{"strategy": "fixed", "max_chars": 520, "overlap_chars": 0}
```

Cut the document every 520 characters, snapping back to the nearest space. It is
what most tutorials do, it is four lines of code, and it is the baseline.

On this corpus: **636 chunks, mean 478 characters, shortest 4, longest 515.**

What it costs:

- sentences are cut in half, so a chunk can end mid-fact. The answer sentence
  may be split across two chunks and neither one is a good match;
- the shortest chunk is 4 characters. That is a chunk that can never be retrieved
  and only adds noise to the index;
- a chunk carries no idea of what section it belongs to.

## `structure`: sentence-aware packing

```json
{"strategy": "structure", "max_chars": 520, "min_chars": 200,
 "overlap_sentences": 1, "prepend_title": true}
```

Split into sentences with `text.split_sentences` (which keeps offsets and does not
break on `1.5`), glue short heading lines onto the sentence that follows, then
pack sentences into a chunk until the next one would overflow. Each new chunk
starts with the last sentence of the previous chunk, and the document title is
prefixed to the text that gets embedded (`embed_text`) while the stored text
stays raw so citations are clean.

On this corpus: **995 chunks, mean 407 characters, shortest 12, longest 515.**

What it buys, on the same 50 questions:

| chunking | hit@1 | hit@5 | evidence@5 | answer accuracy |
|---|---|---|---|---|
| `fixed` 520 | 0.800 | 0.920 | 0.820 | 0.700 |
| `structure` 520 | 0.880 | 0.960 | 0.880 | 0.800 |

What it costs:

- more chunks for the same text (995 vs 636), so a bigger index and slower
  ingestion. Overlap and the unused space at chunk boundaries account for it;
- the 520-character budget is now a soft limit: a single sentence longer than the
  budget is hard-split, and a chunk can reach 515 characters but no further;
- chunk boundaries are no longer stable if you edit the document, so an
  incremental index has to re-chunk the whole document, not just the tail.

## Which knobs are worth turning

| knob | effect | how to choose |
|---|---|---|
| `max_chars` | smaller chunks retrieve more precisely and answer less completely; larger chunks do the opposite | measure `evidence@5`, not just `hit@5` |
| `min_chars` | stops the packer from emitting stub chunks | keep it at roughly one sentence |
| `overlap_sentences` | continuity across boundaries, at the price of duplicated text | 1 is enough for factoid questions |
| `prepend_title` | gives every chunk the document topic, helps on documents with generic opening sentences | on for short documents, off if titles are boilerplate |

`chunk_stats()` reports chunks, mean/min/max characters so a change to any of
these is visible in one line of output.

## What I did not do

No size sweep with the real embedder. Sizes were compared once (fixed vs
structure at 520) because each build re-embeds the whole corpus and the run
budget was limited. A proper sweep of `max_chars` in {300, 520, 800} on a held-out
question set is the obvious next experiment, and it is the first thing I would
add with more time.

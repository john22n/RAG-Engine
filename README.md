# RAG Engine

A Python command-line project for exploring movie retrieval and
retrieval-augmented generation (RAG): finding relevant movie descriptions, then
passing that context to a language model. It compares keyword, semantic, and
hybrid search approaches in an inspectable local codebase.

This is an experimental project, not a hosted search product. It contains
evaluation tooling, but does not publish benchmark results or claim a measured
improvement in retrieval accuracy.

## How it works

| Layer | Implementation | Purpose |
|---|---|---|
| Keyword retrieval | [keyword_search.py](cli/lib/keyword_search.py) | Tokenization, stemming, inverted index, TF-IDF, and BM25 |
| Semantic retrieval | [semantic_search.py](cli/lib/semantic_search.py) | Sentence Transformers embeddings, cosine similarity, and chunk retrieval |
| Hybrid retrieval | [hybrid_search.py](cli/lib/hybrid_search.py) | Weighted score fusion, reciprocal rank fusion, and reranking experiments |
| Generation | [rag.py](cli/lib/rag.py), [llm_utils.py](cli/lib/llm_utils.py) | Retrieved context passed to an OpenAI-compatible API through OpenRouter |
| Evaluation | [evaluation.py](cli/lib/evaluation.py) | Precision@k, recall@k, and F1 against supplied relevance labels |
| Images | [multimodal_search.py](cli/lib/multimodal_search.py) | CLIP-based image-to-movie retrieval |

## Decisions and tradeoffs

**Keep lexical and semantic retrieval separate.** BM25 exposes term-based
matching; embeddings expose similarity beyond exact words. Hybrid search makes
both signals available for comparison. Weighted fusion uses normalized scores,
while reciprocal rank fusion combines positions rather than raw score scales.

**Cache locally.** Indexes use pickle and embeddings use NumPy files under
`cache/`. This avoids repeated work without requiring a vector database, but
cache invalidation needs care when the corpus changes. Only load pickle caches
you generated yourself; untrusted pickle files can execute code.

**Separate relevance labels from LLM judgments.** The golden-dataset evaluation
uses expected movie titles. The optional LLM evaluation is a different signal,
not ground truth or a replacement for regression tests.

## Set up your data

Requires **Python 3.13+** and [uv](https://docs.astral.sh/uv/). Run from the
repository root:

```bash
uv sync --locked
mkdir -p data cache
```

The dataset is **not included**. Create `data/movies.json` with a `movies` array;
each item needs a unique integer `id`, a `title`, and a nonempty `description`.
This small, fictional example is enough to try keyword retrieval:

```json
{
  "movies": [
    {"id": 1, "title": "Lunar Rescue", "description": "An astronaut rescues a stranded crew on the moon."},
    {"id": 2, "title": "Garden Kitchen", "description": "A chef grows vegetables and opens a neighborhood restaurant."}
  ]
}
```

Also create `data/stopwords.txt`, one word per line (for example `a`, `an`, `the`,
`and`). The paths and schemas are defined in
[search_utils.py](cli/lib/search_utils.py). Both data and generated caches are
Git-ignored; use data you have permission to process.

## Try keyword retrieval without an API key

```bash
uv run cli/keyword_search_cli.py build
uv run cli/keyword_search_cli.py bm25search "astronaut moon" --limit 2
```

With the sample corpus, `Lunar Rescue` should rank first. This local example is
not a retrieval-quality benchmark. There is no hosted demo or demo recording yet.

## Semantic search, generation, and evaluation

The additional CLIs expose their options through `--help`, including
`semantic_search_cli.py`, `hybrid_search_cli.py`, `augmented_generation_cli.py`,
and `evaluation_cli.py`. Semantic/image paths download model weights and need
more memory than keyword retrieval; the default text model is
`all-MiniLM-L6-v2`. These paths were not exercised in this documentation update.

Generation uses **`OPEN_ROUTER_KEY`**, not `OPENAI_API_KEY`. Set it in your
environment or an ignored `.env` file. The code currently selects
`openai/gpt-5.6-luna` through OpenRouter; availability depends on your account and
the provider. Calls can incur charges and send queries and retrieved descriptions
to the provider. Do not use confidential data for demonstrations.

Read the implementation before running paid paths: `rrf-search` initializes an
LLM client even with evaluation disabled, and `rag_command` currently requests
four generated outputs per invocation. The CLI's LLM evaluation defaults to on.

For labeled evaluation, supply `data/golden_dataset.json` in this shape:

```json
{"test_cases": [{"query": "astronaut moon", "relevant_docs": ["Lunar Rescue"]}]}
```

Then run `uv run cli/evaluation_cli.py --limit 2`. Relevant documents are matched
by **title**, not numeric ID. Model downloads and a prepared corpus are required.

## Current limits and next work

There is no automated regression suite or CI workflow. The code includes
unfinished paths: plain semantic search computes a sorted list but returns from
the unsorted list, and the RRF implementation does not forward its `k` argument
to its scoring helper. Treat advanced retrieval results as experimental until
these behaviors have regression coverage. Next work is ranking/caching tests,
then a reproducible labeled evaluation and CI—not an unsupported accuracy claim.

No license is currently included. Dataset and model licensing must be considered
separately from any future source-code license.

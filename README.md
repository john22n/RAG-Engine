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

## Retrieval design and tradeoffs

**Why keep two rankings?** For the query `space`, the [test corpus](tests/test_search.py)
puts `Space Space Space` first by keyword and `Star Rescue` first by semantic
similarity. Keeping the lists separate makes it possible to inspect which
retriever moved a result up or down.

The [hybrid search implementation](cli/lib/hybrid_search.py) offers two ways
to combine them:

- **Weighted fusion** normalizes each list before combining scores. Set `alpha`
  to 1 for keyword scores alone or 0 for semantic scores alone. This preserves
  score gaps within each list, but a single extreme score can change the scale.
- **Reciprocal rank fusion** adds `1 / (k + rank)` for each list containing a
  movie. A movie ranked first and third gets the same score as one ranked third
  and first. This avoids comparing unrelated score scales, at the cost of
  ignoring how far ahead the winner was.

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

## Tests and CI

```bash
uv sync --locked --python 3.13
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync python -m unittest discover -s tests -v
```

The [regression suite](tests/test_search.py) exercises real index files, semantic
ranking before truncation, fresh/cached chunk searches, weighted fusion, RRF's
`k` setting, and labeled evaluation metrics. Only the external embedding model
is replaced with deterministic vectors; retrieval and scoring run normally.
Temporary synthetic data keeps tests independent of the omitted movie dataset.

[GitHub Actions](.github/workflows/ci.yml) runs these tests on pushes and pull
requests using Python 3.13 and the committed dependency lock. Installing those
dependencies requires network access; the tests need no model weights, API keys,
or paid generation calls. The suite verifies algorithm behavior, not the quality
of a real embedding model or generated answers. Model-backed evaluation,
reranking/generation paths, and cache invalidation after corpus changes still
need broader coverage.

## License

Source code is available under the [MIT License](LICENSE). Third-party
dependencies, model weights, and datasets retain their own licenses; the MIT
license does not grant rights to data or models you supply.

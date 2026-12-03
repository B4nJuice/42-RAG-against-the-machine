*This project has been created as part of the 42 curriculum by lgirard.*

# RAG Against the Machine

A Retrieval-Augmented Generation (RAG) system that answers natural-language questions
about a codebase (the vLLM 0.10.1 repository). It indexes the source files, retrieves the
most relevant snippets for a question, and asks a small local language model
(`Qwen/Qwen3-0.6B`) to write an answer grounded in those snippets.

## Table of Contents

- [Description](#description)
- [Instructions](#instructions)
- [Example Usage](#example-usage)
- [System Architecture](#system-architecture)
- [Chunking Strategy](#chunking-strategy)
- [Retrieval Method](#retrieval-method)
- [Answer Generation](#answer-generation)
- [Performance Analysis](#performance-analysis)
- [Design Decisions](#design-decisions)
- [Challenges Faced](#challenges-faced)
- [Resources](#resources)

## Description

A language model only knows what it saw during training. It cannot answer questions about
a private codebase or a library newer than its training data without making things up.
RAG gets around this: instead of retraining the model, the system looks up the relevant
information at question time and gives it to the model as context.

The pipeline has four stages:

1. **Indexing**: walk the corpus in `data/raw/`, split each file into chunks of at most
   2000 characters, and save them under `data/processed/`.
2. **Retrieval**: score every chunk against the question and return the top-k as source
   locations (`file_path`, `first_character_index`, `last_character_index`).
3. **Augmentation**: put the retrieved snippets into the model prompt.
4. **Generation**: `Qwen/Qwen3-0.6B` writes an answer from that context.

Retrieval quality is measured with recall@k, using the provided moulinette. The project
targets at least 80% recall@5 on documentation questions and 50% on code questions.

Main features:

- Language-aware chunking for Python, Markdown and other text formats.
- Three interchangeable retrievers: a tuned lexical BM25 (default), dense semantic search,
  and a hybrid of the two using Reciprocal Rank Fusion.
- Incremental indexing: only files whose SHA-256 hash changed are chunked again.
- A Python Fire CLI with single-query and whole-dataset commands, plus a built-in
  recall@k evaluator.
- An optional HTTP API (FastAPI) for search and answers.
- Pydantic models for every structure passed between stages.

## Instructions

### Requirements

- Python 3.13 or later
- [uv](https://docs.astral.sh/uv/) as the project and package manager
- Optional: a CUDA-capable GPU for faster generation (the CPU also works)

### Installation

```bash
git clone <repository-url> rag-against-the-machine
cd rag-against-the-machine
make install        # equivalent to: uv sync
```

The vLLM sources go in `data/raw/vllm-0.10.1/` and the question datasets in
`data/datasets/`. The models (`Qwen/Qwen3-0.6B` and, for semantic or hybrid retrieval,
`sentence-transformers/all-MiniLM-L6-v2`) are downloaded from the Hugging Face Hub the
first time they are used.

### Project layout

```
.
├── src/                        Python package, run with `uv run python -m src`
│   ├── __main__.py             Entry point (Python Fire)
│   ├── cli/cli.py              CLI commands
│   ├── chunking/               File walking, chunking, Chunk / ChunkList
│   ├── indexing/               BM25, Semantic and Hybrid retrievers
│   ├── generating/generate.py  Prompting and generation with Qwen3
│   ├── api/server.py           Optional FastAPI server
│   ├── errors/                 Project exceptions
│   └── utils/                  Pydantic models, defaults, logger, JSON I/O
├── data/
│   ├── raw/                    Corpus to index (vLLM repository)
│   ├── processed/              Index produced by `index`
│   ├── datasets/               UnansweredQuestions/ and AnsweredQuestions/
│   └── output/                 search_results/ and search_results_and_answer/
├── Makefile
├── pyproject.toml
└── uv.lock
```

### Makefile targets

| Target             | Description                                                        |
|--------------------|--------------------------------------------------------------------|
| `make install`     | Install dependencies with `uv sync`                                |
| `make run ARGS=""` | Run the CLI, for example `make run ARGS="search 'lora' --k 5"`      |
| `make debug`       | Run the CLI under `pdb`                                            |
| `make lint`        | Run `flake8` and `mypy` with the flags required by the subject     |
| `make lint-strict` | Run `flake8` and `mypy --strict`                                   |
| `make clean`       | Remove `__pycache__` and `.mypy_cache`                             |
| `make fclean`      | Run `clean` and remove the virtual environment                     |

### Commands

Every command runs as `uv run python -m src <command> [options]`.

| Command          | Main options                                                        | Output                                                |
|------------------|---------------------------------------------------------------------|-------------------------------------------------------|
| `index`          | `--raw_dir`, `--max_chunk_size` (default 2000), `--max_chunk_overlap` (default 200) | `data/processed/chunks.json` and `chunks_metadata.json` |
| `search`         | `<query>`, `--k`, `--save_directory`                                | Top-k sources printed and saved as `query.json`       |
| `search_dataset` | `--dataset_path`, `--k`, `--save_directory`                         | `StudentSearchResults` JSON                           |
| `answer`         | `<query>`, `--k`, `--save_directory`                                | Answer printed and saved as `query.json`              |
| `answer_dataset` | `--student_search_results_path`, `--save_directory`                 | `StudentSearchResultsAndAnswer` JSON                  |
| `evaluate`       | `--student_search_results_path`, `--dataset_path`, `--k`, `--min_iou` | Recall@1/3/5/10 on stdout                             |
| `api`            | `--host`, `--port`                                                  | HTTP server                                           |

Global options are given before the command name:

| Option              | Default                                   | Description                                          |
|---------------------|-------------------------------------------|------------------------------------------------------|
| `--indexer`         | `bm25`                                    | Retriever: `bm25`, `semantic` or `hybrid`            |
| `--processed_dir`   | `data/processed`                          | Where the index is read and written                  |
| `--generator_model` | `Qwen/Qwen3-0.6B`                         | Hugging Face model used for answers                  |
| `--embedding_model` | `sentence-transformers/all-MiniLM-L6-v2`  | Embedding model for `semantic` and `hybrid`          |
| `--models_dir`      | Hugging Face cache                        | Where models are downloaded                          |
| `--device`          | `auto`                                    | `auto`, `cpu`, `cuda`, ...                           |
| `--max_new_tokens`  | `256`                                     | Generation budget                                    |
| `--rephrase`        | `True`                                    | Add a model-rephrased version of the question to the generation prompt |
| `--force_index`     | `False`                                   | Rebuild the index before searching                   |
| `--debug`           | `False`                                   | Show debug logs and progress bars                    |

All input and output paths are CLI arguments. When `--save_directory` is omitted,
`search_dataset` and `answer_dataset` write to
`data/output/<search_results|search_results_and_answer>/<name of the input's parent folder>/`,
so results for different dataset scopes never overwrite each other.

## Example Usage

### Full pipeline

```bash
# 1. Index the corpus
uv run python -m src index --max_chunk_size 2000
# [INFO] Successfully chunked 13165 chunks from data/raw.
# [INFO] Ingestion complete! Indices saved under data/processed/

# 2. Search a whole dataset
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions
# [INFO] Saved student_search_results to data/output/search_results/UnansweredQuestions/dataset_docs_public.json

# 3. Score with the moulinette
./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000
# {'recall@1': 0.66, 'recall@3': 0.78, 'recall@5': 0.84, 'recall@10': 0.89}

# 4. Generate answers from the search results
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### Single queries

```bash
uv run python -m src search "How do I enable LoRA adapters?" --k 5
uv run python -m src answer "Where can I find the implementation of models that vLLM natively supports?" --k 5
# [INFO] Answer for "Where can I find the implementation of models that vLLM natively supports?":
# [INFO] The implementation of models that vLLM natively supports can be found in the
#        generative models page of the vLLM documentation.
```

### Self-evaluation and alternative retrievers

```bash
# Recall@k computed by the project itself (same IoU >= 0.05 rule as the moulinette)
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json

# Use the hybrid retriever instead of BM25
uv run python -m src --indexer hybrid search "paged attention kernel" --k 5
```

### HTTP API

```bash
uv run python -m src api --port 8000
curl "http://127.0.0.1:8000/search?query=speculative%20decoding&k=3"
curl -X POST http://127.0.0.1:8000/answer \
     -H "Content-Type: application/json" \
     -d '{"query": "How do I serve a model with an OpenAI-compatible API?", "k": 5}'
```

Endpoints: `GET /health`, `GET|POST /search`, `GET|POST /answer`. The interactive
documentation is at `http://127.0.0.1:8000/docs`.

## System Architecture

```
               index                                  search / search_dataset
  data/raw/ ───────────> ChunkerSelector ──> chunks.json ──> ChunkList ──> Indexer
                         (per-language        + metadata       (loaded       ├── BM25 (default)
                          splitter,           (file hashes)     at start)    ├── Semantic
                          SHA-256 cache)                                     └── Hybrid (RRF)
                                                                                 │
                                                                    top-k Chunk  │
                                                                                 v
                    StudentSearchResultsAndAnswer <── Generator <── MinimalSearchResults
                         (answer_dataset)            (Qwen3-0.6B)     (search_dataset)
```

| Component | Location | Role |
|-----------|----------|------|
| `Cli` | `src/cli/cli.py` | Fire entry point. Checks arguments, loads the index and models only when needed, and runs each command. |
| `ChunkerSelector` | `src/chunking/chunker_selector.py` | Lists supported files, picks a splitter from the file extension, and produces `Chunk` objects with exact character offsets. |
| `Chunk` / `ChunkList` | `src/chunking/` | A chunk's content, file path and span, plus its cached tokenization. `ChunkList` loads the stored index and gives it a stable hash used as a cache key. |
| `Indexer` (abstract) | `src/indexing/indexer.py` | Shared interface: `compute()` prepares the statistics or embeddings, `get_best_chunk(query, k)` ranks the chunks. |
| `BM25`, `Semantic`, `Hybrid` | `src/indexing/` | The three retrieval strategies, described below. |
| `Generator` | `src/generating/generate.py` | Builds the chat prompt, runs `Qwen/Qwen3-0.6B`, and caches answers. |
| Pydantic models | `src/utils/models.py` | `MinimalSource`, `RagDataset`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`, ... All inputs and outputs are validated against them. |
| `ResultManager` / `Logger` | `src/utils/` | JSON reading and writing with clear errors, colored logs, and tqdm progress bars. |

Stages communicate only through the Pydantic models and the files on disk. This means
`answer_dataset` can run on any valid `StudentSearchResults` file: it reads the source
spans from the corpus again instead of depending on in-memory state.

## Chunking Strategy

Chunking uses LangChain's `RecursiveCharacterTextSplitter`, with a separate configuration
for each file type (`.py`, `.md`, `.txt`, `.c`, `.cpp`, `.java`, `.php`, `.html`):

- **Python code**: the splitter cuts on `class` and `def` boundaries first, then blank
  lines, then single lines. A chunk therefore usually holds one whole function or a few
  related methods, not an arbitrary window.
- **Markdown and text**: Markdown files are cut on headings (`#` to `######`), then code
  fences, horizontal rules and paragraphs, so a chunk usually matches one section of the
  documentation. Plain text uses the generic paragraph, line and word separators.

Parameters:

- `--max_chunk_size` (default **2000** characters, the moulinette's
  `max_context_length`). Values above 2000 are refused.
- `--max_chunk_overlap` (default **200** characters). The overlap keeps context that
  falls on a boundary visible from both sides of it.
- Each chunk keeps its `start_index` in the original file (`add_start_index=True`), and
  `last_character_index = start_index + len(content)`. The reported span is the exact
  text of the chunk.

With the default settings the vLLM corpus gives **13,165 chunks**. Index metadata saves
a SHA-256 hash of every file. When `index` runs again with the same parameters, unchanged
files reuse their previous chunks and only modified files are split again.

## Retrieval Method

### BM25 (default)

The default retriever is a lexical BM25 with three additions, tuned on the public and
private datasets.

**Code-aware tokenization.** Text is normalized (NFKC). Identifiers are extracted with
`[A-Za-z0-9_]+` and lowercased. Each identifier is kept whole and also split into its
`snake_case` and `camelCase` parts. For example, `get_kv_cache_spec` produces
`get_kv_cache_spec`, `get`, `kv`, `cache`, `spec`. A question that names an identifier
exactly still matches it, and a question that describes it in plain words matches its
parts.

**Scoring.** For a query $Q$ (its set of distinct tokens) and a chunk $D$:

$$
\mathrm{score}(Q, D) = \sum_{t \in Q} \mathrm{IDF}(t) \cdot \mathrm{boost}(t) \cdot \left( \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \dfrac{|D|}{\mathrm{avgdl}}\right)} + \delta \right)
$$

$$
\mathrm{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5}\right)
\qquad
\mathrm{boost}(t) = 1 + \lambda \cdot \ln\big(|t| + 1\big)
$$

where:

- $f(t, D)$ is the number of occurrences of token $t$ in chunk $D$,
- $|D|$ is the length of the chunk in characters, and $\mathrm{avgdl}$ the average chunk
  length over the corpus,
- $N$ is the number of chunks, and $n(t)$ the number of chunks containing $t$,
- $|t|$ is the length of the token in characters.

What each term does:

- $\delta$ (BM25+) gives every matching chunk a minimum reward, so long chunks are not
  penalized too much.
- $\mathrm{boost}(t)$ gives more weight to long tokens. These are usually specific
  identifiers such as `speculative` or `tensor_parallel_size`, not generic words.
- Tuned values: $k_1 = 4.01$, $b = 1.04$, $\lambda = 1.13$, $\delta = 1.90$
  (the `k`, `b`, `l` and `delta` arguments of the `BM25` class).

**Ranking.** At load time an inverted index (`token -> [(chunk_id, tf)]`) is built, and
the length normalization terms are precomputed with NumPy. A query only visits the
postings of its own tokens. The top-k is selected with `np.argpartition` and then sorted.

### Semantic and Hybrid (optional)

- **Semantic**: chunks and the query are embedded with
  `sentence-transformers/all-MiniLM-L6-v2` (normalized, float16), and the chunks are
  ranked by cosine similarity using one matrix-vector product.
- **Hybrid**: BM25 and Semantic each return 500 candidates, which are merged with
  Reciprocal Rank Fusion:

$$
\mathrm{RRF}(D) = \sum_{r \in R} \frac{1}{k_{\mathrm{rrf}} + \mathrm{rank}_r(D)}
\qquad k_{\mathrm{rrf}} = 500
$$

  where $R = \lbrace \mathrm{BM25}, \mathrm{Semantic} \rbrace$, and
  $\mathrm{rank}_r(D)$ is the 1-based position of chunk $D$ in the list returned by
  retriever $r$. A chunk missing from one list gets nothing from that retriever.

Both alternatives are available through `--indexer`. BM25 is the default because it
scores best on this corpus (see below).

## Answer Generation

- Model: `Qwen/Qwen3-0.6B`, loaded with `device_map="auto"` and greedy decoding
  (`do_sample=False`) so answers are reproducible. Qwen3's thinking mode is turned off
  (`enable_thinking=False`). This avoids spending the token budget on reasoning traces.
- Prompt: a system message asks for direct answers in plain text. Two few-shot
  question/answer pairs show the expected style: short, factual, and naming the relevant
  identifiers. The retrieved snippets are then given as `Context`, followed by the
  question.
- Query rephrasing (`--rephrase`, on by default): the model first rephrases the question,
  and the rephrased version is added to the original question in the final prompt. This
  helps the small model when the user's wording differs from the snippets.
- Answers are cached by (question, retrieved chunks), so repeated questions are not
  generated again.
- `answer_dataset` saves the output file after every question, so an interrupted run
  keeps the answers already produced.

## Performance Analysis

All figures below were measured with the provided moulinette (`--max_context_length 2000`)
on the public datasets: 100 documentation questions and 99 code questions. Hardware:
20-thread CPU, NVIDIA RTX 4050 Laptop GPU.

### Recall@k by retriever (chunk size 2000, overlap 200)

| Retriever        | Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|------------------|---------|---------:|---------:|---------:|----------:|
| **BM25** (default) | docs  | 0.660    | 0.780    | **0.840** | 0.890    |
| **BM25** (default) | code  | 0.455    | 0.646    | **0.727** | 0.747    |
| Hybrid (RRF)     | docs    | 0.490    | 0.630    | 0.680    | 0.730     |
| Hybrid (RRF)     | code    | 0.313    | 0.475    | 0.586    | 0.667     |
| Semantic         | docs    | 0.270    | 0.440    | 0.530    | 0.570     |
| Semantic         | code    | 0.172    | 0.253    | 0.303    | 0.424     |

BM25 is above both required thresholds: 84.0% recall@5 on docs (target 80%) and 72.7% on
code (target 50%).

The general-purpose embedding model does much worse than BM25. Questions about a codebase
usually contain the exact identifiers, file names or option names, and a lexical method
matches those directly. MiniLM was trained on general English text and blurs them.
Fusing it with BM25 also lowers the results, because its noisy rankings pull good BM25
results down.

### Effect of chunk size (BM25, overlap = 10% of chunk size)

| Max chunk size | Chunks | Docs R@5 | Docs R@10 | Code R@5 | Code R@10 |
|---------------:|-------:|---------:|----------:|---------:|----------:|
| 2000           | 13,165 | 0.840    | 0.890     | 0.727    | 0.747     |
| 1000           | 27,816 | 0.830    | 0.860     | 0.677    | 0.768     |
| 500            | 57,944 | 0.800    | 0.840     | 0.687    | 0.758     |

Smaller chunks give more precise spans, but each one carries less context to match the
question, so recall@5 drops. The BM25 parameters were also tuned for 2000-character
chunks. The default size of 2000 gives the best recall@5 on both datasets.

### Speed

| Operation                                      | Measured time | Requirement |
|------------------------------------------------|--------------:|------------:|
| Full indexing of the corpus (cold, 2000 chars) | ~12 s         | 5 min       |
| `search_dataset`, 100 questions, BM25 (including index loading) | ~8 s | 90 s for 200 questions |
| `search_dataset`, 100 questions, Hybrid (including embedding)   | ~15 s | -           |

Incremental re-indexing is faster still, since only changed files are split again.
Answer generation is the slow step and depends mostly on the hardware and on
`--max_new_tokens`.

## Design Decisions

- **BM25 over TF-IDF, with a custom tokenizer.** BM25's term-frequency saturation and
  length normalization handle the mix of short Markdown sections and long Python files
  better than raw TF-IDF. Splitting identifiers gave the largest single improvement,
  because it connects questions written in plain words with `snake_case` and `camelCase`
  code.
- **Tuned parameters instead of the textbook defaults.** `k1`, `b`, `l` and `delta` were
  chosen by a genetic search scored on the four answered datasets (public and private,
  docs and code). The aim was the best average recall, not the best score on a single
  dataset. See [Finding the BM25 parameters](#finding-the-bm25-parameters).
- **Only chunks are persisted.** `data/processed/` stores the chunks and the file hashes.
  BM25 statistics are rebuilt in a few seconds at load time. This keeps the index format
  the same for all three retrievers and avoids stale statistics.
- **A shared `Indexer` interface.** BM25, Semantic and Hybrid implement the same abstract
  class and are selected with an enum (`--indexer`). Comparing them needed no changes to
  the CLI.
- **Lazy loading.** The index, the embedding model and the generator are only loaded
  when a command needs them. `search` never loads Qwen, and `index` loads no model.
- **Errors are reported, not raised as tracebacks.** All expected failures (empty query,
  `k <= 0`, missing file, malformed JSON, invalid dataset, missing index, chunk size
  above 2000) raise a `RagError` with a clear message. The entry point catches it and
  exits with status 1.
- **Pydantic everywhere.** Datasets, search results, answers, stored chunks and index
  metadata are all Pydantic models. Bad input is rejected when it is loaded, and every
  output matches the format the moulinette expects.

## Challenges Faced

### Making the pipeline fast enough

The first working version was far too slow. It had to search a whole dataset, and later
run thousands of evaluations during parameter tuning. The time went into several places,
and each one was fixed separately.

**Search scored every chunk.** The first BM25 looped over all ~13,000 chunks for every
query, in pure Python. It computed each term with a `functools.lru_cache` keyed on
`(token, chunk)`. Every query therefore cost *chunks x query tokens* Python calls, and the
cache kept growing without ever being reused. The rewrite changed the following:

- An **inverted index** (`token -> [(chunk_id, tf)]`) is built once at load time. A query
  only visits the chunks that contain at least one of its tokens, and most tokens appear
  in a small fraction of the corpus.
- **Everything that does not depend on the query is precomputed.** The length
  normalization term $k_1 (1 - b + b \cdot |D| / \mathrm{avgdl})$ is computed for all chunks
  at once as a NumPy vector, and the length boost of every vocabulary token goes into a
  dictionary. A query only does lookups and additions.
- Scores are accumulated in a **NumPy array**, and the top-k is selected with
  `np.argpartition` (linear time). Only those k results are then sorted, instead of all
  13,000.
- **Query tokens are deduplicated** (`set`), so a repeated word is not scored twice.

**Tokenization was repeated.** `Chunk.tokenize` is wrapped in `functools.cache`, and the
term counts of each chunk are cached properties. Each chunk is tokenized only once, even
when several retrievers or tuning runs use it.

**Work was redone across calls.** A `ChunkList` has a stable hash computed from its
chunks. BM25 statistics and semantic embeddings are cached under that key (`stats_cache`,
`Indexer.chunk_cache`), so the same index is never processed twice in one process.

**Embedding the corpus.** For semantic and hybrid search, chunks are encoded in
**batches** of 32 (`itertools.batched`), not one at a time, and the model runs in
float16. `ChunkList` sorts chunks by length. As a result, each batch holds texts of
similar size and wastes little padding. At query time, all chunks are scored with one
matrix-vector product, followed by `torch.topk`.

**Indexing and loading.** Each file's SHA-256 hash is stored next to the index. When
`index` runs again, only files that changed are split again (incremental indexing).
Models are loaded only when a command needs them, so `index` and `search` never load
Qwen.

**Generation.** Turning off Qwen3's thinking mode removes the reasoning trace, which was
most of the generated tokens. Answers are cached by (question, retrieved chunks), and
`answer_dataset` saves its output after every question, so a long run can be stopped
without losing work.

Result: indexing the full corpus takes about 12 s, and `search_dataset` on 100 questions
takes about 8 s including index loading. The limits are 5 minutes and 90 s for 200
questions.

### Finding the BM25 parameters

The first BM25 used the textbook defaults ($k_1 = 1.2$, $b = 0.75$) and a length boost of
$\lambda = 1$. Code questions were well below docs questions. Tuning by hand did not
work: a change that helped one dataset usually hurt another.

Tuning each dataset separately (see `learning/results_*.json`) showed why. The best
settings differ a lot from one dataset to the next. The best docs configuration was
around $k_1 \approx 2.8$, $b \approx 0.86$. The best code configuration was around
$k_1 \approx 0.05$, $b \approx 1.19$, which means almost no term-frequency saturation.
A single set of parameters therefore had to be a compromise, chosen on all datasets at
once.

This is done by a small **genetic search** (`src/learner.py`):

- **Search space**: $k_1 \in [0.001, 5]$, $b \in [0, 5]$, $\lambda \in [0, 10]$,
  $\delta \in [0, 2]$.
- **Evaluation**: each candidate is scored on all four `AnsweredQuestions` datasets
  (docs and code, public and private), using the moulinette's recall rule
  (same file, IoU $\geq 0.05$). Its fitness is the mean over the datasets, compared in
  order on recall@5, then recall@3, recall@10 and recall@1.
- **Generations**: the first generation has 10 random candidates. Each later generation
  keeps the best candidate unchanged, adds 10 mutations of it (each parameter moved by up
  to $\pm 25\%$ of its range, kept inside the bounds), and adds 7 new random candidates so
  the search does not get stuck in a local optimum.
- **Cost**: only the length normalization and the token boost depend on the parameters.
  The inverted index is therefore built once, and each candidate only recomputes those
  two arrays. Candidates run in parallel in a `ProcessPoolExecutor`. Workers are forked,
  so they share the already built index instead of loading it again. Results are saved
  after every generation, and a run can be resumed from that file.

The best configuration found is $k_1 = 4.01$, $b = 1.04$, $\lambda = 1.13$,
$\delta = 1.90$:

| Dataset        | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|----------------|---------:|---------:|---------:|----------:|
| docs (public)  | 0.660    | 0.780    | 0.840    | 0.890     |
| docs (private) | 0.580    | 0.740    | 0.820    | 0.870     |
| code (public)  | 0.455    | 0.646    | 0.727    | 0.747     |
| code (private) | 0.460    | 0.660    | 0.730    | 0.760     |
| **mean**       | 0.539    | 0.707    | **0.779** | 0.817    |

Two of these values are unusual. $b$ is slightly above 1, which penalizes long chunks
more than standard BM25 does. A large $\delta$ then gives every chunk that matches a
query term a fixed bonus. Together, they favor short, focused chunks that still contain
the rare identifiers of the question. That fits questions that usually target one
function or one documentation section.

## Resources

- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- Sentence-Transformers documentation: https://www.sbert.net/
- Hugging Face Transformers documentation: https://huggingface.co/docs/transformers
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Python Fire: https://github.com/google/python-fire
- Pydantic documentation: https://docs.pydantic.dev/

## Use of AI

AI assistants were used as a support tool, following the 42 AI guidelines. Every piece of
generated content was reviewed, tested and understood before it was kept.

- **Documentation**: this README was drafted with an AI assistant from the source
  code, the subject, and benchmark results measured with the moulinette. The content was
  then reviewed and corrected.

The core design (chunking, tokenizer, BM25 scoring and tuning, retriever architecture,
prompting) was written and tested by hand.

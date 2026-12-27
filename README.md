# Research Agent

Describe what you are researching in plain English, and Research Agent returns up to 20 recent computer science papers, ranked, with a short reason for each one. Open a paper and it writes a plain summary of the abstract. You do not need an API key.

This README describes version 2. As of 27 December 2026, version 2 runs locally and in Docker, and it is not in production yet.

## How a search works

1. A language model reads your brief and pulls out search terms, dates, authors, venues and exclusions. If no model is available, plain rules do this step.
2. LanceDB runs a full-text search and a vector search (SPECTER2) over the paper table, and the two result lists are merged down to 200 candidates.
3. A cross-encoder, `Alibaba-NLP/gte-reranker-modernbert-base`, scores those 200 against your brief. This is the slow part. In a container limited to 4 CPU threads it took 78 of the 89 seconds a full search needed.
4. A language model on Groq's free tier scores the top papers, and the Moneyball formula blends that score with citation signals. If the free tier has run out for the day, rules do the ranking instead.

The version 2 table holds 818,803 papers from arXiv and OpenAlex covering 24 months.

The impact score measures early attention only. Two years is too short to say anything about long-run citations, and version 2 has no author citation data yet, so that part of the formula is switched off there.

## Run it locally

You need Python 3.11, Node 20 and access to a paper table, either on Cloudflare R2 or as a local copy.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
npm ci --prefix frontend
```

Put your settings in a `.env` file at the repo root:

| Variable | What it does |
|---|---|
| `GROQ_API_KEY` | Free query reading and ranking. Without it, rules do the ranking. |
| `OPENROUTER_API_KEY` | Paid fallback for query reading, and paper summaries. |
| `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET` | The paper table on R2. |
| `CORPUS_DATA_DIR` | Path to a local copy of the table. R2 is not used when this is set. |
| `PAPERS_TABLE` | Set to `papers_v2` for the version 2 table. The default is the old one. |

Then start the two processes in separate terminals:

```bash
uvicorn backend.main:app --reload --port 8000
npm run dev --prefix frontend
```

The page is at `http://localhost:5173`.

## Tests

```bash
pip install pytest pytest-mock
pytest -m "not integration"
```

## Docker

```bash
docker build -t research-agent .
docker run --env-file .env -p 8080:8080 research-agent
```

The image bakes in the three local models, so it is large (5.8 GB when I last measured it) and the first build is slow.

## Where things live

| Path | Contents |
|---|---|
| `backend/main.py` | The FastAPI routes. |
| `backend/pipeline_core.py` | Retrieval, reranking and scoring. |
| `backend/limits.py`, `backend/store.py` | Rate limits, spend limits and the result cache. |
| `query_intelligence.py` | Reads the brief. |
| `frontend/` | The React page. |
| `data_pipeline/v2/` | Builds the version 2 table. |
| `data_pipeline/` | The older pipeline that still feeds production. |
| `eval_harness/` | Relevance checks. |

## License

MIT. See `LICENSE`.

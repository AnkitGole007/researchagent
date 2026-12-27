# 🔎 Research Agent v2

A research assistant that finds, ranks, and explains recent computer science papers from arXiv and OpenAlex.

It runs as a React page on a FastAPI backend, and it works with **no API key**. You can also plug in your own model from OpenAI, Google Gemini, Groq, Anthropic, OpenRouter, or Ollama to do the ranking and the summaries.

It produces a ranked list of up to 20 papers, an early attention score for each one, and **"Plain English" summaries** of the papers you open.

🌐 **Try the Live App:** version 2 is not deployed yet, so for now you have to run it yourself (see Installation below). The older Streamlit version is at https://research-aiagent.streamlit.app/ and it may ask you to wake it up first.

---

## ⚾ The "Moneyball" Ranking Engine

The first Moneyball version gave 84% of the score to author fame. We dropped those weights because we could not find evidence for them. The score now compares each paper only with similar papers, for example papers of about the same age.

- **Hard Data (64% Weight):** The paper's own citations so far, as a percentile among computer science papers of the same age.
- **Soft Data (36% Weight):** A language model reads the title and abstract and scores from 0 to 10 how well the paper fits your brief.

Author track record is a third signal in the code, with a 30% weight that fades to zero after 60 days. It is switched off on the version 2 database, because we have not collected author citations for it yet. The weights also shift when your brief asks for something specific, such as emerging or classic work.

**The Result:** On 19 test briefs, moving to the version 2 database raised ranking quality (nDCG@10, where 1.0 is a perfect top ten) from 0.765 to 0.870. It was better on 17 briefs and worse on 2. AI agents graded those results, so treat the numbers as a guide until people have checked them.

### Note on New Papers

Papers 5 days old or newer have had no time to collect citations. These are marked as **"Too new for impact score"** and ranked purely by their relevance to your query. The score measures early attention only. Two years of data cannot tell you which papers will matter in ten.

---

## ⚡ Groq Integration (Qwen 3.8 and GPT-OSS)

**Groq** runs the free mode. **Qwen 3.8 27B** (`qwen/qwen3.8-27b`) reads your brief and scores the papers, and **GPT-OSS 120B** (`openai/gpt-oss-120b`) takes over when Qwen is busy or out of quota.

The free quota is small. In December 2026 Groq allowed 100 requests a day for each model, and one search uses two, so a single key covers about 100 searches a day. After that, a paid DeepSeek model on OpenRouter reads the brief if you set a key for it, and plain rules do the ranking.

> **Note:** Your brief goes to Groq once to be read, and again with the final short list of up to 20 papers for scoring. Local models (SPECTER2 and a cross-encoder) do the search in between, so the app still works when Groq is down.

---

## 🎯 Features

- **Semantic Search:** Finds papers related to your brief in meaning, and combines that with exact keyword matches.
- **Query Understanding:** Pulls dates, authors, venues, and exclusions out of your brief, then shows you how it was read.
- **Plain English Summaries:** Turns the abstract into 3 to 5 bullet points when you open a paper. The summary uses only the title and abstract.
- **"Moneyball" Attention Scores:** Ranks papers by early citations and by fit with your brief.
- **Multi-Provider Support:** Free mode (no API key), OpenAI, Gemini, Groq, Anthropic, OpenRouter, or Ollama.
- **Export to Markdown:** Download your results as one Markdown file for offline use.

---

## 🗂️ Categories Supported

The database holds 818,803 papers from December 2024 to December 2026, and it covers all 40 computer science categories on arXiv. There is no category menu. Name the area in your brief instead. These are some of the main ones:

- Artificial Intelligence (cs.AI)
- Machine Learning (cs.LG)
- Human-Computer Interaction (cs.HC)
- Computation and Language (cs.CL)
- Computer Vision (cs.CV)
- Robotics (cs.RO)
- Information Retrieval (cs.IR)
- Neural and Evolutionary Computing (cs.NE)
- Software Engineering (cs.SE)
- Cryptography and Security (cs.CR)
- Data Structures and Algorithms (cs.DS)
- Databases (cs.DB)
- Social and Information Networks (cs.SI)
- Multimedia (cs.MM)
- Information Theory (cs.IT)
- Performance (cs.PF)
- Multiagent Systems (cs.MA)

About half of the papers come from OpenAlex and are not on arXiv, so they carry no arXiv category.

---

## 📦 Installation (Local)

You need Python 3.11 and Node 20. You also need access to the paper database, which is not public, so ask the team for it. The pinned `torch` version has no Mac build, so on a Mac use Docker (step 5).

### 1. Clone the repository:

```bash
git clone -b ag/v2_redesign https://github.com/AnkitGole007/researchagent.git
cd researchagent
```

### 2. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate
```

### 3. Install dependencies:

```bash
pip install -r requirements.txt
npm ci --prefix frontend
```

Then create a `.env` file in the main folder:

| Variable | What it does |
|--------|-------------|
| `GROQ_API_KEY` | Free query reading and ranking. Without it, rules do the ranking. |
| `OPENROUTER_API_KEY` | Paper summaries in free mode, and the paid backup for query reading. |
| `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET` | The paper database on Cloudflare R2. |
| `CORPUS_DATA_DIR` | Path to a local copy of the database. R2 is not used when this is set. |
| `PAPERS_TABLE` | Set it to `papers_v2` for the version 2 database, which today exists only as a local copy. The default is the older one. |

### 4. Run the app:

Start the backend and the page in two terminals:

```bash
uvicorn backend.main:app --reload --port 8000
```

```bash
npm run dev --prefix frontend
```

Open `http://localhost:5173` in your browser. The first start downloads three local models, about 1.5 GB in total. A search takes about a minute on a laptop, and most of that is the cross-encoder.

### 5. Or run it with Docker:

```bash
docker build -t research-agent .
docker run --env-file .env -p 8080:8080 research-agent
```

Open `http://localhost:8080`. To use a local copy of the database, add `-v /path/to/database:/data -e CORPUS_DATA_DIR=/data` before the image name.

---

## 🛠️ For Developers

- **`backend/pipeline_core.py`:** Search, reranking, and the Moneyball score live here. `backend/main.py` holds the API routes, `query_intelligence.py` reads the brief, and `frontend/src/App.jsx` is the page.

- **Modifying Prompt Logic:** Look for `_rank_prompt` and `SUMMARY_PROMPT` in `backend/pipeline_core.py` to change how the AI judges and explains papers. The weights are in `DEFAULT_MONEYBALL_WEIGHTS`, in the same file.

- **Adding Providers:** The code uses a `LLMConfig` dataclass. To add a new provider, add its name to `Provider` in `backend/models.py`, its client to `call_llm`, and its models to `MODELS` in `frontend/src/App.jsx`. If it speaks the OpenAI format, a base URL in `backend/runner.py` can replace most of the client code. Search always runs on the local models, whichever provider you pick.

- **Building the Database:** `data_pipeline/v2/` builds the version 2 database. The other scripts in `data_pipeline/` still feed the older one.

- **Running the Tests:** Run `pip install pytest pytest-mock`, then `pytest -m "not integration"`.

---

## 📊 Comparison Table

| Option | Requirements | Best For |
|--------|-------------|----------|
| **Free (no key)** | None for the user. The server needs a Groq key. | Everyday searches. Falls back to rules when the daily quota runs out. |
| **OpenAI** | API Key | Ranking with a written reason for each paper. (GPT-5.2, etc.) |
| **Gemini** | API Key (Google AI Studio) | The same, on Google's models. (Gemini 3 Pro, etc.) |
| **Groq** | API Key (Free) | The free mode's models on your own quota. (Qwen 3.8, GPT-OSS) |
| **Anthropic** | API Key | The same written reasons, on Claude models. (Claude Sonnet 5, etc.) |
| **OpenRouter** | API Key | Any model in its catalog. You type the model name. |
| **Ollama (Local)** | Ollama on the same machine as the backend | Ranking on your own hardware. The brief still goes to Groq to be read if the server has a Groq key. |
| **Ollama (Cloud)** | API Key | Larger open models without your own hardware. |

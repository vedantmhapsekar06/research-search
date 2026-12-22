# Research Search

Ask a question in everyday language, get academic papers, and see how they connect.

![The dashboard, with a search box and recent searches](docs/dashboard.png)

Undergraduates often know what they want to find out but not the terms researchers use for it. This tool
takes the question as they would say it, adds three related questions, ranks papers by meaning, and draws a live map of the citations,
concepts and variables that link them.

**Try it: https://research-search.vercel.app**

## What it does

| Objective | How it is met |
|---|---|
| 1. Semantic search in natural language | Rewrites the question in research terms, adds three alternative questions, and finds candidates in OpenAlex and arXiv. It then ranks them locally with sentence embeddings combined with BM25. Shows the abstract sentence closest to the question. |
| 2. Automatic graph of citations and variables | Draws the papers shown, numbered by rank, and joins those that cite each other or share references, authors or concepts. Shared references, concepts, authors, questions, and variables with the direction of their effects can be added with one click. Every variable link shows the sentence it came from. |
| 3. Usability and search efficiency | An automatic benchmark on 323 labelled queries, and a blind study design that times people using this tool against keyword search. Neither has a page in the app. |

![Ranked papers beside the literature map](docs/search.png)

## Run it

You need Python 3.11+ and Node 20.19+ (or 22.12+). In PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
npm --prefix frontend install
npm --prefix frontend run build
.venv\Scripts\python -m evaluation.collection   # only needed for the study and benchmark; takes a few minutes
.venv\Scripts\python -m uvicorn backend.main:app
```

Open http://localhost:8000. The first start downloads the embedding model (about 65 MB).

### API keys (optional, both free)

Copy `.env.example` to `.env` and restart the server.

- **`GROQ_API_KEY`** turns on the three alternative questions, rewriting into research terms, variable extraction by an LLM, and
  "Explain simply". Without it, the app uses relevance feedback and sentence patterns instead.
- **`OPENALEX_API_KEY`** raises the daily search budget about tenfold. Without it, everyone on your network
  shares a small free budget of $0.10, roughly 15 new searches a day (each costs about $0.005 to $0.007). Repeated searches are cached for a week.

## How it works

```
question ─► Groq: research terms + three alternative questions (optional)
         ─► your question: OpenAlex semantic index + keyword search, and arXiv
            each alternative: OpenAlex keyword search and arXiv ─► up to ~145 candidates, duplicates merged
         ─► local ranking: 0.7 × embedding similarity + 0.3 × BM25 + small citation bonus
         ─► 30 papers, the last places kept for each alternative and for close arXiv matches
         ─► the page shows 10 and adds 5 at a time; the map always holds the same papers as the list
```

- **Fallback when OpenAlex pauses semantic search.** Under load it rations free users to about one every 35 seconds,
  so only the main question uses it and the alternatives use keyword search. The app then learns
  academic vocabulary from the best keyword matches, searches again with it, and tells the user.
- **arXiv** allows one request every three seconds for the whole server, so run a single server process. When the
  queue is too long, or arXiv refuses, the app searches OpenAlex's copy of arXiv instead. Preprints that OpenAlex also has take their citations from there.
- **Google Scholar is not used.** It has no official API and blocks automated requests.
- **Shading on the map.** A darker paper is tied to more of the others, counting citations between them, works both
  cite, shared authors, variables and concepts. The scale is relative to the papers on that map. A concept that more than
  half of the papers have is ignored, and only each paper's three strongest links are drawn.
- **Variables are found on request**, when a reader turns that layer on, because each batch costs a Groq call.
- **LLM claims are checked.** A variable link from Groq is dropped unless its quoted evidence appears in the abstract.
- **Code layout.** `backend/` (FastAPI), `frontend/` (React, TypeScript, D3), `evaluation/` (benchmark and study collection).

## Results

Automatic benchmark on [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/): plain-language
health questions and topics matched to 3,633 PubMed papers. The mixing weight was chosen on the dev split;
these are the 323 test queries.

| | Keyword (BM25) | Meaning only | This tool |
|---|---|---|---|
| Relevant first result | 44% | 45% | **50%** |
| Relevant paper in top 5 | 65% | 64% | **70%** |
| Relevant paper in top 10 | 69% | 70% | **73%** |
| nDCG@10 | 0.322 | 0.345 | **0.369** |
| Results scanned to reach a relevant paper | 7.3 | 7.1 | **6.4** |

The tool saves 0.9 results per search (95% bootstrap interval 0.5 to 1.3). The gain is modest but consistent.
Reproduce with `python -m evaluation.benchmark`.

**The study with people has not been run.** Its pages were removed from the app. The server side remains in
`backend/study.py`, and the pages are in the git history (`frontend/src/Study.tsx`, `Evaluate.tsx`).

## API

| Module | Endpoint |
|---|---|
| Semantic search | `GET /api/search?q=` with `year_from`, `year_to`, `open_only`, `kind`, `min_citations` |
| Paper details | `GET /api/papers/{id}?q=` (with `q`, the rank and confidence from that search) |
| Research graph | `GET /api/graph/stream?ids=&authors=true`, `GET /api/graph/variables?ids=`, `GET /api/graph/expand/{id}` |
| Paper comparison | `POST /api/compare` `{"ids": [2 to 5]}` |
| Research assistant | `POST /api/assistant` `{"ids": [1 to 8], "question": "", "history": []}` |

Interactive documentation is at `/docs`.

- **Confidence** (0 to 99) rates how well a paper matches the question, not how good the paper is. It falls with rank,
  and is low for the whole list when even the best match is weak.
- **Recent searches** are kept in the visitor's own browser, not on the server.
- **Assistant** downloads the full PDF of each selected paper where a free copy exists, splits it into passages, and
  sends the ones closest to the question to Groq. It does not send the whole paper, because the free plan accepts only
  a few pages at a time. Papers that are paywalled, or whose site refuses automated downloads, are read as abstracts
  and labelled so. `POST /api/papers/read` `{"ids": []}` reports what could be read. Text is kept for 30 days.
  Tables, figures and scanned pages are read poorly or not at all.
- **Comparison** reads each paper in its own call, choosing passages on findings, participants or data, method and
  variables. It first decides what kind of paper it is, so studies a review only cites are not reported as its own.
  What it learns of a paper is cached for 30 days.
- Both need `GROQ_API_KEY`. Statements must quote the paper; any whose quote is not in the text are removed. A second
  AI reading then drops statements the papers contradict. Mistakes can still get through, so check the quotes.

## Limits

- The benchmark covers health topics and tests the ranking step, not OpenAlex's coverage, arXiv, the alternative questions or the Groq rewriting.
  Live search also embeds a shorter part of each abstract (80 words, against 160) to keep it fast.
- Study tasks are marked using NFCorpus labels, which are incomplete, so a sensible choice can be marked wrong.
- Pattern-based variable extraction misses many relations and sometimes misreads one. Check the quoted sentence.
- "Increases" and "causes" on the map report what an abstract says. They are not proof of causation.
- A new search takes about 10 to 13 seconds on a laptop CPU, and up to about 20 when three run at once, mostly spent embedding abstracts.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

## Put it online for free

No payment card is needed. [Vercel](https://vercel.com) runs the app and [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/)
runs the embedding model, which is too heavy for a free host. `pyproject.toml` and `.vercelignore` hold the settings.

1. In Cloudflare, copy the account ID and create a Workers AI API token.
2. Sign in, build the site and create the project:

   ```powershell
   npx vercel login
   npm --prefix frontend run build
   npx vercel link
   ```
3. In the Vercel project, under Settings > Environment Variables, add `GROQ_API_KEY`, `OPENALEX_API_KEY`,
   `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`.
4. Publish. Repeat this after every change:

   ```powershell
   npx vercel deploy --prod
   ```

Vercel empties the cache when the app sleeps, and may run more than one copy when it is busy. Request limits then count per
copy. If Cloudflare's free daily use runs out, papers are ordered by matching words and the page says so.

## On any other host

- **One process only.** The arXiv queue, request limits and search queue are kept in memory. Do not use `--workers`.
- **Host.** It needs Python 3.11+, room for the embedding model, and a disk that survives restarts for the database. Set
  `RESEARCH_SEARCH_DATA` to a folder on that disk. Put both API keys in the host's secret settings, never in the code.
- **Behind a host's proxy**, set `FORWARDED_ALLOW_IPS=*` (only when the app cannot be reached except through the proxy).
  Otherwise every visitor looks like one address and they share one request limit.
- **Health check:** `GET /api/health`. `model_ready` turns true once the embedding model has loaded.
- **Limits per address** are in `backend/guard.py`: 30 searches a minute and 200 an hour, 20 and 150 for AI requests.
- **Built in:** three searches run at once and the rest queue; AI requests end within 85 seconds; complete searches are
  remembered for three days; expired data is removed every six hours; the study endpoints are off unless `ENABLE_STUDY=1`.

Paper data comes from [OpenAlex](https://openalex.org) (CC0).

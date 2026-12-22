# Research Search

Ask a question in everyday language, get academic papers, and see how they connect.

![Search results beside the literature map](docs/search.jpg)

Undergraduates often know what they want to find out but not the terms researchers use for it. This tool
takes the question as they would say it, ranks papers by meaning, and draws a live map of the citations,
concepts and variables that link them.

## What it does

| Objective | How it is met |
|---|---|
| 1. Semantic search in natural language | Finds candidates among OpenAlex's index of scholarly works, then ranks them locally with sentence embeddings combined with BM25. Shows the abstract sentence closest to the question. |
| 2. Automatic graph of citations and variables | Streams a map in stages: papers, shared concepts, citations and commonly cited works, then variables and the direction of their effects. Every variable link shows the sentence it came from. |
| 3. Usability and search efficiency | An automatic benchmark on 323 labelled queries, and a built-in blind study that times people using this tool against keyword search. |

![The enlarged map](docs/map.jpg)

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

- **`GROQ_API_KEY`** turns on question rewriting into research terms, variable extraction by an LLM, and
  "Explain simply". Without it, the app uses relevance feedback and sentence patterns instead.
- **`OPENALEX_API_KEY`** raises the daily search budget about tenfold. Without it, everyone on your network
  shares a small free budget, roughly 40 new searches a day. Repeated searches are cached for a week.

## How it works

```
question ─► Groq: rewrite in research terms (optional)
         ─► OpenAlex: semantic index + keyword search ─► up to ~75 candidates
         ─► local ranking: 0.7 × embedding similarity + 0.3 × BM25 + small citation bonus
         ─► top 20 papers ─► map, streamed over server-sent events
                              papers ► shared concepts ► citations ► variables
```

- **Fallback when OpenAlex pauses semantic search.** It does this to free users under load. The app then learns
  academic vocabulary from the best keyword matches, searches again with it, and tells the user.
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

**The study with people has not been run yet.** The app at `/#/study` is ready to collect it: six tasks each,
three per system, with systems unlabelled and counterbalanced. It records time, searches, papers opened and
success, plus the System Usability Scale. Results and a CSV export appear on the Evaluation page. To let
classmates on the same network join, start the server with `--host 0.0.0.0`.

## Limits

- The benchmark covers health topics and tests the ranking step, not OpenAlex's coverage or the Groq rewriting.
  Live search also embeds a shorter part of each abstract (80 words, against 160) to keep it fast.
- Study tasks are marked using NFCorpus labels, which are incomplete, so a sensible choice can be marked wrong.
- Pattern-based variable extraction misses many relations and sometimes misreads one. Check the quoted sentence.
- "Increases" and "causes" on the map report what an abstract says. They are not proof of causation.
- A new search takes about 5 to 8 seconds on a laptop CPU, mostly spent embedding abstracts.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

Paper data comes from [OpenAlex](https://openalex.org) (CC0).

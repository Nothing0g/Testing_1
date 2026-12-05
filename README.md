# MiseMate — Pantry-aware Cooking Agent

**MiseMate** is a recipe discovery and kitchen-planning agent. It is deliberately not a career, job-search, or student-services product. It demonstrates relevant AI product engineering patterns in a different domain: retrieval, personalization, tool use, persistent context, ranking, evaluation, and reliable APIs.

**Live demo:** https://nothing0g.github.io/Testing_1/

## What it does

- Finds meals from a natural-language craving and the ingredients in your pantry.
- Supports **semantic retrieval** with MiniLM sentence embeddings in the browser and Python backend, with a keyword-scoring fallback.
- Ranks candidates using query relevance, pantry coverage, available time, dietary constraints, and saved taste preferences.
- Remembers ingredients to avoid, flavours you like, saved recipes, and cooking history.
- Shows an inspectable tool trace for memory reads/writes, recipe retrieval, constraint checks, ranking, and shopping-list generation.
- Includes a FastAPI + SQLite backend and an optional Gemini function-calling agent.

## Live GitHub Pages demo

The Pages version is a static browser app. It does not need an API key, server, or database.

1. Open the site and enter a craving such as "spicy, high-protein vegetarian dinner".
2. Edit your pantry and set your time and eating-style constraints.
3. Click the engine status at the top to load all-MiniLM-L6-v2 in the browser. The first download can take a little while. The browser caches the model. Without it, keyword retrieval remains available.
4. Add a dislike or flavour preference under **Your kitchen memory**, then search again.
5. View a recipe method, save a recipe, log a cooking event, or inspect missing ingredients.

The browser demo stores preferences in localStorage. It is a curated portfolio demo, not a live food database. The model is downloaded from a public CDN when semantic mode is enabled.

## Local Python backend

The backend adds SQLite persistence, sentence-transformer retrieval, typed API contracts, and an LLM agent that calls a bounded set of registered tools.

### Run

~~~bash
python -m venv .venv
~~~

Windows PowerShell:

~~~powershell
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
~~~

macOS/Linux:

~~~bash
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
~~~

Open the interactive API docs at http://127.0.0.1:8000/docs.

The first embedding search downloads sentence-transformers/all-MiniLM-L6-v2. If the model or package is unavailable, the API falls back to lexical retrieval.

### Enable the LLM agent

Set a server-side Gemini API key before starting the backend. Never put this key in index.html, app.js, GitHub Pages, or a committed file.

Windows PowerShell:

~~~powershell
$env:GEMINI_API_KEY="your-key"
$env:GEMINI_MODEL="gemini-2.5-flash"
uvicorn backend.main:app --reload
~~~

macOS/Linux:

~~~bash
export GEMINI_API_KEY="your-key"
export GEMINI_MODEL="gemini-2.5-flash"
uvicorn backend.main:app --reload
~~~

The model can call only these registered tools:

- search_recipes — retrieve and rank meals under time and dietary constraints.
- inspect_recipe — fetch exact ingredients and cooking steps for a recipe ID.
- read_kitchen_memory — read pantry and taste preferences.
- remember_preference — save a like or an ingredient to avoid.
- build_shopping_list — compare a recipe with the saved pantry.

Tool arguments are validated by the backend; tool outputs are returned to the model before it generates a final response. The agent does not have unrestricted system access.

### API routes

| Route | Purpose |
|---|---|
| GET /api/health | Service, recipe-count, and model configuration status |
| GET /api/recipes | Read the curated recipe index |
| GET /api/profile | Read saved kitchen context and activity stats |
| PUT /api/profile | Update pantry, dislikes, preferences, diet, and time |
| POST /api/search | Retrieval, filters, and personalized ranking |
| POST /api/events | Record a saved or cooked recipe |
| POST /api/agent | Gemini function-calling agent; requires a server key |
| GET /api/evaluation | Recall@5 and MRR@5 report on authored test queries |

SQLite is stored at backend/misemate.db by default. Set MISEMATE_DB to change the location. The sample user_id is a demo identifier, not production authentication. Do not expose the backend publicly without adding real authentication, rate limits, and deployment hardening.

## Retrieval and ranking

The backend uses MiniLM sentence embeddings when available. If embeddings are unavailable, it uses a deterministic lexical scorer. Candidates then pass diet, time, and dislike constraints. The final baseline score combines:

- Query relevance: 52%
- Pantry coverage: 28%
- Time fit: 12%
- Saved taste fit: 8%

These weights are explicit and inspectable. They are a baseline, not a learned recommender.

## Evaluation and tests

Run the tests:

~~~bash
pytest -q
~~~

Run the retrieval evaluation:

~~~bash
python -c "from backend.core import evaluate_retrieval; print(evaluate_retrieval())"
~~~

The evaluation set contains six fixed natural-language queries with known relevant recipe IDs. It reports Recall@5 and Mean Reciprocal Rank at 5. This is a small, authored demonstration set; the metrics are not a production benchmark.

Tests cover:
- recipe catalogue and data contracts;
- query/pantry ranking;
- dietary and time constraints;
- avoided ingredients;
- SQLite preference persistence and cooking events;
- missing-ingredient generation;
- retrieval evaluation and HTTP endpoints.

## Repository structure

~~~text
.
├── index.html
├── styles.css
├── app.js
├── data/
│   └── recipes.json
├── backend/
│   ├── __init__.py
│   ├── core.py
│   ├── main.py
│   └── requirements.txt
├── tests/
│   └── test_core.py
└── .github/
    └── workflows/
        └── pages.yml
~~~

## GitHub Pages deployment

A GitHub Actions workflow publishes the repository root on every push to main.

1. Open this repository's **Settings → Pages**.
2. Under **Build and deployment**, select **GitHub Actions** as the source (one-time setup if Pages is not already enabled).
3. Open the **Actions** tab and check the **Deploy MiseMate to GitHub Pages** workflow.
4. When it finishes, the site is available at https://nothing0g.github.io/Testing_1/.

The workflow also supports manual deployment through **Actions → Deploy MiseMate to GitHub Pages → Run workflow**.

## Known limitations

- The Pages demo uses one browser's local storage; it does not sync profiles across devices.
- Browser semantic mode depends on downloading the MiniLM model from a CDN. Keyword search works without it.
- The recipe index is curated and static. A production version would need a licensed, refreshable food catalogue and ingestion pipeline.
- The LLM route runs only in the local backend in this repository. The static GitHub Pages app does not expose API keys or call the agent endpoint.
- Nutrition values are rough authored estimates for demonstration, not dietary or medical advice.
- The sample backend uses a demo user identifier and is not ready for public multi-user deployment.

---
Built as a portfolio project focused on AI agent engineering, retrieval, personalization, Python APIs, and evaluation.
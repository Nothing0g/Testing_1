from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECIPE_FILE = PROJECT_ROOT / "data" / "recipes.json"
DEFAULT_USER = "demo-user"
_EMBEDDER = None
_RECIPE_VECTORS = None
_EMBEDDING_ERROR: str | None = None


def _database_path() -> Path:
    path = Path(os.getenv("MISEMATE_DB", str(PROJECT_ROOT / "backend" / "misemate.db")))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def connect_db() -> sqlite3.Connection:
    connection = sqlite3.connect(_database_path())
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def db_session():
    connection = connect_db()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db() -> None:
    with db_session() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                user_id TEXT PRIMARY KEY,
                pantry_json TEXT NOT NULL DEFAULT '[]',
                avoid_json TEXT NOT NULL DEFAULT '[]',
                prefer_json TEXT NOT NULL DEFAULT '[]',
                diet TEXT NOT NULL DEFAULT 'any',
                max_minutes INTEGER NOT NULL DEFAULT 35,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                recipe_id TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('saved', 'cooked')),
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_user_action
                ON events(user_id, action);
            """
        )


@lru_cache(maxsize=1)
def load_recipes() -> list[dict[str, Any]]:
    with RECIPE_FILE.open("r", encoding="utf-8") as handle:
        recipes = json.load(handle)
    if not isinstance(recipes, list) or not recipes:
        raise ValueError("Recipe index must be a non-empty JSON array.")
    return recipes


def get_recipe(recipe_id: str) -> dict[str, Any] | None:
    return next((item for item in load_recipes() if item["id"] == recipe_id), None)


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9\s-]", " ", str(value).lower()).strip()


def tokens(value: str) -> list[str]:
    return [part for part in normalize(value).split() if part]


def parse_items(value: list[str] | str | None) -> list[str]:
    raw = value.split(",") if isinstance(value, str) else (value or [])
    return list(dict.fromkeys(normalize(str(item)) for item in raw if normalize(str(item))))


def _recipe_text(recipe: dict[str, Any]) -> str:
    return " ".join(
        [
            recipe.get("title", ""),
            recipe.get("summary", ""),
            recipe.get("description", ""),
            recipe.get("category", ""),
            " ".join(recipe.get("ingredients", [])),
            " ".join(recipe.get("diets", [])),
            " ".join(recipe.get("flavours", [])),
        ]
    )


def _lexical_score(query: str, recipe: dict[str, Any]) -> float:
    query_terms = set(tokens(query))
    document_terms = tokens(_recipe_text(recipe))
    if not query_terms:
        return 0.0
    counts: dict[str, int] = {}
    for token in document_terms:
        counts[token] = counts.get(token, 0) + 1
    score = sum(1 + math.log1p(counts.get(term, 0)) for term in query_terms if counts.get(term))
    return score / math.sqrt(len(document_terms) + 1)


def _ingredient_match(ingredient: str, pantry: list[str]) -> bool:
    target = normalize(ingredient)
    for item in pantry:
        source = normalize(item)
        if source == target or source in target or target in source:
            return True
        if set(tokens(source)) & set(tokens(target)):
            return True
    return False


def _get_embeddings() -> tuple[Any, Any] | None:
    global _EMBEDDER, _RECIPE_VECTORS, _EMBEDDING_ERROR
    if _EMBEDDER is not None and _RECIPE_VECTORS is not None:
        return _EMBEDDER, _RECIPE_VECTORS
    if _EMBEDDING_ERROR:
        return None
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        texts = [_recipe_text(recipe) for recipe in load_recipes()]
        _RECIPE_VECTORS = _EMBEDDER.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return _EMBEDDER, _RECIPE_VECTORS
    except Exception as exc:  # optional dependency/model download can fail
        _EMBEDDING_ERROR = str(exc)
        return None


def embedding_status() -> dict[str, Any]:
    available = _get_embeddings() is not None
    return {
        "available": available,
        "model": "sentence-transformers/all-MiniLM-L6-v2" if available else None,
        "fallback": "BM25-style lexical scoring",
        "detail": _EMBEDDING_ERROR if not available else None,
    }


def get_profile(user_id: str = DEFAULT_USER) -> dict[str, Any]:
    init_db()
    with db_session() as db:
        row = db.execute("SELECT * FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return {
                "user_id": user_id,
                "pantry": ["chickpeas", "spinach", "onion", "rice", "coconut milk", "tomatoes"],
                "avoid": [],
                "prefer": [],
                "diet": "any",
                "max_minutes": 35,
            }
        return {
            "user_id": row["user_id"],
            "pantry": json.loads(row["pantry_json"]),
            "avoid": json.loads(row["avoid_json"]),
            "prefer": json.loads(row["prefer_json"]),
            "diet": row["diet"],
            "max_minutes": row["max_minutes"],
        }


def update_profile(user_id: str = DEFAULT_USER, **changes: Any) -> dict[str, Any]:
    current = get_profile(user_id)
    allowed = {"pantry", "avoid", "prefer", "diet", "max_minutes"}
    for key, value in changes.items():
        if key not in allowed or value is None:
            continue
        if key in {"pantry", "avoid", "prefer"}:
            current[key] = parse_items(value)
        elif key == "diet":
            if value not in {"any", "vegetarian", "vegan", "high-protein", "gluten-free"}:
                raise ValueError("Unsupported diet filter.")
            current[key] = value
        elif key == "max_minutes":
            current[key] = max(5, min(180, int(value)))

    with db_session() as db:
        db.execute(
            """
            INSERT INTO profiles(user_id, pantry_json, avoid_json, prefer_json, diet, max_minutes, updated_at)
            VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                pantry_json=excluded.pantry_json,
                avoid_json=excluded.avoid_json,
                prefer_json=excluded.prefer_json,
                diet=excluded.diet,
                max_minutes=excluded.max_minutes,
                updated_at=excluded.updated_at
            """,
            (
                user_id,
                json.dumps(current["pantry"]),
                json.dumps(current["avoid"]),
                json.dumps(current["prefer"]),
                current["diet"],
                current["max_minutes"],
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    return current


def record_event(user_id: str, recipe_id: str, action: str) -> dict[str, Any]:
    if action not in {"saved", "cooked"}:
        raise ValueError("Action must be 'saved' or 'cooked'.")
    if get_recipe(recipe_id) is None:
        raise ValueError("Unknown recipe_id.")
    init_db()
    with db_session() as db:
        db.execute(
            "INSERT INTO events(user_id, recipe_id, action, created_at) VALUES(?, ?, ?, ?)",
            (user_id, recipe_id, action, datetime.now(timezone.utc).isoformat()),
        )
    if action == "cooked":
        recipe = get_recipe(recipe_id) or {}
        profile = get_profile(user_id)
        preferences = profile["prefer"] + recipe.get("flavours", [])[:1]
        update_profile(user_id, prefer=preferences)
    return get_stats(user_id)


def get_stats(user_id: str = DEFAULT_USER) -> dict[str, Any]:
    init_db()
    with db_session() as db:
        rows = db.execute(
            "SELECT action, COUNT(*) AS count FROM events WHERE user_id = ? GROUP BY action",
            (user_id,),
        ).fetchall()
    counts = {row["action"]: row["count"] for row in rows}
    return {"saved": counts.get("saved", 0), "cooked": counts.get("cooked", 0)}


def build_shopping_list(recipe_id: str, pantry: list[str]) -> list[str]:
    recipe = get_recipe(recipe_id)
    if recipe is None:
        raise ValueError("Unknown recipe_id.")
    items = parse_items(pantry)
    return [ingredient for ingredient in recipe["ingredients"] if not _ingredient_match(ingredient, items)]


def search_recipes(
    query: str,
    user_id: str = DEFAULT_USER,
    pantry: list[str] | None = None,
    diet: str | None = None,
    max_minutes: int | None = None,
    top_k: int = 5,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    profile = get_profile(user_id)
    active_pantry = parse_items(pantry if pantry is not None else profile["pantry"])
    active_diet = diet if diet is not None else profile["diet"]
    active_minutes = int(max_minutes if max_minutes is not None else profile["max_minutes"])
    if active_diet not in {"any", "vegetarian", "vegan", "high-protein", "gluten-free"}:
        raise ValueError("Unsupported diet filter.")
    active_minutes = max(5, min(180, active_minutes))
    recipes = load_recipes()

    semantic_scores = None
    semantic_enabled = False
    if use_embeddings:
        embedding_data = _get_embeddings()
        if embedding_data is not None:
            import numpy as np

            model, vectors = embedding_data
            query_vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
            semantic_scores = np.maximum(0.0, np.dot(vectors, query_vector))
            semantic_enabled = True

    lexical_scores = [_lexical_score(query, recipe) for recipe in recipes]
    lexical_max = max(lexical_scores, default=0.0) or 1.0
    ranked: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        if active_diet != "any" and active_diet not in recipe.get("diets", []):
            continue
        if recipe["minutes"] > active_minutes:
            continue
        searchable = normalize(_recipe_text(recipe))
        avoid_hits = [term for term in profile["avoid"] if term and term in searchable]
        if avoid_hits:
            continue

        lexical = lexical_scores[index] / lexical_max
        retrieval = float(semantic_scores[index]) if semantic_enabled else lexical
        pantry_hits = [
            item for item in recipe["ingredients"] if _ingredient_match(item, active_pantry)
        ]
        pantry_coverage = len(pantry_hits) / max(1, len(recipe["ingredients"]))
        preference_hits = [
            flavour for flavour in recipe.get("flavours", [])
            if any(pref in normalize(flavour + " " + recipe["description"]) for pref in profile["prefer"])
        ]
        taste_fit = min(1.0, len(preference_hits) / max(1, len(profile["prefer"]))) if profile["prefer"] else 0.5
        time_fit = 1.0 if recipe["minutes"] <= active_minutes else max(
            0.0, 1.0 - (recipe["minutes"] - active_minutes) / 50
        )
        score = 0.52 * retrieval + 0.28 * pantry_coverage + 0.12 * time_fit + 0.08 * taste_fit
        ranked.append(
            {
                "recipe": recipe,
                "score": round(float(score), 4),
                "retrieval_score": round(float(retrieval), 4),
                "pantry_coverage": round(float(pantry_coverage), 4),
                "pantry_matches": pantry_hits,
                "missing_ingredients": build_shopping_list(recipe["id"], active_pantry),
                "preference_matches": preference_hits,
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    limit = max(1, min(20, int(top_k)))
    return {
        "query": query,
        "retrieval_mode": "semantic+lexical" if semantic_enabled else "lexical_fallback",
        "constraints": {"diet": active_diet, "max_minutes": active_minutes, "pantry": active_pantry},
        "results": ranked[:limit],
        "total_candidates": len(ranked),
    }


EVALUATION_CASES = [
    ("creamy coconut chickpea curry spinach", "coconut-chickpea-curry"),
    ("quick lemon red lentil soup", "lemon-lentil-soup"),
    ("crispy tofu sesame rice bowl", "sesame-tofu-bowl"),
    ("jammy eggs in spicy tomato rice", "tomato-egg-rice"),
    ("smoky black bean tacos lime", "black-bean-tacos"),
    ("ginger sesame fried rice leftovers", "ginger-sesame-fried-rice"),
]


def evaluate_retrieval(use_embeddings: bool = False) -> dict[str, Any]:
    hits = 0
    reciprocal_ranks = []
    details = []
    for query, expected_id in EVALUATION_CASES:
        response = search_recipes(
            query, pantry=[], diet="any", max_minutes=60, top_k=5,
            use_embeddings=use_embeddings,
        )
        ids = [item["recipe"]["id"] for item in response["results"]]
        rank = ids.index(expected_id) + 1 if expected_id in ids else None
        hits += int(rank is not None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        details.append({"query": query, "expected": expected_id, "rank": rank})
    count = len(EVALUATION_CASES)
    return {
        "cases": count,
        "recall_at_5": round(hits / count, 4),
        "mrr_at_5": round(sum(reciprocal_ranks) / count, 4),
        "details": details,
        "note": "Small, authored demonstration set; not a production benchmark.",
    }

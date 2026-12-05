import json

import pytest
from fastapi.testclient import TestClient

from backend import core
from backend.main import app


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("MISEMATE_DB", str(tmp_path / "test.sqlite3"))
    core.init_db()
    return tmp_path


def test_recipe_catalog_is_non_empty():
    recipes = core.load_recipes()
    assert len(recipes) >= 15
    assert all({"id", "title", "ingredients", "steps"} <= set(recipe) for recipe in recipes)


def test_search_prioritizes_query_and_pantry_match(isolated_db):
    result = core.search_recipes(
        "creamy coconut chickpea curry with spinach",
        user_id="test-search",
        pantry=["chickpeas", "spinach", "onion", "coconut milk", "tomatoes"],
        diet="vegetarian",
        max_minutes=40,
        top_k=5,
        use_embeddings=False,
    )
    assert result["results"]
    assert result["results"][0]["recipe"]["id"] == "coconut-chickpea-curry"
    assert result["retrieval_mode"] == "lexical_fallback"


def test_constraints_exclude_incompatible_recipes(isolated_db):
    result = core.search_recipes(
        "quick protein dinner",
        user_id="test-filter",
        diet="vegan",
        max_minutes=20,
        pantry=[],
        use_embeddings=False,
    )
    assert all("vegan" in item["recipe"]["diets"] for item in result["results"])
    assert all(item["recipe"]["minutes"] <= 20 for item in result["results"])


def test_avoid_preference_removes_recipe(isolated_db):
    core.update_profile("test-avoid", avoid=["mushrooms"], pantry=["orzo", "garlic"])
    result = core.search_recipes(
        "garlic mushroom orzo",
        user_id="test-avoid",
        diet="any",
        max_minutes=60,
        use_embeddings=False,
    )
    ids = [item["recipe"]["id"] for item in result["results"]]
    assert "mushroom-orzo" not in ids


def test_profile_persists_and_cooking_updates_taste_memory(isolated_db):
    profile = core.update_profile(
        "test-memory",
        pantry=["rice", "tofu"],
        avoid=["coriander"],
        prefer=["spicy"],
        diet="vegetarian",
        max_minutes=25,
    )
    assert profile["pantry"] == ["rice", "tofu"]
    reloaded = core.get_profile("test-memory")
    assert reloaded["avoid"] == ["coriander"]
    assert reloaded["prefer"] == ["spicy"]

    stats = core.record_event("test-memory", "sesame-tofu-bowl", "cooked")
    assert stats["cooked"] == 1
    assert core.get_profile("test-memory")["prefer"]


def test_shopping_list_compares_recipe_to_pantry(isolated_db):
    missing = core.build_shopping_list(
        "coconut-chickpea-curry", ["chickpeas", "spinach", "onion"]
    )
    assert "coconut milk" in missing
    assert "chickpeas" not in missing


def test_retrieval_evaluation_reports_metrics(isolated_db):
    report = core.evaluate_retrieval(use_embeddings=False)
    assert report["cases"] >= 5
    assert 0 <= report["recall_at_5"] <= 1
    assert 0 <= report["mrr_at_5"] <= 1


def test_http_api_health_and_search(isolated_db):
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["recipe_count"] >= 15

        result = client.post(
            "/api/search",
            json={
                "user_id": "test-http",
                "query": "lemon lentil soup",
                "diet": "vegan",
                "max_minutes": 45,
                "use_embeddings": False,
            },
        )
        assert result.status_code == 200
        assert result.json()["results"]

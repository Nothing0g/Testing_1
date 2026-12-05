from __future__ import annotations

import json
import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend import core

app = FastAPI(
    title="MiseMate API",
    description="Pantry-aware recipe retrieval, personalization, and bounded agent tools.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["*"],
)


class ProfileUpdate(BaseModel):
    user_id: str = "demo-user"
    pantry: list[str] | None = None
    avoid: list[str] | None = None
    prefer: list[str] | None = None
    diet: str | None = None
    max_minutes: int | None = Field(default=None, ge=5, le=180)


class SearchRequest(BaseModel):
    user_id: str = "demo-user"
    query: str = Field(min_length=1, max_length=500)
    pantry: list[str] | None = None
    diet: str | None = None
    max_minutes: int | None = Field(default=None, ge=5, le=180)
    top_k: int = Field(default=5, ge=1, le=20)
    use_embeddings: bool = True


class EventRequest(BaseModel):
    user_id: str = "demo-user"
    recipe_id: str
    action: Literal["saved", "cooked"] = "cooked"


class AgentRequest(BaseModel):
    user_id: str = "demo-user"
    prompt: str = Field(min_length=1, max_length=1500)


@app.on_event("startup")
def startup() -> None:
    core.init_db()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "recipe_count": len(core.load_recipes()),
        "llm_configured": bool(os.getenv("GEMINI_API_KEY")),
        "embedding_model": "all-MiniLM-L6-v2 (lazy-loaded on first search)",
        "retrieval_fallback": "keyword scoring",
    }


@app.get("/api/recipes")
def recipes() -> dict[str, Any]:
    return {"count": len(core.load_recipes()), "recipes": core.load_recipes()}


@app.get("/api/profile")
def read_profile(user_id: str = "demo-user") -> dict[str, Any]:
    profile = core.get_profile(user_id)
    return {"profile": profile, "stats": core.get_stats(user_id)}


@app.put("/api/profile")
def write_profile(payload: ProfileUpdate) -> dict[str, Any]:
    try:
        changes = payload.model_dump(exclude={"user_id"}, exclude_unset=True)
        profile = core.update_profile(payload.user_id, **changes)
        return {"profile": profile}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/search")
def search(payload: SearchRequest) -> dict[str, Any]:
    try:
        return core.search_recipes(
            query=payload.query,
            user_id=payload.user_id,
            pantry=payload.pantry,
            diet=payload.diet,
            max_minutes=payload.max_minutes,
            top_k=payload.top_k,
            use_embeddings=payload.use_embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/events")
def create_event(payload: EventRequest) -> dict[str, Any]:
    try:
        stats = core.record_event(payload.user_id, payload.recipe_id, payload.action)
        return {"status": "recorded", "stats": stats}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/evaluation")
def evaluation(use_embeddings: bool = False) -> dict[str, Any]:
    return core.evaluate_retrieval(use_embeddings=use_embeddings)


def _tool_declarations() -> list[dict[str, Any]]:
    return [
        {
            "name": "search_recipes",
            "description": "Search and rank meals for a natural-language craving under time and diet constraints.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "query": {"type": "STRING", "description": "What kind of meal the user wants."},
                    "diet": {"type": "STRING", "description": "Optional diet filter: any, vegetarian, vegan, high-protein, gluten-free."},
                    "max_minutes": {"type": "INTEGER", "description": "Maximum preparation time in minutes."},
                },
                "required": ["query"],
            },
        },
        {
            "name": "inspect_recipe",
            "description": "Get exact ingredients, method, and recipe details by recipe ID.",
            "parameters": {
                "type": "OBJECT",
                "properties": {"recipe_id": {"type": "STRING"}},
                "required": ["recipe_id"],
            },
        },
        {
            "name": "read_kitchen_memory",
            "description": "Read the user's saved pantry, dietary filter, dislikes, and flavour preferences.",
            "parameters": {"type": "OBJECT", "properties": {}, "required": []},
        },
        {
            "name": "remember_preference",
            "description": "Save a user preference. Use kind 'avoid' for an ingredient to avoid or 'like' for a preferred flavour.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "item": {"type": "STRING"},
                    "kind": {"type": "STRING", "enum": ["avoid", "like"]},
                },
                "required": ["item", "kind"],
            },
        },
        {
            "name": "build_shopping_list",
            "description": "Compare the recipe ingredients with the saved pantry and return missing items.",
            "parameters": {
                "type": "OBJECT",
                "properties": {"recipe_id": {"type": "STRING"}},
                "required": ["recipe_id"],
            },
        },
    ]


def _execute_tool(name: str, arguments: dict[str, Any], user_id: str) -> Any:
    if name == "search_recipes":
        return core.search_recipes(
            query=str(arguments.get("query", "")),
            user_id=user_id,
            diet=arguments.get("diet"),
            max_minutes=arguments.get("max_minutes"),
            top_k=5,
        )
    if name == "inspect_recipe":
        recipe = core.get_recipe(str(arguments.get("recipe_id", "")))
        if recipe is None:
            return {"error": "Unknown recipe_id"}
        return recipe
    if name == "read_kitchen_memory":
        return {"profile": core.get_profile(user_id), "stats": core.get_stats(user_id)}
    if name == "remember_preference":
        item = str(arguments.get("item", "")).strip()
        kind = arguments.get("kind")
        if not item or kind not in {"avoid", "like"}:
            return {"error": "Provide a non-empty item and kind 'avoid' or 'like'."}
        profile = core.get_profile(user_id)
        key = "avoid" if kind == "avoid" else "prefer"
        profile[key] = core.parse_items(profile[key] + [item])
        return {"profile": core.update_profile(user_id, **{key: profile[key]})}
    if name == "build_shopping_list":
        profile = core.get_profile(user_id)
        return {
            "recipe_id": arguments.get("recipe_id"),
            "missing_ingredients": core.build_shopping_list(
                str(arguments.get("recipe_id", "")), profile["pantry"]
            ),
        }
    return {"error": "Tool is not registered."}


@app.post("/api/agent")
def agent(payload: AgentRequest) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Set GEMINI_API_KEY in the backend environment to enable the LLM function-calling agent.",
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Install the google-genai package to enable the LLM agent.",
        ) from exc

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    tool = types.Tool(function_declarations=_tool_declarations())
    config = types.GenerateContentConfig(
        system_instruction=(
            "You are MiseMate, a cooking assistant. Use tools to search the curated recipe shelf, "
            "inspect exact recipe details, read and update kitchen memory, or build a shopping list. "
            "Do not invent recipe IDs, ingredients, or cooking instructions. Respect saved dislikes "
            "and diet constraints. Ask one concise follow-up only when a necessary detail is missing. "
            "Explain that recipes and nutrition values are curated demo estimates, not medical advice."
        ),
        tools=[tool],
        temperature=0.2,
    )
    history: list[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=payload.prompt)])
    ]
    trace: list[dict[str, Any]] = []
    try:
        response = client.models.generate_content(model=model_name, contents=history, config=config)
        for _ in range(5):
            candidate = response.candidates[0] if response.candidates else None
            model_content = candidate.content if candidate else None
            parts = model_content.parts if model_content else []
            calls = [part.function_call for part in parts if getattr(part, "function_call", None)]
            if not calls:
                break
            history.append(model_content)
            function_parts = []
            for call in calls:
                arguments = dict(call.args or {})
                result = _execute_tool(call.name, arguments, payload.user_id)
                trace.append({"tool": call.name, "arguments": arguments, "result": result})
                function_parts.append(
                    types.Part.from_function_response(
                        name=call.name, response={"result": result}
                    )
                )
            history.append(types.Content(role="user", parts=function_parts))
            response = client.models.generate_content(
                model=model_name, contents=history, config=config
            )
        answer = response.text or "I could not produce a final response. Please try a more specific request."
        return {"answer": answer, "tool_trace": trace, "model": model_name}
    except Exception as exc:
        raise HTTPException(status_code=502, detail="The model request failed: " + str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

const MEMORY_KEY = "misemate.memory.v1";
const $ = (selector) => document.querySelector(selector);

const ui = {
  prompt: $("#prompt"), pantry: $("#pantry"), diet: $("#diet"), time: $("#time"),
  timeValue: $("#time-value"), search: $("#search-button"), results: $("#results"),
  message: $("#agent-message"), title: $("#results-title"), count: $("#result-count"),
  trace: $("#trace-list"), traceState: $("#trace-state"), engine: $("#engine-status"),
  engineLabel: $("#engine-label"), avoid: $("#avoid"), prefer: $("#prefer"), toast: $("#toast")
};

let recipes = [];
let memory = loadMemory();
let embedder = null;
let recipeVectors = null;
let toastTimer = null;

function loadMemory() {
  try {
    const raw = JSON.parse(localStorage.getItem(MEMORY_KEY) || "{}");
    return {
      pantry: Array.isArray(raw.pantry) ? raw.pantry : ["chickpeas","spinach","onion","rice","coconut milk","tomatoes"],
      avoid: Array.isArray(raw.avoid) ? raw.avoid : [],
      prefer: Array.isArray(raw.prefer) ? raw.prefer : [],
      diet: raw.diet || "any",
      maxMinutes: Number(raw.maxMinutes || 35),
      cooked: Array.isArray(raw.cooked) ? raw.cooked : [],
      saved: Array.isArray(raw.saved) ? raw.saved : []
    };
  } catch (_) {
    return {pantry:[],avoid:[],prefer:[],diet:"any",maxMinutes:35,cooked:[],saved:[]};
  }
}
function persistMemory() {
  localStorage.setItem(MEMORY_KEY, JSON.stringify(memory));
  renderMemory();
}
function normalize(value) {
  return String(value || "").toLowerCase().normalize("NFKD").replace(/[^a-z0-9\s-]/g, " ").trim();
}
function tokens(value) {
  return normalize(value).split(/\s+/).filter(Boolean);
}
function unique(values) {
  return [...new Set(values.map(x => normalize(x)).filter(Boolean))];
}
function parseList(value) {
  return unique(String(value || "").split(","));
}
function overlaps(terms, value) {
  const haystack = new Set(tokens(value));
  return unique(terms).filter(term => tokens(term).some(token => haystack.has(token)));
}
function ingredientPresent(ingredient, pantry) {
  const target = normalize(ingredient);
  return pantry.some(item => {
    const source = normalize(item);
    return source === target || target.includes(source) || source.includes(target) ||
      tokens(source).some(token => tokens(target).includes(token));
  });
}
function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, function(char) {
    return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char];
  });
}
function showToast(message) {
  ui.toast.textContent = message;
  ui.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ui.toast.classList.remove("show"), 2600);
}
function setTrace(items, state) {
  ui.traceState.textContent = state || "DONE";
  ui.trace.innerHTML = items.map(item => '<span class="trace-pill">' + escapeHTML(item) + '</span>').join("");
}
function recipeText(recipe) {
  return [recipe.title,recipe.summary,recipe.description,recipe.category,
    recipe.ingredients.join(" "),recipe.diets.join(" "),recipe.flavours.join(" ")].join(". ");
}
function lexicalScore(query, recipe) {
  const queryTokens = unique(tokens(query));
  if (!queryTokens.length) return 0;
  const docTokens = tokens(recipeText(recipe));
  const counts = new Map();
  docTokens.forEach(token => counts.set(token,(counts.get(token)||0)+1));
  let score = 0;
  queryTokens.forEach(token => {
    const count = counts.get(token) || 0;
    if (count) score += 1 + Math.log(1 + count);
  });
  return score / Math.sqrt(docTokens.length + 1);
}
function dot(a,b) {
  let total = 0;
  for (let i=0;i<Math.min(a.length,b.length);i++) total += a[i]*b[i];
  return total;
}
async function enableSemanticSearch() {
  if (embedder && recipeVectors) return true;
  ui.engine.disabled = true;
  ui.engineLabel.textContent = "Loading MiniLM embeddings…";
  try {
    const module = await import("https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2");
    module.env.allowLocalModels = false;
    module.env.useBrowserCache = true;
    embedder = await module.pipeline("feature-extraction","Xenova/all-MiniLM-L6-v2");
    const output = await embedder(recipes.map(recipeText),{pooling:"mean",normalize:true});
    const data = Array.from(output.data);
    const dimension = output.dims[output.dims.length - 1];
    recipeVectors = recipes.map((_,index)=>data.slice(index*dimension,(index+1)*dimension));
    ui.engineLabel.textContent = "MiniLM semantic search active";
    showToast("Semantic retrieval is ready.");
    return true;
  } catch (error) {
    console.error("Semantic model unavailable; using lexical retrieval.",error);
    embedder = null;
    recipeVectors = null;
    ui.engineLabel.textContent = "Keyword search active · semantic model unavailable";
    showToast("Could not load the embedding model. Keyword search still works.");
    return false;
  } finally {
    ui.engine.disabled = false;
  }
}
async function semanticScores(query) {
  if (!embedder || !recipeVectors) return null;
  const output = await embedder(query,{pooling:"mean",normalize:true});
  const vector = Array.from(output.data);
  return recipeVectors.map(item=>Math.max(0,dot(vector,item)));
}
function passesDiet(recipe,diet) {
  return !diet || diet==="any" || recipe.diets.includes(diet);
}
function scoreCandidates(query,pantry,diet,maxMinutes,semantic) {
  const rawLexical = recipes.map(recipe=>lexicalScore(query,recipe));
  const maxLexical = Math.max(0.00001,...rawLexical);
  return recipes.map((recipe,index)=>{
    const lexical = rawLexical[index]/maxLexical;
    const retrieval = semantic ? semantic[index] : lexical;
    const pantryHits = recipe.ingredients.filter(item=>ingredientPresent(item,pantry));
    const pantryCoverage = pantryHits.length/Math.max(1,recipe.ingredients.length);
    const preferenceHits = overlaps(memory.prefer,recipe.flavours.join(" ")+" "+recipe.description);
    const avoidHits = memory.avoid.filter(term=>{
      const text = recipe.ingredients.join(" ")+" "+recipe.description;
      return normalize(text).includes(term);
    });
    const timeFit = recipe.minutes<=maxMinutes ? 1 : Math.max(0,1-(recipe.minutes-maxMinutes)/50);
    const tasteFit = memory.prefer.length ? Math.min(1,preferenceHits.length/memory.prefer.length) : 0.5;
    const score = 0.52*retrieval + 0.28*pantryCoverage + 0.12*timeFit + 0.08*tasteFit;
    return {recipe,score,retrieval,pantryHits,pantryCoverage,preferenceHits,avoidHits,timeFit};
  }).filter(item=>passesDiet(item.recipe,diet))
    .filter(item=>item.recipe.minutes<=maxMinutes)
    .filter(item=>item.avoidHits.length===0)
    .sort((a,b)=>b.score-a.score);
}
async function runSearch(query) {
  const pantry = unique(memory.pantry);
  const semantic = await semanticScores(query);
  const ranked = scoreCandidates(query,pantry,ui.diet.value,Number(ui.time.value),semantic).slice(0,5);
  return {ranked,semantic:Boolean(semantic)};
}
function renderResults(items,semantic) {
  ui.results.innerHTML = "";
  if (!items.length) {
    ui.results.innerHTML = '<div class="empty-state"><div class="empty-plate">↻</div><strong>No exact match this time.</strong><span>Try a broader craving, more prep time, or a different eating style.</span></div>';
    return;
  }
  items.forEach(item=>{
    const recipe=item.recipe;
    const missing=recipe.ingredients.filter(ingredient=>!ingredientPresent(ingredient,memory.pantry));
    const card=document.createElement("article");
    card.className="recipe-card";
    card.innerHTML='<div class="recipe-emoji">'+escapeHTML(recipe.emoji)+'</div>'+
      '<div class="recipe-main"><div class="recipe-head"><div><h4>'+escapeHTML(recipe.title)+'</h4><div class="recipe-sub">'+escapeHTML(recipe.summary)+'</div></div><span class="recipe-score">'+Math.round(item.score*100)+' MATCH</span></div>'+
      '<div class="recipe-tags"><span>'+recipe.minutes+' MIN</span><span>'+escapeHTML(recipe.category.toUpperCase())+'</span><span>'+item.pantryHits.length+' PANTRY HITS</span><span>'+(semantic?'VECTOR MATCH':'TEXT MATCH')+'</span></div>'+
      '<div class="recipe-actions"><button data-action="details" data-id="'+escapeHTML(recipe.id)+'">View method</button><button data-action="save" data-id="'+escapeHTML(recipe.id)+'">'+(memory.saved.includes(recipe.id)?"Saved ✓":"Save recipe")+'</button><button data-action="cooked" data-id="'+escapeHTML(recipe.id)+'">I cooked this</button><button data-action="shopping" data-id="'+escapeHTML(recipe.id)+'">Missing items +</button></div></div>';
    ui.results.appendChild(card);
  });
}
function renderMemory() {
  ui.pantry.value=memory.pantry.join(", ");
  ui.avoid.value=memory.avoid.join(", ");
  ui.prefer.value=memory.prefer.join(", ");
  $("#cooked-count").textContent=String(memory.cooked.length);
  $("#saved-count").textContent=String(memory.saved.length);
  $("#memory-count").textContent=String(memory.avoid.length+memory.prefer.length);
}
function handleMemoryIntent(query) {
  const text=String(query).toLowerCase().trim();
  const avoid=text.match(/^(?:remember|note)\s+(?:that\s+)?i\s+(?:don't like|do not like|hate|avoid)\s+(.+?)[.!?]*$/);
  const prefer=text.match(/^(?:remember|note)\s+(?:that\s+)?i\s+(?:like|love|prefer)\s+(.+?)[.!?]*$/);
  if (avoid) {
    const items=parseList(avoid[1]);
    memory.avoid=unique(memory.avoid.concat(items));
    persistMemory();
    return "Got it. I'll keep "+items.join(", ")+" out of your suggestions.";
  }
  if (prefer) {
    const items=parseList(prefer[1]);
    memory.prefer=unique(memory.prefer.concat(items));
    persistMemory();
    return "Noted. I'll look for "+items.join(", ")+" in future meals.";
  }
  return null;
}
function showDetails(id) {
  const recipe=recipes.find(item=>item.id===id);
  const card=Array.from(ui.results.querySelectorAll(".recipe-card")).find(node=>node.querySelector('[data-id="'+id+'"]'));
  if (!recipe||!card) return;
  const existing=card.querySelector(".recipe-detail");
  if (existing) {existing.remove();return;}
  const detail=document.createElement("div");
  detail.className="recipe-detail";
  detail.innerHTML="<strong>Ingredients:</strong> "+escapeHTML(recipe.ingredients.join(", "))+
    "<br><strong>Method:</strong> "+escapeHTML(recipe.steps.join(" · "))+
    "<br><strong>Protein:</strong> "+recipe.protein+"g per serving (indicative recipe estimate)";
  card.appendChild(detail);
}
async function runAgent() {
  const query=ui.prompt.value.trim();
  if (!query) {showToast("Give me a craving or an ingredient to start.");return;}
  memory.pantry=parseList(ui.pantry.value);
  memory.diet=ui.diet.value;
  memory.maxMinutes=Number(ui.time.value);
  persistMemory();

  ui.search.disabled=true;
  ui.search.querySelector("span").textContent="Working through the shelf…";
  setTrace(["read_kitchen_memory"],"RUNNING");
  const memoryAction=handleMemoryIntent(query);
  if (memoryAction) {
    ui.title.textContent="Kitchen memory updated";
    ui.count.textContent="1 MEMORY ACTION";
    ui.message.querySelector("p").textContent=memoryAction;
    ui.results.innerHTML='<div class="empty-state"><div class="empty-plate">♡</div><strong>I&#39;ll remember that.</strong><span>Run a search to see the new preference in action.</span></div>';
    setTrace(["read_kitchen_memory","remember_preference","persist_local_memory"]);
    ui.search.disabled=false;
    ui.search.querySelector("span").textContent="Find my next meal";
    return;
  }

  try {
    const result=await runSearch(query);
    renderResults(result.ranked,result.semantic);
    ui.title.textContent=result.ranked.length?"Worth making tonight":"Let's try another angle";
    ui.count.textContent=result.ranked.length+" MATCHES · "+(result.semantic?"SEMANTIC":"KEYWORD");
    ui.message.querySelector("p").textContent=result.ranked.length
      ?"I found "+result.ranked.length+" options. I ranked them using query relevance, pantry coverage, available time, and your saved taste profile."
      :"Nothing passed all your constraints. Relax the time or diet filter, or add a few more ingredients.";
    setTrace(["read_kitchen_memory",result.semantic?"embed_query":"keyword_retrieval","search_recipe_index","apply_diet_and_time_filters","rank_candidates","return_top_5"]);
  } catch(error) {
    console.error(error);
    showToast("Search hit a problem. Try again.");
    setTrace(["search_error"],"ERROR");
  } finally {
    ui.search.disabled=false;
    ui.search.querySelector("span").textContent="Find my next meal";
  }
}

ui.results.addEventListener("click",event=>{
  const button=event.target.closest("button[data-action]");
  if (!button) return;
  const id=button.dataset.id;
  const action=button.dataset.action;
  const recipe=recipes.find(item=>item.id===id);
  if (!recipe) return;
  if (action==="details") showDetails(id);
  if (action==="save") {
    memory.saved=memory.saved.includes(id)?memory.saved.filter(value=>value!==id):memory.saved.concat(id);
    persistMemory();
    button.textContent=memory.saved.includes(id)?"Saved ✓":"Save recipe";
    setTrace(["inspect_recipe","update_saved_recipes","persist_local_memory"]);
  }
  if (action==="cooked") {
    memory.cooked=memory.cooked.filter(value=>value!==id).concat(id);
    memory.prefer=unique(memory.prefer.concat(recipe.flavours.slice(0,1)));
    persistMemory();
    showToast("Cook logged. Your kitchen memory has been updated.");
    setTrace(["record_cooking_event","update_taste_profile","persist_local_memory"]);
  }
  if (action==="shopping") {
    const missing=recipe.ingredients.filter(ingredient=>!ingredientPresent(ingredient,memory.pantry));
    showToast(missing.length?"Shopping list: "+missing.join(", "):"You already have everything for this recipe.");
    setTrace(["inspect_recipe","compare_pantry","build_shopping_list"]);
  }
});
$("#save-memory").addEventListener("click",()=>{
  memory.avoid=parseList(ui.avoid.value);
  memory.prefer=parseList(ui.prefer.value);
  memory.pantry=parseList(ui.pantry.value);
  persistMemory();
  setTrace(["read_preference_editor","save_preference","persist_local_memory"]);
  showToast("Kitchen memory saved.");
});
$("#reset-memory").addEventListener("click",()=>{
  localStorage.removeItem(MEMORY_KEY);
  memory=loadMemory();
  renderMemory();
  setTrace(["clear_local_memory"]);
  showToast("Browser memory reset.");
});
ui.search.addEventListener("click",runAgent);
ui.prompt.addEventListener("keydown",event=>{
  if (event.key==="Enter"&&(event.ctrlKey||event.metaKey)) runAgent();
});
ui.time.addEventListener("input",()=>{ui.timeValue.textContent=ui.time.value+" min";});
document.querySelectorAll("[data-prompt]").forEach(button=>button.addEventListener("click",()=>{
  ui.prompt.value=button.dataset.prompt;
  ui.prompt.focus();
}));
ui.engine.addEventListener("click",enableSemanticSearch);

async function init() {
  try {
    const response=await fetch("./data/recipes.json");
    if (!response.ok) throw new Error("Recipe library did not load.");
    recipes=await response.json();
    renderMemory();
    ui.time.value=memory.maxMinutes||35;
    ui.timeValue.textContent=ui.time.value+" min";
    ui.diet.value=memory.diet||"any";
    ui.engineLabel.textContent="Keyword engine ready · enable semantic search";
    ui.message.querySelector("p").textContent="The recipe shelf is loaded. Enable MiniLM semantic search from the status at the top, or search now with the keyword engine.";
  } catch(error) {
    console.error(error);
    ui.title.textContent="Couldn't load the recipe shelf";
    ui.message.querySelector("p").textContent="Open this project through GitHub Pages or a local web server so the recipe data can be loaded.";
  }
}
init();
"""Stage 'narrate': turn each person's SHAP explanation into a plain-language note.

Prediction -> Explanation (SHAP) -> Action (this stage). The LLM never sees raw
data and never computes anything: it receives the model's risk, the predicted
cost and the signed SHAP factors already converted to percentage points, and is
asked to rewrite them for a care manager. Every note is then checked against the
SHAP facts it was given (fidelity), because LLMs are known to flip the sign of
SHAP values and invent numbers (Lee et al., 2025).

Providers
---------
Local (free, no key, nothing leaves the computer):
  ollama    : Ollama server, http://localhost:11434/v1
  lmstudio  : LM Studio local server, http://localhost:1234/v1
  llamacpp  : llama.cpp `llama-server`, http://localhost:8080/v1
  vllm      : vLLM OpenAI server (Linux + NVIDIA GPU), http://localhost:8000/v1
Hosted:
  anthropic : Claude Messages API, key in ANTHROPIC_API_KEY
  openai    : any OpenAI-compatible endpoint (OpenAI, Gemini API, Groq, Together ...),
              key in LLM_API_KEY or OPENAI_API_KEY, URL in --llm-base-url / LLM_BASE_URL
Other:
  template  : no LLM; deterministic sentences from the same facts (offline fallback)
  auto      : ANTHROPIC_API_KEY -> anthropic; LLM_API_KEY/OPENAI_API_KEY -> openai;
              a running Ollama server -> ollama; otherwise template (with a warning)

Local servers get a JSON schema through `response_format`, so even small models
return valid JSON. If a server rejects an optional field, it is dropped and the
request is repeated. Several models can be run in one go (`--llm-models a,b,c`):
each gets its own folder in outputs/llm_runs/, a comparison table is written,
and the best model's notes become the dashboard's notes.

Environment variables: LLM_TIMEOUT (seconds per request, default 600),
LLM_DELAY_SECONDS (pause between calls), LLM_MODEL, LLM_BASE_URL, LLM_API_KEY.
Responses are cached in artifacts/llm_cache.jsonl, so a rerun is free.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RunConfig
from .explain import person_ids
from .utils import log, save_table

LOCAL_URLS = {"ollama": "http://localhost:11434/v1", "lmstudio": "http://localhost:1234/v1",
              "llamacpp": "http://localhost:8080/v1", "vllm": "http://localhost:8000/v1"}
LOCAL_PROVIDERS = tuple(LOCAL_URLS)
DEFAULT_URLS = {"openai": "https://api.openai.com/v1", **LOCAL_URLS}
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini", "ollama": "qwen3.5:9b"}
PROVIDERS = ("auto", "anthropic", "openai", *LOCAL_PROVIDERS, "template", "none")

NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "factors_mentioned": {"type": "array", "items": {
            "type": "object",
            "properties": {"feature": {"type": "string"},
                           "direction": {"type": "string", "enum": ["raises", "lowers"]}},
            "required": ["feature", "direction"]}},
        "review_focus": {"type": "string"},
        "stated_risk_percent": {"type": "number"},
    },
    "required": ["summary", "factors_mentioned", "review_focus", "stated_risk_percent"],
}
N_RAISE, N_LOWER = 4, 2

SYSTEM_PROMPT = """You help a care-management team read the output of a hospitalization risk model.
You write for a non-clinical program manager. You are given facts produced by the model and by SHAP.

Rules:
1. Use only the facts given. Do not add diagnoses, numbers, causes or history that are not listed.
2. Keep every factor's direction exactly as given: a factor marked RAISES increased this person's
   predicted risk; a factor marked LOWERS decreased it. Never reverse a direction.
3. These are statistical associations inside the model, not causes. Do not say a factor causes
   hospitalization, and do not say the person will or will not be hospitalized.
4. Do not give medical or treatment advice. The review focus may only point to areas a care manager
   could look at (for example recent hospital or emergency use, or chronic conditions listed).
5. Round the predicted risk to one decimal place, exactly as given.

Steps: (a) state the predicted risk and how it compares with the average reference risk;
(b) name the main factors that raised it and any that lowered it, in plain words;
(c) give one sentence on what a care manager could review first.

Answer with JSON only, no other text:
{"summary": "<70-120 words, plain language>",
 "factors_mentioned": [{"feature": "<exact factor name as given>", "direction": "raises" | "lowers"}],
 "review_focus": "<one sentence>",
 "stated_risk_percent": <number>}"""

# Causal or certain claims. "not causes" / "not a cause" are the required disclaimer, so they pass.
CAUSAL = re.compile(r"(?<!not )(?<!not a )(?<!no )\b(caus(e|es|ed|ing)|will be hospitali[sz]ed|"
                    r"will not be hospitali[sz]ed|guarantee[sd]?)\b", re.I)


# ----------------------------------------------------------------------------
# Facts per person
# ----------------------------------------------------------------------------
def _select_people(cfg: RunConfig, risk: pd.Series) -> list:
    choice = str(cfg.llm_people).lower()
    order = risk.sort_values(ascending=False, kind="stable").index.tolist()
    if choice == "all":
        return order
    if choice.isdigit():
        return order[:int(choice)]
    fraction = {"top5": .05, "top10": .10, "top20": .20}.get(choice)
    if fraction is None:
        raise ValueError("llm_people must be top5, top10, top20, all or an integer")
    return order[:int(np.ceil(len(order) * fraction))]


def build_facts(cfg: RunConfig, state: dict, splits: dict) -> list[dict]:
    local_path = cfg.dashboard / "shap_local_risk.csv"
    reasons_path = cfg.dashboard / "shap_reasons_risk.csv"
    if not local_path.exists():
        raise FileNotFoundError("SHAP outputs not found: run the 'explain' stage before 'narrate'.")
    local = pd.read_csv(local_path)
    reasons = pd.read_csv(reasons_path).set_index("person_id")

    test_idx = splits["indices"]["test"]
    ids_test = person_ids(test_idx)
    risk_test = pd.Series(state["risk_all"][test_idx], index=ids_test)
    rank = risk_test.rank(ascending=False, method="first").astype(int)
    cost = pd.Series(state["cost_all"]["RMSE-selected"][test_idx], index=ids_test)
    explained = set(reasons.index)
    chosen = [p for p in _select_people(cfg, risk_test) if p in explained]

    grouped = {pid: g for pid, g in local[local.person_id.isin(chosen)].groupby("person_id")}
    facts = []
    for pid in chosen:
        g = grouped[pid]
        up = g[g.shap_value > 0].nlargest(N_RAISE, "shap_value")
        down = g[g.shap_value < 0].nsmallest(N_LOWER, "shap_value")
        facts.append({
            "person_id": pid,
            "risk_percent": round(float(risk_test[pid]) * 100, 1),
            "reference_percent": round(float(reasons.loc[pid, "base_value"]) * 100, 1),
            "rank": int(rank[pid]), "of": len(risk_test),
            "predicted_cost": float(cost[pid]),
            "raises": [{"feature": r.display_name, "value": str(r.display_value),
                        "pp": round(float(r.shap_value) * 100, 1)} for r in up.itertuples()],
            "lowers": [{"feature": r.display_name, "value": str(r.display_value),
                        "pp": round(float(r.shap_value) * 100, 1)} for r in down.itertuples()],
        })
    return facts


def user_prompt(f: dict) -> str:
    lines = [f"Predicted probability of a hospital stay next year: {f['risk_percent']:.1f}%",
             f"Average reference risk (training background): {f['reference_percent']:.1f}%",
             f"Rank: {f['rank']} of {f['of']} people in the review pool (1 = highest risk)",
             f"Separate cost model, predicted next-year healthcare spending: ${f['predicted_cost']:,.0f}",
             "", "Factors (name = this person's value: contribution in percentage points):"]
    for x in f["raises"]:
        lines.append(f"RAISES  {x['feature']} = {x['value']}: {x['pp']:+.1f} pp")
    for x in f["lowers"]:
        lines.append(f"LOWERS  {x['feature']} = {x['value']}: {x['pp']:+.1f} pp")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Template fallback (no LLM)
# ----------------------------------------------------------------------------
def template_note(f: dict) -> dict:
    def item(x):
        return f"{x['feature'].lower()} ({x['value']}, {x['pp']:+.1f} points)"
    comp = "above" if f["risk_percent"] > f["reference_percent"] else "at or below"
    text = (f"The model puts this person's chance of a hospital stay next year at {f['risk_percent']:.1f}%, "
            f"{comp} the average reference of {f['reference_percent']:.1f}% (rank {f['rank']} of {f['of']}).")
    if f["raises"]:
        text += " The score was pushed up mainly by " + ", ".join(item(x) for x in f["raises"][:3]) + "."
    if f["lowers"]:
        text += " It was pulled down by " + ", ".join(item(x) for x in f["lowers"]) + "."
    text += " These are patterns the model learned, not causes."
    focus = (f"Review {f['raises'][0]['feature'].lower()} first." if f["raises"]
             else "No single factor stands out; review the overall record.")
    mentioned = [{"feature": x["feature"], "direction": "raises"} for x in f["raises"][:3]] + \
                [{"feature": x["feature"], "direction": "lowers"} for x in f["lowers"]]
    return {"summary": text, "factors_mentioned": mentioned, "review_focus": focus,
            "stated_risk_percent": f["risk_percent"]}


# ----------------------------------------------------------------------------
# Providers
# ----------------------------------------------------------------------------
class LLMError(RuntimeError):
    pass


def _http(url: str, headers: dict | None = None, body: dict | None = None, timeout: float = 600,
          retries: int = 4):
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(retries):
        request = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                         headers={"content-type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:400].decode("utf-8", "replace")
            if exc.code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            err = LLMError(f"HTTP {exc.code} from {url}: {detail}")
            err.status = exc.code
            raise err from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt < retries - 1 and body is not None:
                time.sleep(2 ** attempt)
                continue
            reason = getattr(exc, "reason", exc)
            err = LLMError(f"Cannot reach {url}: {reason}")
            err.status = None
            raise err from exc
    raise LLMError("unreachable")


def list_server_models(base_url: str, timeout: float = 3) -> list[str] | None:
    """Model ids served by an OpenAI-compatible server, or None if it is not running."""
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    headers = {"authorization": f"Bearer {key}"} if key else {}
    try:
        out = _http(base_url.rstrip("/") + "/models", headers, None, timeout=timeout, retries=1)
    except LLMError:
        return None
    return [m.get("id") for m in out.get("data", []) if m.get("id")]


def _ollama_name_matches(wanted: str, served: list[str]) -> bool:
    wanted = wanted if ":" in wanted else wanted + ":latest"
    return wanted in {m if ":" in m else m + ":latest" for m in served}


def resolve_provider(cfg: RunConfig) -> tuple[str, str | None]:
    provider = cfg.llm_provider.lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider {provider!r}; choose from {PROVIDERS}")
    if provider == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        elif list_server_models(cfg.llm_base_url or LOCAL_URLS["ollama"]) is not None:
            provider = "ollama"
            log("Found a running Ollama server: using local models.")
        else:
            provider = "template"
            log("WARNING: no API key and no local Ollama server found. Writing TEMPLATE notes (no LLM). "
                "Start Ollama or pass --llm-provider to get real LLM notes.")
    base_url = cfg.llm_base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_URLS.get(provider)
    return provider, base_url


def resolve_models(cfg: RunConfig, provider: str, base_url: str | None) -> list[str]:
    if provider in ("template", "none"):
        return [provider]
    wanted = [m.strip() for m in (cfg.llm_models or "").split(",") if m.strip()]
    if not wanted:
        single = cfg.llm_model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider)
        wanted = [single] if single else []
    if provider in LOCAL_PROVIDERS:
        served = list_server_models(base_url)
        if served is None:
            raise LLMError(f"No {provider} server is answering at {base_url}. Start it first "
                           f"(see README, 'LLM notes with local models'), or check --llm-base-url.")
        if not wanted:
            if not served:
                raise LLMError(f"The {provider} server at {base_url} has no model loaded.")
            wanted = [served[0]]
            log(f"No --llm-model given; using the model the server reports first: {wanted[0]}")
        if provider == "ollama":
            missing = [m for m in wanted if not _ollama_name_matches(m, served)]
            if missing:
                raise LLMError("Not downloaded in Ollama: " + ", ".join(missing) +
                               ". Run: " + " && ".join(f"ollama pull {m}" for m in missing))
    if not wanted:
        raise LLMError(f"Pass --llm-model for provider {provider}.")
    return wanted


THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def call_llm(provider, model, base_url, system, messages, temperature, extras_state: dict) -> str:
    """One chat request. extras_state remembers optional fields a server rejected."""
    timeout = float(os.environ.get("LLM_TIMEOUT", 600))
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("Set ANTHROPIC_API_KEY to use --llm-provider anthropic.")
        out = _http("https://api.anthropic.com/v1/messages",
                    {"x-api-key": key, "anthropic-version": "2023-06-01"},
                    {"model": model, "max_tokens": 700, "temperature": temperature,
                     "system": system, "messages": messages}, timeout)
        return "".join(block.get("text", "") for block in out.get("content", []))

    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    if provider == "openai" and not key:
        raise LLMError("Set LLM_API_KEY (or OPENAI_API_KEY) to use --llm-provider openai.")
    headers = {"authorization": f"Bearer {key or 'local'}"}
    body = {"model": model, "temperature": temperature, "max_tokens": 900,
            "messages": [{"role": "system", "content": system}] + messages}
    # Optional fields, tried in this order and dropped one by one if the server refuses them.
    optional = []
    if provider in LOCAL_PROVIDERS:
        optional = [("response_format", {"type": "json_schema", "json_schema": {
                        "name": "care_note", "schema": NOTE_SCHEMA, "strict": True}}),
                    ("seed", 606)]
        if provider == "ollama" and extras_state.get("no_think", True):
            optional.append(("reasoning_effort", "none"))   # turn thinking off where the model allows
    rejected = extras_state.setdefault("rejected", set())
    while True:
        request = dict(body, **{k: v for k, v in optional if k not in rejected})
        try:
            out = _http(base_url.rstrip("/") + "/chat/completions", headers, request, timeout)
            break
        except LLMError as exc:
            remaining = [k for k, _ in optional if k not in rejected]
            if getattr(exc, "status", None) in (400, 422) and remaining:
                named = [k for k in remaining if k in str(exc)]
                dropped = named[0] if named else remaining[-1]
                rejected.add(dropped)
                log(f"  server refused '{dropped}' for {model}; retrying without it")
                continue
            raise
    message = out["choices"][0]["message"]
    return THINK.sub("", message.get("content") or "").strip()


class Cache:
    def __init__(self, path):
        self.path = path
        self.data = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.data[row["key"]] = row["text"]

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def get(self, key):
        return self.data.get(key)

    def put(self, key, text):
        self.data[key] = text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"key": key, "text": text}) + "\n")


def parse_json(text: str):
    text = THINK.sub("", text or "")
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ----------------------------------------------------------------------------
# Fidelity checks
# ----------------------------------------------------------------------------
# Plain-language words a note may use for each factor. The first check (factors_mentioned) only
# looks at the JSON list the model returned; this one looks at the sentences a person will read.
FACTOR_TERMS = {
    "Age at year-1 end": r"\bage\b|\baged\b|years? old|year-old|\bolder\b|elderly|senior",
    "Year-1 family size": r"family size|household size|\bfamily\b|household|lives? (alone|with)",
    "Prior-year total expenditure": r"expenditures?\b|\bspending\b|\bspent\b|\bcosts?\b|\bexpenses?\b|\bcharges\b",
    "Prior-year hospital discharges": r"discharge|hospitali[sz]ations|hospital stays|inpatient|admission|"
                                      r"(prior|previous|past|recent|earlier)\w*[ -](year[ -])?hospital|hospital use",
    "Prior-year emergency visits": r"emergency|\bER\b|\bED\b|urgent",
    "Prior-year prescriptions incl. refills": r"prescription|medication|refill|\brx\b|drug",
    "Prior-year office-based visits": r"office[- ]based|office visit|doctor|physician|primary care|clinic",
    "Prior-year outpatient visits": r"outpatient",
    "Prior-year dental visits": r"dental|dentist",
    "Sex": r"\bsex\b|\bmale\b|\bfemale\b|\bman\b|\bwoman\b|gender",
    "Census region": r"region|midwest|northeast|south\b|west\b|geograph",
    "Family income vs poverty line": r"income|poverty|\bpoor\b|low-income|financial",
    "Insurance coverage": r"insurance|coverage|medicare|medicaid|insured|public",
    "Marital status": r"marital|married|widow|divorced|separated|single|never married",
    "Perceived physical health": r"physical health|perceived health|self[- ](reported|rated)|health (status|is|as)|"
                                 r"(fair|poor|good|excellent) (physical )?health|general health",
    "Perceived mental health": r"mental health|emotional|mood",
    "Needs help with daily activities (ADL)": r"daily (living|activit)|\bADL\b|help with|needs help",
    "Needs help with instrumental activities (IADL)": r"instrumental|\bIADL\b|household tasks|chores|help with|needs help",
    "High blood pressure": r"blood pressure|hypertension",
    "Coronary heart disease": r"coronary|heart disease|\bCHD\b|\bheart\b",
    "Angina": r"angina|chest pain",
    "Heart attack": r"heart attack|myocardial",
    "Other heart disease": r"\bheart\b|cardiac|cardio",
    "Stroke": r"stroke",
    "Emphysema": r"emphysema|\blung\b|COPD|respiratory",
    "High cholesterol": r"cholesterol",
    "Cancer": r"cancer|oncolog|malignan|tumou?r",
    "Diabetes": r"diabet",
    "Asthma": r"asthma",
    "Arthritis": r"arthritis",
}
# The outcome itself ("hospital stay next year") is not the factor "prior-year hospital discharges".
OUTCOME_PHRASES = re.compile(r"(risk|chance|probability|likelihood)\s+of\s+(a\s+)?(hospital stay|hospitali[sz]ation|"
                             r"being hospitali[sz]ed)|(hospital stay|hospitali[sz]ation|hospitali[sz]ed)\s+"
                             r"(in the\s+)?next year|next year'?s? hospital", re.I)
_TERMS = {k: re.compile(v, re.I) for k, v in FACTOR_TERMS.items()}


def text_gaps(note: dict | None, raises: list[dict], n: int = 3) -> list[str]:
    """Names of the first n RAISES factors that the note's sentences never mention (keyword match)."""
    note = note or {}
    text = f"{note.get('summary', '')} {note.get('review_focus', '')}"
    # Every note restates the cost model's prediction ("predicted next-year healthcare spending is $38,737").
    # That sentence is not the factor "prior-year total expenditure", so it must not count as naming it.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    text = " ".join(x for x in sentences if not (re.search(r"predicted[^.]*(spending|cost)", x, re.I)
                                                 and not re.search(r"prior|past|previous|last year|recent", x, re.I)))
    text = OUTCOME_PHRASES.sub(" ", text)
    missing = []
    for x in raises[:n]:
        pattern = _TERMS.get(x["feature"])
        if pattern is None:
            words = [w for w in re.findall(r"[A-Za-z]{4,}", x["feature"]) if w.lower() not in ("prior", "year")]
            pattern = re.compile("|".join(words) or re.escape(x["feature"]), re.I)
        if not pattern.search(text):
            missing.append(x["feature"])
    return missing


FACT_LINE = re.compile(r"^(RAISES|LOWERS)\s+(.*?) = (.*): ([+-]?\d+(?:\.\d+)?) pp\s*$", re.M)


def facts_from_prompt(prompt: str) -> dict:
    """Rebuild the facts dict from a saved 'facts_given' prompt (to re-run the checks on saved notes offline)."""
    risk = re.search(r"hospital stay next year:\s*([\d.]+)%", prompt or "")
    rows = [(m.group(1), {"feature": m.group(2), "value": m.group(3), "pp": float(m.group(4))})
            for m in FACT_LINE.finditer(prompt or "")]
    return {"risk_percent": float(risk.group(1)) if risk else float("nan"),
            "raises": [x for k, x in rows if k == "RAISES"], "lowers": [x for k, x in rows if k == "LOWERS"]}


def _clean_name(name) -> str:
    """'Age at year-1 end = 85' -> 'age at year-1 end'. Small models often attach the value to the name."""
    return re.sub(r"\s*[=:(].*$", "", str(name)).strip().lower()


def check(note: dict | None, f: dict) -> dict:
    if not isinstance(note, dict) or not isinstance(note.get("summary"), str):
        return {"json_valid": False, "risk_number_correct": False, "unknown_factors": None,
                "polarity_errors": None, "name_format_slips": None, "top3_raising_covered": False,
                "text_names_top3": False, "causal_language": None, "passed_core": False, "passed_all": False,
                "problems": "response was not the requested JSON"}
    given = {x["feature"].lower(): "raises" for x in f["raises"]}
    given.update({x["feature"].lower(): "lowers" for x in f["lowers"]})
    mentioned = [m for m in note.get("factors_mentioned") or [] if isinstance(m, dict)]
    clean = [(_clean_name(m.get("feature", "")), m) for m in mentioned]
    slips = sum(1 for c, m in clean if c in given and str(m.get("feature", "")).strip().lower() != c)
    unknown = [m.get("feature") for c, m in clean if c not in given]
    flipped = [m.get("feature") for c, m in clean if c in given
               and str(m.get("direction", "")).lower() != given[c]]
    names = {c for c, _ in clean}
    covered = all(x["feature"].lower() in names for x in f["raises"][:3])
    try:
        stated = float(note.get("stated_risk_percent"))
        risk_ok = abs(stated - f["risk_percent"]) <= 0.05
    except (TypeError, ValueError):
        risk_ok = False
    risk_ok = risk_ok and f"{f['risk_percent']:.1f}" in note["summary"]
    causal = bool(CAUSAL.search(note["summary"] + " " + str(note.get("review_focus", ""))))
    problems = []
    if not risk_ok:
        problems.append(f"the risk must be stated as {f['risk_percent']:.1f}% in the summary and stated_risk_percent")
    if unknown:
        problems.append("these factors were not in the facts: " + ", ".join(map(str, unknown)))
    if flipped:
        problems.append("these directions are reversed: " + ", ".join(map(str, flipped)))
    if not covered:
        problems.append("mention every one of the first three RAISES factors")
    if causal:
        problems.append("remove causal or certain language")
    core_ok = not problems
    gaps = text_gaps(note, f["raises"])
    if gaps:
        problems.append("name these factors in plain words in the summary itself: " + ", ".join(gaps))
    return {"json_valid": True, "risk_number_correct": risk_ok, "unknown_factors": len(unknown),
            "polarity_errors": len(flipped), "name_format_slips": slips,
            "top3_raising_covered": covered, "text_names_top3": not gaps,
            "causal_language": causal, "passed_core": core_ok, "passed_all": core_ok and not gaps,
            "problems": "; ".join(problems)}


# ----------------------------------------------------------------------------
# Stage entry
# ----------------------------------------------------------------------------
def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower() or "model"


def summarise(table: pd.DataFrame) -> dict:
    timed = table.seconds[table.seconds > 0]
    return {"provider": table.provider.iloc[0], "model": table.model.iloc[0], "narratives": len(table),
            "passed_all_rate": table.passed_all.mean(),
            "passed_core_rate": table.passed_core.mean(),
            "text_names_top3_rate": table.text_names_top3.mean(),
            "json_valid_rate": table.json_valid.mean(),
            "risk_number_correct_rate": table.risk_number_correct.mean(),
            "notes_with_polarity_error": int((table.polarity_errors.fillna(0) > 0).sum()),
            "notes_with_unknown_factor": int((table.unknown_factors.fillna(0) > 0).sum()),
            "notes_with_name_format_slip": int((table.name_format_slips.fillna(0) > 0).sum()),
            "top3_coverage_rate": table.top3_raising_covered.mean(),
            "causal_language_notes": int(table.causal_language.fillna(False).astype(bool).sum()),
            "first_try_pass_rate": 1 - table.retried.mean(),
            "retried": int(table.retried.sum()),
            "median_seconds_per_note": float(timed.median()) if len(timed) else 0.0,
            "mean_words": float(table.narrative.fillna("").str.split().str.len().mean())}


CHECKS_EXPLAINED = [
    ("1. Valid JSON", "Did the model answer in the requested structured format?",
     "The reply cannot be read as JSON.",
     "The dashboard and the later checks need a predictable structure."),
    ("2. Risk number correct", "Does the note state the model's predicted risk exactly (one decimal)?",
     "The risk in the summary or in stated_risk_percent differs from the model's number.",
     "A care manager must see the same number the model produced."),
    ("3. No invented factors", "Does every factor the note lists appear, by exact name, in the facts we gave it?",
     "The note lists a factor name that is not in the facts. A correct name with ' = value' attached (for example "
     "'Age at year-1 end = 85') is accepted and counted separately as a format slip.",
     "The note may only rephrase SHAP results, never add new reasons."),
    ("4. Direction correct", "Does every listed factor keep its RAISES / LOWERS direction?",
     "A factor that raised risk is described as lowering it, or the reverse.",
     "Flipped signs are a known LLM failure with SHAP values."),
    ("5. Top-3 raising factors listed", "Does the factors_mentioned list include the three biggest RAISES factors?",
     "One of the three is missing from the list.",
     "The main drivers of the score should not be dropped."),
    ("6. No causal or certain wording", "Does the note avoid saying a factor 'causes' hospitalization, or that "
     "the person 'will' or 'will not' be hospitalized?",
     "Words such as cause, causes, caused, will be hospitalized, guarantee appear.",
     "SHAP describes the model, not cause and effect."),
    ("7. Top-3 raising factors named in the text", "Do the sentences themselves (summary and review focus) "
     "mention the three biggest RAISES factors in plain words? (keyword match, approximate)",
     "A factor is in the JSON list (check 5) but the readable text never mentions it.",
     "People read the text, not the JSON."),
    ("Passed all checks", "Did the note satisfy checks 1 to 7 (after at most one corrective retry)?",
     "Any of checks 1 to 7 failed.",
     "These checks show a note is consistent with the SHAP facts. They do not show it is clinically useful; "
     "that needs human review."),
    ("Passed on the first try", "Did the note pass without the corrective retry?",
     "The first answer failed and the model was asked to fix it once.",
     "Shows how much the checks had to repair."),
]


def checks_glossary() -> pd.DataFrame:
    return pd.DataFrame(CHECKS_EXPLAINED, columns=["Check", "What it asks", "Counts as a failure when",
                                                   "Why it matters"])


def readable_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    """Same numbers as llm_model_comparison.csv, with plain column names and 'x of N (y%)' cells."""
    def frac(count, n):
        return f"{int(round(count))} of {int(n)} ({100 * count / n:.0f}%)"

    rows = []
    for r in comparison.itertuples(index=False):
        n = int(r.narratives)
        rate = lambda name: getattr(r, name) * n
        row = {"Rank": int(r.rank), "LLM": r.model, "People tested (one note each)": n}
        row["Passed all 7 checks"] = frac(rate("passed_all_rate"), n)
        row.update({
            "Names the top-3 raising factors in its sentences (check 7)": frac(rate("text_names_top3_rate"), n),
            "Passed on the first try (no retry)": frac(rate("first_try_pass_rate"), n),
            "Needed one corrective retry": int(r.retried),
            "Risk number correct": frac(rate("risk_number_correct_rate"), n),
            "Notes with a reversed direction": int(r.notes_with_polarity_error),
            "Notes naming a factor that was not in the facts": int(r.notes_with_unknown_factor),
            "Notes with an ' = value' attached to a correct factor name (format slip, not a failure)":
                int(getattr(r, "notes_with_name_format_slip", 0)),
            "Notes missing a top-3 raising factor in the JSON list": int(round(n - rate("top3_coverage_rate"))),
            "Notes with causal or certain wording": int(r.causal_language_notes),
            "Median seconds per note": (round(float(r.median_seconds_per_note), 1)
                                        if r.median_seconds_per_note > 0 else "not timed (answers came from the cache)"),
            "Used for the dashboard notes": "Yes" if getattr(r, "used_in_dashboard", False) else "No"})
        rows.append(row)
    return pd.DataFrame(rows)


def narrate_one_model(cfg, provider, model, base_url, facts, cache) -> pd.DataFrame:
    extras_state: dict = {}
    delay = float(os.environ.get("LLM_DELAY_SECONDS", 0))

    def ask(messages, *tag):
        key = Cache.key(provider, model, SYSTEM_PROMPT, messages[0]["content"], cfg.llm_temperature, *tag)
        cached = cache.get(key)
        if cached is not None:
            return cached, 0.0
        time.sleep(delay)
        began = time.time()
        text = call_llm(provider, model, base_url, SYSTEM_PROMPT, messages, cfg.llm_temperature, extras_state)
        cache.put(key, text)
        return text, time.time() - began

    rows = []
    for i, f in enumerate(facts, start=1):
        prompt = user_prompt(f)
        retried, seconds = False, 0.0
        if provider == "template":
            note = template_note(f)
        else:
            messages = [{"role": "user", "content": prompt}]
            raw, seconds = ask(messages)
            note = parse_json(raw)
            result = check(note, f)
            if not result["passed_all"]:          # one corrective retry
                retried = True
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": "Fix these problems and answer with JSON only: "
                              + result["problems"]}]
                raw2, extra = ask(messages, "retry")
                seconds += extra
                note2 = parse_json(raw2)
                if check(note2, f)["passed_all"] or note is None:
                    note = note2
        if i == 1 or i % 10 == 0 or i == len(facts):
            log(f"  [{model}] note {i} / {len(facts)}" + (f" ({seconds:.1f}s)" if seconds else ""))
        result = check(note, f)
        rows.append({"person_id": f["person_id"], "rank": f["rank"], "risk_percent": f["risk_percent"],
                     "provider": provider, "model": model,
                     "narrative": (note or {}).get("summary", ""),
                     "review_focus": (note or {}).get("review_focus", ""),
                     "stated_risk_percent": (note or {}).get("stated_risk_percent"),
                     "factors_mentioned": json.dumps((note or {}).get("factors_mentioned", [])),
                     "facts_given": prompt, "retried": retried, "seconds": round(seconds, 2), **result})
    return pd.DataFrame(rows)


def run_narratives(cfg: RunConfig, splits: dict, state: dict) -> pd.DataFrame | None:
    provider, base_url = resolve_provider(cfg)
    if provider == "none":
        log("LLM narratives skipped (--llm-provider none).")
        return None
    models = resolve_models(cfg, provider, base_url)
    facts = build_facts(cfg, state, splits)
    log(f"Narratives: {len(facts)} people x {len(models)} model(s) | provider: {provider} | "
        f"models: {', '.join(models)}" + (f" | {base_url}" if base_url and provider != "template" else ""))
    (cfg.tables / "llm_prompt_system.txt").write_text(SYSTEM_PROMPT)
    if facts:
        (cfg.tables / "llm_prompt_example_user.txt").write_text(user_prompt(facts[0]))
    cache = Cache(cfg.artifact_dir / "llm_cache.jsonl")
    runs_dir = cfg.out_dir / "llm_runs"

    tables, summaries = {}, []
    for model in models:
        try:
            table = narrate_one_model(cfg, provider, model, base_url, facts, cache)
        except LLMError as exc:
            log(f"WARNING: {model} failed and is skipped: {exc}")
            continue
        tables[model] = table
        summary = summarise(table)
        summaries.append(summary)
        folder = runs_dir / slug(f"{provider}-{model}")
        save_table(table, folder / "llm_narratives_risk.csv")
        save_table(pd.DataFrame([summary]), folder / "llm_fidelity_summary.csv")
        log(f"{model}: passed {summary['passed_all_rate']:.1%} | polarity errors "
            f"{summary['notes_with_polarity_error']} | median {summary['median_seconds_per_note']:.1f}s/note")
    if not tables:
        raise LLMError("No model produced notes. See the warnings above.")

    comparison = pd.DataFrame(summaries)
    comparison = comparison.sort_values(
        ["passed_all_rate", "notes_with_polarity_error", "first_try_pass_rate", "top3_coverage_rate",
         "median_seconds_per_note"], ascending=[False, True, False, False, True]).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    active = cfg.llm_active or comparison.model.iloc[0]
    if active not in tables:
        raise LLMError(f"--llm-active {active!r} was not among the models that ran: {list(tables)}")
    comparison["used_in_dashboard"] = comparison.model.eq(active)
    save_table(comparison, cfg.tables / "llm_model_comparison.csv")
    save_table(readable_comparison(comparison), cfg.tables / "llm_model_comparison_readable.csv")
    save_table(checks_glossary(), cfg.tables / "llm_checks_explained.csv")
    save_table(comparison[comparison.used_in_dashboard].drop(columns=["rank", "used_in_dashboard"]),
               cfg.tables / "llm_fidelity_summary.csv")
    save_table(tables[active], cfg.dashboard / "llm_narratives_risk.csv")
    save_table(pd.concat(tables.values(), ignore_index=True), cfg.dashboard / "llm_narratives_all_models.csv")
    log("LLM model comparison:\n" + comparison.to_string(index=False))
    log(f"Dashboard notes come from: {active}")
    return tables[active]


def check_llm_setup(cfg: RunConfig) -> None:
    """--llm-check: confirm the server is up, the models exist and one request returns valid JSON."""
    provider, base_url = resolve_provider(cfg)
    print(f"Provider: {provider} | URL: {base_url}")
    if provider in ("template", "none"):
        print("Nothing to check for this provider.")
        return
    if provider in LOCAL_PROVIDERS or provider == "openai":
        served = list_server_models(base_url)
        print("Models on the server:", served if served is not None else "server not reachable")
    models = resolve_models(cfg, provider, base_url)
    fake = {"risk_percent": 31.4, "reference_percent": 9.2, "rank": 3, "of": 2694, "predicted_cost": 18250.0,
            "raises": [{"feature": "Prior-year hospital discharges", "value": "2", "pp": 9.8},
                       {"feature": "Age at year-1 end", "value": "78", "pp": 6.1},
                       {"feature": "Perceived physical health", "value": "Poor", "pp": 4.0}],
            "lowers": [{"feature": "Prior-year dental visits", "value": "3", "pp": -1.2}]}
    for model in models:
        began = time.time()
        raw = call_llm(provider, model, base_url, SYSTEM_PROMPT,
                       [{"role": "user", "content": user_prompt(fake)}], cfg.llm_temperature, {})
        result = check(parse_json(raw), fake)
        print(f"\n=== {model} ({time.time() - began:.1f}s) passed checks: {result['passed_all']}")
        print(raw[:800])
        if not result["passed_all"]:
            print("Problems:", result["problems"])

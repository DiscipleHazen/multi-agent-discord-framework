import os
import re
import math
import zlib
import json
import time
import copy
from datetime import datetime, timezone
from collections import Counter

import config
from config import (
    STOPWORDS,
    CORE_IDENTITY_FACT_REGEX,
    LOW_INFORMATION_RETRIEVAL_WORDS,
)
from core_system import (
    post_with_backoff,
    update_json_file,
    load_json_file,
    is_model_circuit_open,
    rank_models_by_ewma_latency,
    record_model_outcome,
)

# ==============================================================================
# PHASE 1 CONSTANTS & SAFE CONFIG FALLBACKS
# ==============================================================================
REUNION_ABSENCE_SECONDS = getattr(config, "REUNION_ABSENCE_SECONDS", 172800.0)  # 48 hours
REUNION_COOLDOWN_SECONDS = 21600.0  # 6 hours cooldown after a reunion trigger
EPISODIC_MIN_SESSION_MSGS = getattr(config, "EPISODIC_MIN_SESSION_MSGS", 18)
MAX_EPISODIC_CHAPTERS = getattr(config, "MAX_EPISODIC_CHAPTERS", 12)
DEFAULT_SUBCONSCIOUS_MODEL = "Qwen/Qwen3-30B-A3B"

ALPHANUM_TOKEN_REGEX = re.compile(r"[a-z0-9]+")

# ==============================================================================
# 1. DETERMINISTIC 0ms ZERO-PII & SENSITIVE DATA FIREWALL
# ==============================================================================
# Explicit surname / last-name patterns (strictly blocked)
_SURNAME_FACT_REGEX = re.compile(
    r"\b(?:last\s+name|surname|family\s+name|maiden\s+name|middle\s+name|full\s+legal\s+name)\b",
    re.IGNORECASE,
)

# Full-name capture ("Real name is First Last", "Full name is First Last", "Name is First Last")
# Automatically strips the surname so ONLY "First name is <First>" is retained!
_FULL_NAME_DECLARATION_REGEX = re.compile(
    r"^(?:his|her|their|user['’]?s|speaker['’]?s|real|full|first|legal)?\s*"
    r"(?:real\s+|full\s+|first\s+|legal\s+)?name\s+is\s+"
    r"([A-Z][a-z]{1,20})(?:\s+([A-Z][a-zA-Z'\-]{1,25}))+\b",
    re.IGNORECASE,
)
_INLINE_FULL_NAME_REGEX = re.compile(
    r"\b(?:real\s+name|full\s+name|first\s+name|named|goes\s+by)\s+(?:is\s+)?"
    r"([A-Z][a-z]{1,20})\s+([A-Z][a-zA-Z'\-]{1,24})\b"
)
_LOWERCASE_FULL_NAME_REGEX = re.compile(
    r"\b(?:real\s+name|full\s+name|legal\s+name)\s+is\s+"
    r"([a-zA-Z][a-z]{1,20})\s+([a-zA-Z][a-zA-Z'\-]{1,24})\b",
    re.IGNORECASE,
)

# Emails, Phone Numbers, SSNs, IPv4/IPv6, Street Addresses, ZIP codes, Financial & Secret Keys
_EMAIL_PII_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,15}\b"
)
_SSN_PII_REGEX = re.compile(
    r"\b(?:\d{3}[\-\s]\d{2}[\-\s]\d{4}|ssn\s*(?:is|:)?\s*\d{4,9}|social\s+security)\b",
    re.IGNORECASE,
)
_PHONE_PII_REGEX = re.compile(
    r"(?:\b(?:phone|cell|mobile|number|whatsapp|call\s+me\s+at|text\s+me\s+at)\b[^0-9\n]{0,15})?"
    r"\b(?:\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}\b",
    re.IGNORECASE,
)
_IPV4_PII_REGEX = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
_IPV6_PII_REGEX = re.compile(
    r"\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}\b"
)
_CARD_CANDIDATE_REGEX = re.compile(
    r"\b(?:\d[ \-]?){13,19}\b"
)
_FINANCIAL_KEYWORDS_REGEX = re.compile(
    r"\b(?:credit\s+card|debit\s+card|card\s+number|cvv|cvc|security\s+code|"
    r"routing\s+number|bank\s+account|iban|swift\s+code|seed\s+phrase|private\s+key|"
    r"wallet\s+key|recovery\s+phrase|pin\s+number|pin\s+is)\b",
    re.IGNORECASE,
)
_STREET_ADDRESS_PII_REGEX = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9.\-'\s]{2,32}\s+"
    r"(?:street|st\.?|avenue|ave\.?|road|rd\.?|boulevard|blvd\.?|lane|ln\.?|"
    r"drive|dr\.?|court|ct\.?|circle|cir\.?|parkway|pkwy\.?|place|pl\.?|way|terrace|ter\.?|trail|trl\.?)\b"
    r"|\b(?:apt\.?|apartment|suite|ste\.?|unit|p\.?\s*o\.?\s*box)\s*#?\s*[0-9A-Za-z\-]{1,8}\b"
    r"|\b(?:zip\s+code|postal\s+code|home\s+address|street\s+address|mailing\s+address|physical\s+address)\b",
    re.IGNORECASE,
)
_GPS_COORDS_PII_REGEX = re.compile(
    r"[\+\-]?\d{1,2}\.\d{4,}\s*,\s*[\+\-]?\d{1,3}\.\d{4,}"
)
_CREDENTIALS_PII_REGEX = re.compile(
    r"\b(?:password\s+is|passcode\s+is|my\s+password|api\s*key|secret\s*key|bearer\s+[A-Za-z0-9_\-\.]+|"
    r"sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{25,}|xox[baprs]-[0-9A-Za-z\-]{10,})\b",
    re.IGNORECASE,
)

_NON_SURNAME_CAPITALIZED_WORDS = frozenset({
    "University", "College", "School", "Academy", "Institute", "State", "City",
    "County", "Texas", "California", "Florida", "York", "London", "Canada",
    "America", "Discord", "Server", "Guild", "Python", "Java", "Linux",
    "Windows", "Gaming", "World", "Warcraft", "Minecraft", "Elden", "Ring",
    "Modern", "Warfare", "Factorio", "Palworld", "Steam", "Twitch", "Major",
    "Degree", "Bachelor", "Master", "Science", "Arts", "Engineering", "Music",
})


_NON_SURNAME_CAPITALIZED_WORDS_LOWER = frozenset(w.lower() for w in _NON_SURNAME_CAPITALIZED_WORDS)


def sanitize_or_reject_sensitive_pii(raw_fact: str) -> str | None:
    """
    Deterministic 0ms Zero-PII & Sensitive Data Firewall:
    1. Allows first names ('First name is Alex', 'Goes by Alex') while stripping surnames
       from full-name strings ('Real name is Alex Mercer' -> 'First name is Alex') and
       rejecting explicit surname facts ('Last name is...').
    2. Rejects credit/debit card numbers, CVVs, bank/routing numbers, and crypto keys.
    3. Rejects physical street addresses, apartment/unit numbers, ZIP codes, and GPS coords
       (broad state/timezone like 'Lives in Texas' or 'CST timezone' is allowed).
    4. Rejects SSNs, phone numbers, emails, IP addresses, passwords, and API keys/tokens.
    Returns the sanitized fact string, or `None` if the fact must be blocked.
    """
    if not raw_fact or not isinstance(raw_fact, str):
        return None

    # Preserve internal rapport shift command tokens untouched
    stripped = raw_fact.strip()
    if stripped.startswith("__RAPPORT_SHIFT__:") or stripped.lower().startswith("rapport:"):
        return stripped

    # Unpack optional [S:XX|CAT|DATE|R:N] metadata prefix before scanning text
    unpacked = unpack_salience_fact(stripped)
    text_body = unpacked["text"].strip()
    if not text_body:
        return None

    # 1. Hard-block explicit surname / maiden name / middle name facts
    if _SURNAME_FACT_REGEX.search(text_body):
        return None

    # 2. Hard-block financial, credentials, SSN, email, phone, IP, street address, GPS
    if (
        _EMAIL_PII_REGEX.search(text_body)
        or _SSN_PII_REGEX.search(text_body)
        or _PHONE_PII_REGEX.search(text_body)
        or _IPV4_PII_REGEX.search(text_body)
        or _IPV6_PII_REGEX.search(text_body)
        or _FINANCIAL_KEYWORDS_REGEX.search(text_body)
        or _STREET_ADDRESS_PII_REGEX.search(text_body)
        or _GPS_COORDS_PII_REGEX.search(text_body)
        or _CREDENTIALS_PII_REGEX.search(text_body)
    ):
        return None

    # Check 13-19 digit sequences for credit/debit cards or raw account numbers
    for card_m in _CARD_CANDIDATE_REGEX.finditer(text_body):
        raw_digits = "".join(ch for ch in card_m.group(0) if ch.isdigit())
        if 13 <= len(raw_digits) <= 19:
            return None

    # 3. Sanitize Full Legal Names -> Keep ONLY the First Name!
    full_m = _FULL_NAME_DECLARATION_REGEX.match(text_body)
    if full_m:
        first_name = full_m.group(1).strip().capitalize()
        text_body = f"First name is {first_name}"
    else:
        def _strip_inline_surname(m: re.Match) -> str:
            first_n = m.group(1).strip()
            second_n = m.group(2).strip()
            if second_n.lower() in _NON_SURNAME_CAPITALIZED_WORDS_LOWER:
                return m.group(0)
            return f"First name is {first_n.capitalize()}"

        text_body = _INLINE_FULL_NAME_REGEX.sub(_strip_inline_surname, text_body)
        text_body = _LOWERCASE_FULL_NAME_REGEX.sub(_strip_inline_surname, text_body)
        # Normalize "Real name is <First>" -> "First name is <First>"
        text_body = re.sub(
            r"^(?:real|full|legal)\s+name\s+is\s+([A-Z][a-z]{1,20})$",
            r"First name is \1",
            text_body,
            flags=re.IGNORECASE,
        )

    if unpacked["has_prefix"]:
        return pack_salience_fact(
            text_body,
            salience=unpacked["salience"],
            category=unpacked["category"],
            date_str=unpacked["date"],
            recalls=unpacked["recalls"],
        )
    return text_body


# ==============================================================================
# 2. 1-100 SALIENCE SPECTRUM + OKAPI BM25 + EBBINGHAUS FORGETTING CURVE (#4)
# ==============================================================================
SALIENCE_PREFIX_REGEX = re.compile(
    r"^\[S:(\d{1,3})\|([A-Z_]{2,12})\|(\d{4}-\d{2}-\d{2})(?:\|R:(\d+))?\]\s*(.+)$"
)

# Stability constants tau_cat (in days) for Ebbinghaus retention R(t) = S * exp(-dt / (tau * (1 + 0.4*R)))
CATEGORY_STABILITY_TAU_DAYS: dict[str, float] = {
    "CORE": float("inf"),      # Immune to decay and eviction
    "BOUNDARY": float("inf"),  # Immune to decay and eviction
    "PROJECT": 120.0,
    "PREF": 120.0,
    "REL": 120.0,
    "HABIT": 35.0,
    "OPINION": 35.0,
    "LORE": 35.0,
    "GEN": 60.0,
    "SITUATIONAL": 7.0,
}

CATEGORY_DISPLAY_LABELS: dict[str, str] = {
    "CORE": "Core",
    "BOUNDARY": "Boundary",
    "PROJECT": "Project",
    "PREF": "Preference",
    "REL": "Relationship",
    "HABIT": "Habit",
    "OPINION": "Opinion",
    "LORE": "Lore",
    "GEN": "Fact",
    "SITUATIONAL": "Recent",
}

_BOUNDARY_CUE_REGEX = re.compile(
    r"\b(?:prefers?\s+not\s+to\s+be\s+called|do(?:es)?\s+not\s+call|don['’]?t\s+call\s+me|"
    r"boundary|uncomfortable\s+with|never\s+call|prefers?\s+to\s+be\s+called)\b",
    re.IGNORECASE,
)
_PROJECT_PREF_CUE_REGEX = re.compile(
    r"\b(?:ryzen|rtx|gpu|cpu|ram|motherboard|pc\b|mini\s+pc|coding|programming|python|c\+\+|lua|"
    r"bot\b|framework|github|project|building|developing|plays?\s+|favorite|loves?\s+|enjoys?\s+|"
    r"guitar|piano|synth|music|cat\b|dog\b|pet\b|main\s+in|warcraft|minecraft|factorio|elden\s+ring)\b",
    re.IGNORECASE,
)
_HABIT_OPINION_CUE_REGEX = re.compile(
    r"\b(?:usually|every\s+morning|every\s+night|routine|habit|schedule|late\s+at\s+night|"
    r"thinks\s+that|believes|opinion|hot\s+take|running\s+gag|in[\s\-]joke|server\s+lore)\b",
    re.IGNORECASE,
)
_SITUATIONAL_CUE_REGEX = re.compile(
    r"\b(?:tonight|right\s+now|earlier\s+today|this\s+evening|this\s+morning|ate\s+|"
    r"having\s+for\s+dinner|feeling\s+tired|currently\s+debugging|just\s+finished)\b",
    re.IGNORECASE,
)


def _today_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def infer_fact_salience_and_category(
    fact_text: str,
    default_salience: int = 65,
    default_cat: str = "GEN"
) -> tuple[int, str]:
    """
    Deterministically assigns a 1-100 Salience score and Category when a fact
    is learned without explicit metadata.
    """
    if not fact_text:
        return default_salience, default_cat
    clean = fact_text.strip()
    if _BOUNDARY_CUE_REGEX.search(clean):
        return 96, "BOUNDARY"
    if CORE_IDENTITY_FACT_REGEX.search(clean) or re.search(
        r"\b(?:is\s+a\s+(?:man|woman|non-binary)|pronouns\s+are|years\s+old|first\s+name\s+is|"
        r"married\s+to|wife|husband|spouse|bachelor|master['’]?s|major(?:ing)?\s+in|computer\s+science)\b",
        clean,
        re.IGNORECASE,
    ):
        return 95, "CORE"
    if _SITUATIONAL_CUE_REGEX.search(clean):
        return 32, "SITUATIONAL"
    if _PROJECT_PREF_CUE_REGEX.search(clean):
        return 80, "PROJECT" if re.search(r"\b(?:project|building|developing|github|framework|pc\b|gpu|cpu)\b", clean, re.I) else "PREF"
    if _HABIT_OPINION_CUE_REGEX.search(clean):
        return 58, "HABIT"
    return max(1, min(100, int(default_salience))), default_cat.upper()


def unpack_salience_fact(raw_fact: str) -> dict:
    """
    Unpacks an optional `[S:XX|CAT|YYYY-MM-DD|R:N] <text>` string into a structured dict.
    Plain legacy strings seamlessly default to `salience=65, category='GEN', recalls=0`.
    """
    if not raw_fact or not isinstance(raw_fact, str):
        return {
            "text": "",
            "salience": 65,
            "category": "GEN",
            "date": _today_utc_str(),
            "recalls": 0,
            "raw": "",
            "has_prefix": False,
        }
    s_clean = raw_fact.strip()
    m = SALIENCE_PREFIX_REGEX.match(s_clean)
    if m:
        sal = max(1, min(100, int(m.group(1))))
        cat = m.group(2).strip().upper()
        dt_str = m.group(3).strip()
        recalls = int(m.group(4)) if m.group(4) is not None else 0
        txt = m.group(5).strip()
        return {
            "text": txt,
            "salience": sal,
            "category": cat,
            "date": dt_str,
            "recalls": max(0, recalls),
            "raw": s_clean,
            "has_prefix": True,
        }
    inferred_sal, inferred_cat = infer_fact_salience_and_category(s_clean)
    return {
        "text": s_clean,
        "salience": inferred_sal,
        "category": inferred_cat,
        "date": _today_utc_str(),
        "recalls": 0,
        "raw": s_clean,
        "has_prefix": False,
    }


def pack_salience_fact(
    fact_text: str,
    salience: int | None = None,
    category: str | None = None,
    date_str: str | None = None,
    recalls: int | None = None,
) -> str:
    """
    Packs a fact string with `[S:XX|CAT|YYYY-MM-DD|R:N] <text>`.
    If `fact_text` already has a prefix, preserves/updates its metadata cleanly.
    """
    existing = unpack_salience_fact(fact_text)
    clean_text = existing["text"].strip().rstrip(".")
    if not clean_text:
        return ""
    if clean_text.startswith("__RAPPORT_SHIFT__:") or clean_text.lower().startswith("rapport:"):
        return clean_text

    if salience is None or category is None:
        inf_s, inf_c = infer_fact_salience_and_category(
            clean_text,
            default_salience=existing["salience"],
            default_cat=existing["category"],
        )
        sal = inf_s if salience is None else int(salience)
        cat = inf_c if category is None else str(category).strip().upper()
    else:
        sal = int(salience)
        cat = str(category).strip().upper()

    sal = max(1, min(100, sal))
    if cat not in CATEGORY_STABILITY_TAU_DAYS:
        cat = "GEN"
    if sal >= 90 and cat not in ("CORE", "BOUNDARY"):
        cat = "BOUNDARY" if _BOUNDARY_CUE_REGEX.search(clean_text) else "CORE"

    dt = date_str if (date_str and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date_str))) else existing["date"]
    rec = existing["recalls"] if recalls is None else max(0, int(recalls))
    return f"[S:{sal:02d}|{cat}|{dt}|R:{rec}] {clean_text}"


def format_fact_for_display(raw_fact: str, include_badge: bool = False) -> str:
    """
    Formats a stored fact for clean presentation:
    - `include_badge=False` (used inside LLM prompts): returns ONLY the clean fact text
      so the LLM never echoes `[S:95|CORE|...]` metadata tags into Discord chat.
    - `include_badge=True` (used in `!whoami` embeds and Web-UI): prefixes a clean badge
      like `[Core • S:95] Is a man (male, he/him)`.
    """
    info = unpack_salience_fact(raw_fact)
    txt = info["text"]
    if not include_badge or not txt:
        return txt
    label = CATEGORY_DISPLAY_LABELS.get(info["category"], "Fact")
    return f"[{label} • S:{info['salience']}] {txt}"


def compute_ebbinghaus_retention(raw_fact: str, now_ts: float | None = None) -> float:
    """
    Computes the Ebbinghaus Exponential Memory Retention score:
      R(t) = S * exp( - delta_days / (tau_cat * (1 + 0.4 * C_recall)) )
    `CORE` and `BOUNDARY` facts (or any fact with `S >= 90`) have infinite stability
    and return `float(S)` with zero decay.
    """
    info = unpack_salience_fact(raw_fact)
    sal = float(info["salience"])
    cat = info["category"]
    if sal >= 90.0 or cat in ("CORE", "BOUNDARY"):
        return max(90.0, sal)

    tau = CATEGORY_STABILITY_TAU_DAYS.get(cat, 60.0)
    if math.isinf(tau):
        return sal

    now_val = now_ts if now_ts is not None else time.time()
    try:
        dt_obj = datetime.strptime(info["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        delta_days = max(0.0, (now_val - dt_obj.timestamp()) / 86400.0)
    except Exception:
        delta_days = 0.0

    effective_tau = tau * (1.0 + 0.4 * float(info["recalls"]))
    retention = sal * math.exp(-delta_days / max(1.0, effective_tau))
    return round(retention, 3)


def evict_lowest_retention_facts(
    existing_facts: list[str],
    max_items: int = 35,
    rapport_regex: re.Pattern | None = None,
) -> list[str]:
    """
    Evicts the lowest-retention ephemeral/situational facts when `existing_facts`
    exceeds `max_items`, strictly protecting `Rapport:` lines and `CORE`/`BOUNDARY`
    (`S >= 90`) facts from ever being forgotten.
    """
    if len(existing_facts) <= max_items:
        return existing_facts

    rapport_lines = []
    regular_items = []
    for idx, f_str in enumerate(existing_facts):
        s_clean = str(f_str).strip()
        if rapport_regex and rapport_regex.match(s_clean):
            rapport_lines.append(s_clean)
        elif s_clean.lower().startswith("rapport:"):
            rapport_lines.append(s_clean)
        else:
            regular_items.append((idx, s_clean))

    budget = max(1, max_items - (1 if rapport_lines else 0))
    if len(regular_items) <= budget:
        out = [f for _, f in regular_items]
        if rapport_lines:
            out.append(rapport_lines[-1])
        return out

    now_val = time.time()
    scored = []
    for idx, f_str in regular_items:
        info = unpack_salience_fact(f_str)
        is_immune = 1 if (info["salience"] >= 90 or info["category"] in ("CORE", "BOUNDARY")) else 0
        ret = compute_ebbinghaus_retention(f_str, now_ts=now_val)
        scored.append((is_immune, ret, idx, f_str))

    # Sort lowest retention first to drop `(len - budget)` weakest items, then restore chronological order
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    kept = scored[-budget:]
    kept.sort(key=lambda x: x[2])

    result = [f for _, _, _, f in kept]
    if rapport_lines:
        result.append(rapport_lines[-1])
    return result


def _stem_word_bm25(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzho":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokenize_bm25(text: str) -> list[str]:
    if not text:
        return []
    tokens = []
    for w in ALPHANUM_TOKEN_REGEX.findall(text.lower()):
        if len(w) < 3 or w in STOPWORDS:
            continue
        st = _stem_word_bm25(w)
        if len(st) >= 3:
            tokens.append(st)
    return tokens


_NEGATIVE_MEMORY_HINT_REGEX = re.compile(
    r"\b(?:annoy|rude|hostile|insult|attack|trash|dumb|stupid|wrong|mistake|fail|failed|broke|broken|crashed|embarrass|awkward|lied|ghosted|ignored|salty|petty|argument|fight)\b",
    re.IGNORECASE,
)
_RECALL_STRENGTHEN_COOLDOWN: dict[str, float] = {}


def increment_recalled_facts_on_disk(
    json_file: str,
    recalled_raw_facts: list[str],
    owner_key: str | None = None,
    cooldown_secs: float = 300.0,
) -> int:
    """
    Strengthens Ebbinghaus `R:N` recall counters on disk for retrieved `[S:XX|CAT|DATE|R:N]` facts,
    throttled by `cooldown_secs` per fact to keep disk writes minimal.
    """
    if not json_file or not recalled_raw_facts or not os.path.exists(json_file):
        return 0
    now_val = time.time()
    eligible_raws: set[str] = set()
    for rf in recalled_raw_facts:
        s_rf = str(rf or "").strip()
        if not s_rf:
            continue
        ck = f"{json_file}|{owner_key or ''}|{s_rf}"
        if (now_val - _RECALL_STRENGTHEN_COOLDOWN.get(ck, 0.0)) >= cooldown_secs:
            _RECALL_STRENGTHEN_COOLDOWN[ck] = now_val
            eligible_raws.add(s_rf)
    if len(_RECALL_STRENGTHEN_COOLDOWN) > 1500:
        cutoff = now_val - cooldown_secs * 2.0
        for k in [k for k, ts in _RECALL_STRENGTHEN_COOLDOWN.items() if ts < cutoff]:
            _RECALL_STRENGTHEN_COOLDOWN.pop(k, None)
    if not eligible_raws:
        return 0

    updated_count = {"n": 0}

    def _bump_list(flist: list) -> list:
        for i, item in enumerate(flist):
            s_it = str(item or "").strip()
            if s_it in eligible_raws:
                info = unpack_salience_fact(s_it)
                flist[i] = pack_salience_fact(
                    info["text"],
                    salience=info["salience"],
                    category=info["category"],
                    date_str=info["date"],
                    recalls=int(info["recalls"]) + 1,
                )
                updated_count["n"] += 1
        return flist

    def _mutate(data):
        if isinstance(data, list):
            return _bump_list(data)
        if isinstance(data, dict) and owner_key and isinstance(data.get(owner_key), list):
            _bump_list(data[owner_key])
        return data

    update_json_file(json_file, [] if owner_key is None else {}, _mutate)
    return updated_count["n"]


def select_relevant_memories_bm25(
    facts_list: list[str],
    active_context_text: str,
    semantic_tags: list[str] | None = None,
    max_items: int = 5,
    min_score: float = 1.65,
    is_recall_query: bool = False,
    effective_affinity: int | None = None,
    mood_valence: float | None = None,
    recalled_raw_out: list[str] | None = None,
) -> list[str]:
    """
    Okapi BM25 (k1=1.5, b=0.75) + Ebbinghaus Retention + Semantic Tag + Mood-Congruent Hybrid RAG:
    Scores candidate memories in <0.5ms using corpus-level IDF rarity, document length
    normalization, `_room_state['semantic_tags']` expansion, Ebbinghaus retention R(t),
    and Bower's Mood-Congruent Recall boost for negative/receipt memories when annoyed.
    Returns clean (unprefixed) fact strings ready for prompt injection.
    """
    if not facts_list or not isinstance(facts_list, list):
        return []

    parsed_docs = []
    for idx, raw_f in enumerate(facts_list):
        if not raw_f:
            continue
        s_clean = str(raw_f).strip()
        if not s_clean or s_clean.startswith("__RAPPORT_SHIFT__:") or s_clean.lower().startswith("rapport:"):
            continue
        info = unpack_salience_fact(s_clean)
        if len(info["text"]) < 4:
            continue
        doc_tokens = _tokenize_bm25(info["text"])
        if doc_tokens:
            parsed_docs.append((idx, info, doc_tokens, Counter(doc_tokens)))

    if not parsed_docs:
        return []

    now_val = time.time()
    if is_recall_query:
        # Sort by Ebbinghaus retention + recency and return clean strings
        ranked = sorted(
            parsed_docs,
            key=lambda item: (compute_ebbinghaus_retention(item[1]["raw"], now_ts=now_val), item[0]),
            reverse=True,
        )
        return [item[1]["text"] for item in ranked[:max_items]]

    query_tokens = _tokenize_bm25(active_context_text or "")
    tag_tokens = set(_tokenize_bm25(" ".join(semantic_tags or [])))
    combined_query_terms = list(dict.fromkeys(query_tokens + list(tag_tokens)))
    if not combined_query_terms:
        return []

    n_docs = len(parsed_docs)
    avgdl = max(1.0, sum(len(d[2]) for d in parsed_docs) / float(n_docs))
    k1 = 1.5
    b = 0.75

    # Compute document frequency df(q) across the memory pool
    df_counts: Counter = Counter()
    for _, _, _, tf_map in parsed_docs:
        for term in tf_map.keys():
            df_counts[term] += 1

    low_info_stems = {_stem_word_bm25(w) for w in LOW_INFORMATION_RETRIEVAL_WORDS}
    scored_results = []

    for idx, info, doc_tokens, tf_map in parsed_docs:
        doc_len = len(doc_tokens)
        bm25_sum = 0.0
        specific_hits = 0

        for q in combined_query_terms:
            tf = tf_map.get(q, 0)
            if tf <= 0:
                continue
            df = df_counts.get(q, 0)
            # Robertson-Spärck Jones IDF with floor boost for small corpora
            idf = math.log(1.0 + ((n_docs - df + 0.5) / (df + 0.5))) + 0.85
            if q in low_info_stems:
                idf *= 0.20
            else:
                specific_hits += 1

            denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
            bm25_sum += idf * ((tf * (k1 + 1.0)) / max(0.001, denom))

        if specific_hits == 0:
            continue

        # Semantic tag overlap bonus
        sem_overlap = len(tag_tokens & set(tf_map.keys()))
        sem_bonus = min(1.8, sem_overlap * 0.65)

        # Ebbinghaus retention multiplier (0.75x to 1.35x)
        ret = compute_ebbinghaus_retention(info["raw"], now_ts=now_val)
        ret_multiplier = 0.75 + 0.60 * (min(100.0, ret) / 100.0)

        # Mood-Congruent Memory Recall (Bower): boost RECEIPT / negative memories when annoyed
        mood_congruent_mult = 1.0
        is_annoyed = (effective_affinity is not None and effective_affinity < -20) or (
            mood_valence is not None and mood_valence < -0.3
        )
        if is_annoyed and (info["category"] == "RECEIPT" or _NEGATIVE_MEMORY_HINT_REGEX.search(info["text"])):
            mood_congruent_mult = 1.45

        total_score = (bm25_sum + sem_bonus) * ret_multiplier * mood_congruent_mult
        if total_score >= min_score:
            scored_results.append((total_score, idx, info["text"], info["raw"]))

    scored_results.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top_hits = scored_results[:max_items]
    if recalled_raw_out is not None:
        recalled_raw_out.extend(raw_s for _, _, _, raw_s in top_hits)
    return [txt for _, _, txt, _ in top_hits]


# ==============================================================================
# 3. HEIDER'S STRUCTURAL BALANCE & CONTROL-SYSTEMS AFFINITY DYNAMICS (#5 & #7)
# ==============================================================================
_SESSION_POSITIVE_RAPPORT_LOG: dict[tuple[int, str], list[float]] = {}
SESSION_DAMPING_WINDOW_SECONDS = 900.0  # 15 minutes


def compute_heider_triadic_balance_delta(w_bot_to_b: int, valence_a_to_b: float) -> int:
    """
    Upgrade #5 — Heider's Structural Balance Triangle Rule on Signed Directed Social Graph:
      Delta w_{i -> A} = round( 8.0 * tanh(w_{i -> B} / 45.0) * Valence(A -> B) )
    where `valence_a_to_b` is in [-1.5, +1.5] (positive when A praises/defends B,
    negative when A attacks/insults B, or mildly negative when A teases rival B).
    """
    if w_bot_to_b == 0 or abs(valence_a_to_b) < 0.05:
        return 0
    clamped_w = max(-100.0, min(100.0, float(w_bot_to_b)))
    clamped_v = max(-1.5, min(1.5, float(valence_a_to_b)))
    raw_shift = 8.0 * math.tanh(clamped_w / 45.0) * clamped_v
    return int(round(raw_shift))


def apply_session_diminishing_returns(
    channel_id: int,
    speaker_name: str,
    raw_delta: int,
    now_ts: float | None = None,
) -> int:
    """
    Upgrade #7 — Overdamped 1/sqrt(k) Session Diminishing Marginal Returns:
    Within a 15-minute sliding window, the k-th positive rapport shift from the
    same speaker is damped by 1 / sqrt(k) so compliment-spamming cannot artificially
    max out Affinity in a single session. Negative shifts (hostility) are never damped.
    """
    if raw_delta <= 0 or not speaker_name:
        return raw_delta
    now_val = now_ts if now_ts is not None else time.time()
    if len(_SESSION_POSITIVE_RAPPORT_LOG) > 500:
        stale_keys = [
            k for k, ts_list in _SESSION_POSITIVE_RAPPORT_LOG.items()
            if not ts_list or (now_val - ts_list[-1]) > SESSION_DAMPING_WINDOW_SECONDS
        ]
        for sk in stale_keys:
            _SESSION_POSITIVE_RAPPORT_LOG.pop(sk, None)
    key = (int(channel_id or 0), speaker_name.strip().lower())
    history = _SESSION_POSITIVE_RAPPORT_LOG.get(key, [])
    history = [ts for ts in history if (now_val - ts) <= SESSION_DAMPING_WINDOW_SECONDS]
    history.append(now_val)
    _SESSION_POSITIVE_RAPPORT_LOG[key] = history[-25:]

    k = len(history)
    if k <= 1:
        return raw_delta
    damped = int(round(float(raw_delta) / math.sqrt(float(k))))
    return max(1, damped)


def apply_prospect_affinity_update(
    old_w: float,
    raw_delta: float,
    channel_id: int = 0,
    target_name: str = "",
    old_friction: float = 0.0,
    old_familiarity: float = 0.0,
    dt_secs: float = 0.0,
    now_ts: float | None = None,
) -> dict:
    """
    Nuanced Affinity 2.0 (Prospect Theory + Boundary Inertia + Fast Friction + Familiarity):
    - Positive deltas use 1/sqrt(k) session diminishing returns; boundary inertia `(1 - (w/100)^2)`
      applies ONLY when pushing further into an extreme (`delta * w > 0`).
    - Negative deltas apply asymmetric loss aversion (`lambda = 1.6`).
    - `friction` decays exponentially (`tau = 7200s`) and combines with `w` into `effective_affinity`.
    - `familiarity` follows a saturating curve `F + 0.08 * (100 - F)`.
    """
    w = max(-100.0, min(100.0, float(old_w)))
    delta = float(raw_delta)

    # Decay short-term friction
    dt = max(0.0, float(dt_secs))
    f_decayed = max(-20.0, min(20.0, float(old_friction) * math.exp(-dt / 7200.0)))

    # Session 1/sqrt(k) factor for positive deltas
    k_factor = 1.0
    if delta > 0 and target_name:
        now_val = now_ts if now_ts is not None else time.time()
        key = (int(channel_id or 0), target_name.strip().lower())
        history = _SESSION_POSITIVE_RAPPORT_LOG.get(key, [])
        history = [ts for ts in history if (now_val - ts) <= SESSION_DAMPING_WINDOW_SECONDS]
        history.append(now_val)
        _SESSION_POSITIVE_RAPPORT_LOG[key] = history[-25:]
        k = len(history)
        if k > 1:
            k_factor = 1.0 / math.sqrt(float(k))

    inertia = max(0.05, 1.0 - (w / 100.0) ** 2)
    if delta > 0:
        delta_eff = delta * k_factor * (inertia if w > 0 else 1.0)
    elif delta < 0:
        delta_eff = delta * 1.6 * (inertia if w < 0 else 1.0)
    else:
        delta_eff = 0.0

    w_new = max(-100.0, min(100.0, w + delta_eff))
    f_new = max(-20.0, min(20.0, f_decayed + delta * 0.65))
    fam_new = max(0.0, min(100.0, float(old_familiarity) + 0.08 * (100.0 - float(old_familiarity))))
    eff = max(-100, min(100, int(round(w_new + f_new))))

    return {
        "affinity": int(round(w_new)),
        "friction": round(f_new, 2),
        "familiarity": round(fam_new, 2),
        "effective_affinity": eff,
    }


_LEGACY_TO_NEW_TIER = {
    "Cold & Cutting": "Hostile & Petty",
    "Prickly & Skeptical": "Salty & Snippy",
    "Aloof & Guarded": "Neutral & Casual",
    "Thawing & Reluctantly Amused": "Warm & Comfortable",
    "Trusted Inner Circle": "Inner Circle",
}


def get_disposition_tier_with_hysteresis(score: int, previous_tier: str = "") -> str:
    """
    Schmitt-Trigger Hysteresis (+-3 points) around the 5 persona-neutral behavioral stances
    (-60, -20, +20, +60) so a speaker hovering near a threshold never flip-flops.
    """
    h = 3
    prev = _LEGACY_TO_NEW_TIER.get((previous_tier or "").strip(), (previous_tier or "").strip())

    if prev == "Hostile & Petty":
        if score <= -60 + h:
            return "Hostile & Petty"
    elif prev == "Salty & Snippy":
        if (-60 - h) < score <= (-20 + h):
            return "Salty & Snippy"
    elif prev == "Neutral & Casual":
        if (-20 - h) < score < (20 + h):
            return "Neutral & Casual"
    elif prev == "Warm & Comfortable":
        if (20 - h) <= score < (60 + h):
            return "Warm & Comfortable"
    elif prev == "Inner Circle":
        if score >= (60 - h):
            return "Inner Circle"

    if score <= -60:
        return "Hostile & Petty"
    if score <= -20:
        return "Salty & Snippy"
    if score < 20:
        return "Neutral & Casual"
    if score < 60:
        return "Warm & Comfortable"
    return "Inner Circle"


# ==============================================================================
# 4. KOLMOGOROV COMPLEXITY (zlib NCD) ANTI-LOOP & TOKEN-BUDGETED SLICER (#6, #11)
# ==============================================================================
def compute_zlib_ncd(text_x: str, text_y: str) -> float:
    """
    Upgrade #6 — Normalized Compression Distance via zlib (Kolmogorov Complexity proxy):
      NCD(x, y) = (C(x + y) - min(C(x), C(y))) / max(C(x), C(y))
    Runs in ~0.04ms and detects structural/cadence/syntax loops even when specific
    words are swapped.
    """
    x_clean = (text_x or "").strip()
    y_clean = (text_y or "").strip()
    if len(x_clean) < 24 or len(y_clean) < 24:
        return 1.0
    bx = x_clean.encode("utf-8", errors="ignore")
    by = y_clean.encode("utf-8", errors="ignore")
    cx = len(zlib.compress(bx, level=6))
    cy = len(zlib.compress(by, level=6))
    cxy = len(zlib.compress(bx + b" " + by, level=6))
    denom = float(max(cx, cy, 1))
    ncd = (cxy - min(cx, cy)) / denom
    return max(0.0, min(1.0, round(ncd, 4)))


def detect_ncd_structural_loop(
    own_recent_texts: list[str],
    threshold: float = 0.42,
) -> tuple[bool, float]:
    """
    Checks the bot's last 3 responses using `compute_zlib_ncd`.
    Returns `(True, min_ncd)` if any recent pair falls below `threshold` (0.42).
    """
    candidates = [t.strip() for t in (own_recent_texts or [])[-3:] if t and len(t.strip()) >= 28]
    if len(candidates) < 2:
        return False, 1.0
    min_ncd = 1.0
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            d = compute_zlib_ncd(candidates[i], candidates[j])
            if d < min_ncd:
                min_ncd = d
    return (min_ncd < threshold), min_ncd


_ASTERISK_ACTION_RE = re.compile(r"\*[^*\n]{2,60}\*")
_PETER_CUTAWAY_RE = re.compile(
    r"\b(?:reminds me of|worse than that time|like that time|last time i)\b",
    re.IGNORECASE,
)


def detect_crutch_overuse(own_recent_texts: list[str], bot_name: str = "") -> list[str]:
    """
    0ms rolling crutch detector over the bot's last ~8 replies.
    Returns strict temporary ban reminders whenever a crutch crosses threshold.
    """
    recent = [str(t).strip() for t in (own_recent_texts or [])[-8:] if t and str(t).strip()]
    if not recent:
        return []
    bans: list[str] = []

    last4 = recent[-4:]
    asterisk_count = sum(1 for t in last4 if _ASTERISK_ACTION_RE.search(t))
    if asterisk_count > 1:
        bans.append(
            "**CRUTCH COOLDOWN (NO `*ACTION*` STAGE DIRECTIONS)**: You used `*asterisk actions*` multiple times recently. "
            "Do NOT use ANY `*action*` text on this turn—pure dialogue only."
        )

    em_dash_count = sum(1 for t in recent[-5:] if "—" in t or "--" in t)
    if em_dash_count >= 1:
        bans.append(
            "**NO EM-DASHES (`—`)**: Avoid `—` completely; use commas, periods, or normal short sentences."
        )

    openers = [re.sub(r"[^a-z0-9\s]", "", t.lower()).split()[:2] for t in recent[-5:]]
    opener_strs = [" ".join(o) for o in openers if o]
    if len(opener_strs) >= 3 and len(set(opener_strs)) <= len(opener_strs) - 2:
        dup_op = max(set(opener_strs), key=opener_strs.count)
        bans.append(
            f"**REPEATED OPENER COOLDOWN**: Stop starting replies with \"{dup_op}\"—use a completely different opening."
        )

    if "peter" in (bot_name or "").lower():
        cutaway_hits = sum(1 for t in recent[-5:] if _PETER_CUTAWAY_RE.search(t))
        if cutaway_hits > 0:
            bans.append(
                "**CUTAWAY COOLDOWN (STRICT)**: You already used a cutaway/comparison gag recently. "
                "Do NOT say \"reminds me of\", \"like that time\", or \"last time I\" on this turn."
            )

    return bans


_CHANNEL_LENGTH_EMA: dict[int, float] = {}


def update_channel_length_ema(channel_id: int, message_text: str) -> float:
    """0ms Channel Message-Length EMA: L_ema = 0.35 * L_msg + 0.65 * L_ema."""
    ch_id = int(channel_id or 0)
    words = len(re.findall(r"\S+", (message_text or "").strip()))
    prev = _CHANNEL_LENGTH_EMA.get(ch_id)
    ema = float(words) if prev is None else (0.35 * float(words) + 0.65 * prev)
    _CHANNEL_LENGTH_EMA[ch_id] = round(ema, 2)
    return _CHANNEL_LENGTH_EMA[ch_id]


def compute_cadence_budget(
    channel_id: int,
    trigger_text: str,
    is_substantive_question: bool = False,
) -> tuple[str, int]:
    """
    Communication Accommodation (EMA Cadence Governor):
    Returns `(prompt_budget_instruction, max_tokens_cap)`.
    Keeps `max_tokens_cap >= 140` so `[THOUGHT: ...]` headroom never truncates replies.
    """
    ch_id = int(channel_id or 0)
    msg_words = len(re.findall(r"\S+", (trigger_text or "").strip()))
    ema = _CHANNEL_LENGTH_EMA.get(ch_id, float(msg_words or 10))
    blended = 0.5 * float(msg_words) + 0.5 * ema

    if not is_substantive_question and msg_words <= 5 and blended <= 8:
        return (
            "CADENCE BUDGET (BRIEF GREETING/PING): Reply in 4-12 words max (1 quick casual line).",
            150,
        )
    if not is_substantive_question and blended <= 18:
        return (
            "CADENCE BUDGET (CASUAL BANTER): Reply in 1 short sentence (~10-22 words max).",
            180,
        )
    if is_substantive_question:
        return (
            "CADENCE BUDGET (SUBSTANTIVE QUESTION): Give a clear, accurate answer in 2-3 concise sentences max.",
            280,
        )
    return (
        "CADENCE BUDGET (CONVERSATIONAL): Keep it natural and tight (1-2 short sentences, ~12-30 words).",
        210,
    )


def enforce_dynamic_token_budget(
    api_messages: list[dict],
    max_char_budget: int = 14000,
    keep_recent_intact: int = 12,
) -> list[dict]:
    """
    Upgrade #11 — Dynamic Token-Budgeted Context Slicer (~3,500 tokens / 14,000 chars):
    Keeps the system prompt (`api_messages[0]`) and the last `keep_recent_intact` (12)
    messages at 100% fidelity, while middle-compacting or trimming older history turns
    whenever total conversation history exceeds `max_char_budget`.
    """
    if not api_messages or len(api_messages) <= keep_recent_intact + 1:
        return api_messages

    sys_msg = api_messages[0]
    history_turns = api_messages[1:]
    total_chars = sum(len(str(m.get("content", ""))) for m in history_turns)
    if total_chars <= max_char_budget:
        return api_messages

    recent_slice = history_turns[-keep_recent_intact:]
    older_slice = history_turns[:-keep_recent_intact]
    recent_chars = sum(len(str(m.get("content", ""))) for m in recent_slice)
    remaining_budget = max(2400, max_char_budget - recent_chars)

    compacted_older = []
    used_chars = 0
    for m in reversed(older_slice):
        c_str = str(m.get("content", "")).strip()
        if not c_str:
            continue
        if len(c_str) > 260:
            c_str = c_str[:160].rstrip() + " ... " + c_str[-75:].lstrip()
        if used_chars + len(c_str) > remaining_budget:
            break
        m_copy = dict(m)
        m_copy["content"] = c_str
        compacted_older.append(m_copy)
        used_chars += len(c_str)

    compacted_older.reverse()
    return [sys_msg] + compacted_older + recent_slice


def format_message_reactions_footer(reactions_dict: dict | None) -> str:
    """
    Formats an in-place `entry["reactions"] = {"😂": ["Alex", "Cat Bot"]}` dict
    into a single compact footer line for `build_api_messages_from_history`.
    """
    if not reactions_dict or not isinstance(reactions_dict, dict):
        return ""
    parts = []
    for emoji_k, reactors in reactions_dict.items():
        if not emoji_k or not isinstance(reactors, list) or not reactors:
            continue
        clean_names = [str(r).strip() for r in reactors if r and str(r).strip()]
        if clean_names:
            parts.append(f"{emoji_k} ({', '.join(clean_names[:5])})")
    if not parts:
        return ""
    return f"\n[Reactions on this message: {' | '.join(parts[:6])}]"


# ==============================================================================
# 5. IN-PLACE REACTION LEDGER, REUNION RADAR, TTL ARCS & SUBCONSCIOUS TURN
# ==============================================================================
_POSITIVE_REACTION_EMOJIS = frozenset({
    "❤️", "❤", "🧡", "💛", "💚", "💙", "💜", "💖", "💗", "💓", "💞", "💕",
    "😂", "🤣", "😆", "😊", "🥰", "😍", "🔥", "👍", "👏", "🙌", "✨", "⭐",
    "🌟", "💯", "🎉", "🥳", "🤝", "🫶", "😺", "😸", "😻", "🐾", "🐟", "🍵",
})
_NEGATIVE_REACTION_EMOJIS = frozenset({
    "👎", "🖕", "🤮", "🤢", "💩", "🗑️", "😡", "🤬", "🍅",
})
_REACTION_RAPPORT_THROTTLE: dict[tuple[int, str], float] = {}


def update_message_reaction_ledger(
    chat_memory_file: str,
    user_profiles_file: str,
    channel_id: int,
    message_id: int,
    emoji_str: str,
    reactor_name: str,
    is_add: bool = True,
    reactor_is_bot: bool = False,
    my_bot_name: str = "",
) -> bool:
    """
    Atomically updates `entry["reactions"][emoji_str]` inside `chat_memory.json`
    (deduplicated across multi-bot processes). When a human reacts to `my_bot_name`'s
    own message, applies a throttled `+2` or `-3` Affinity micro-nudge!
    """
    if not chat_memory_file or not channel_id or not message_id or not emoji_str or not reactor_name:
        return False

    target_author_holder = {"author_name": "", "changed": False}

    def _mutate_chat(chat_memory: dict) -> dict:
        ch_list = chat_memory.get(channel_id)
        if not isinstance(ch_list, list):
            return chat_memory
        for entry in reversed(ch_list):
            if not isinstance(entry, dict):
                continue
            if entry.get("message_id") == message_id:
                target_author_holder["author_name"] = str(entry.get("author_name", "") or "")
                reactions = entry.get("reactions")
                if not isinstance(reactions, dict):
                    reactions = {}
                bucket = reactions.get(emoji_str)
                if not isinstance(bucket, list):
                    bucket = []
                if is_add:
                    if reactor_name not in bucket:
                        bucket.append(reactor_name)
                        reactions[emoji_str] = bucket[:12]
                        entry["reactions"] = reactions
                        target_author_holder["changed"] = True
                else:
                    if reactor_name in bucket:
                        bucket.remove(reactor_name)
                        if bucket:
                            reactions[emoji_str] = bucket
                        else:
                            reactions.pop(emoji_str, None)
                        entry["reactions"] = reactions
                        target_author_holder["changed"] = True
                break
        return chat_memory

    update_json_file(chat_memory_file, {}, _mutate_chat)

    # Apply throttled +2 / -3 Affinity micro-nudge when a human reacts to this bot's message
    if (
        is_add
        and not reactor_is_bot
        and my_bot_name
        and user_profiles_file
        and target_author_holder["author_name"].strip().lower() == my_bot_name.strip().lower()
    ):
        delta = 0
        if emoji_str in _POSITIVE_REACTION_EMOJIS:
            delta = 2
        elif emoji_str in _NEGATIVE_REACTION_EMOJIS:
            delta = -3
        if delta != 0:
            now_val = time.time()
            if len(_REACTION_RAPPORT_THROTTLE) > 500:
                stale_t = [k for k, ts in _REACTION_RAPPORT_THROTTLE.items() if (now_val - ts) >= 300.0]
                for stk in stale_t:
                    _REACTION_RAPPORT_THROTTLE.pop(stk, None)
            t_key = (int(channel_id), reactor_name.strip().lower())
            last_t = _REACTION_RAPPORT_THROTTLE.get(t_key, 0.0)
            if (now_val - last_t) >= 45.0:
                _REACTION_RAPPORT_THROTTLE[t_key] = now_val
                from memory_and_context import consolidate_and_append_fact, find_canonical_username

                def _mutate_profile(profiles: dict) -> dict:
                    canon = find_canonical_username(reactor_name, profiles, {reactor_name})
                    if canon:
                        facts = profiles.setdefault(canon, [])
                        trend_str = "Warming — Reacted Positively" if delta > 0 else "Cooling — Hostile Reaction"
                        cat_str = f"Reacted with {emoji_str} to {my_bot_name}'s post"
                        consolidate_and_append_fact(
                            f"__RAPPORT_SHIFT__:{delta}|{trend_str}|{cat_str}",
                            facts,
                        )
                    return profiles

                update_json_file(user_profiles_file, {}, _mutate_profile)

    return target_author_holder["changed"]


def record_and_check_user_reunion(
    shared_cache_file: str,
    channel_id: int,
    speaker_name: str,
    is_speaker_bot: bool = False,
    now_ts: float | None = None,
) -> tuple[bool, float]:
    """
    Tracks each human user's last seen timestamp in `shared_image_cache.json`.
    If the user returns after `>= REUNION_ABSENCE_SECONDS` (48 hours), returns
    `(True, absence_seconds)` for all bots responding within a 30-second window on
    that return message, then stamps a cooldown so it only triggers once per reunion.
    """
    if not shared_cache_file or not speaker_name or is_speaker_bot:
        return False, 0.0

    speaker_key = speaker_name.strip().lower()
    now_val = now_ts if now_ts is not None else time.time()
    result_holder = {"is_reunion": False, "gap": 0.0}

    def _mutate(cache: dict) -> dict:
        last_seen_map = cache.setdefault("_user_last_seen_ts", {})
        reunion_active_map = cache.setdefault("_user_reunion_window", {})

        # If another bot already detected this user's reunion within the last 25 seconds,
        # share the same reunion signal for this turn!
        active_info = reunion_active_map.get(speaker_key)
        if isinstance(active_info, dict):
            trig_ts = float(active_info.get("triggered_at", 0.0))
            if (now_val - trig_ts) <= 25.0:
                result_holder["is_reunion"] = True
                result_holder["gap"] = float(active_info.get("gap_seconds", REUNION_ABSENCE_SECONDS))
                last_seen_map[speaker_key] = now_val
                return cache

        prev_ts = last_seen_map.get(speaker_key)
        last_seen_map[speaker_key] = now_val

        if isinstance(prev_ts, (int, float)) and prev_ts > 0:
            gap = now_val - float(prev_ts)
            last_trig = float(active_info.get("triggered_at", 0.0)) if isinstance(active_info, dict) else 0.0
            if gap >= REUNION_ABSENCE_SECONDS and (now_val - last_trig) >= REUNION_COOLDOWN_SECONDS:
                result_holder["is_reunion"] = True
                result_holder["gap"] = gap
                reunion_active_map[speaker_key] = {
                    "triggered_at": now_val,
                    "gap_seconds": round(gap, 1),
                    "channel_id": int(channel_id or 0),
                }
        return cache

    update_json_file(shared_cache_file, {}, _mutate)
    return result_holder["is_reunion"], result_holder["gap"]


BOT_MOOD_BASELINES: dict[str, tuple[float, float]] = {
    "peter": (0.20, 0.25),
    "uwu": (0.35, 0.30),
    "guild": (0.05, -0.10),
    "cat": (0.15, -0.15),
}


def get_bot_mood_baseline(bot_name: str) -> tuple[float, float]:
    """Returns `(mu_valence, mu_arousal)` in [-1.0, 1.0] for the given bot persona."""
    low = (bot_name or "").strip().lower()
    for key, base in BOT_MOOD_BASELINES.items():
        if key in low:
            return base
    return (0.0, 0.0)


def ou_decay_mood(
    v_prev: float,
    a_prev: float,
    dt_secs: float,
    mu_v: float = 0.0,
    mu_a: float = 0.0,
    delta_v: float = 0.0,
    delta_a: float = 0.0,
    tau_v: float = 3600.0,
    tau_a: float = 3600.0,
) -> tuple[float, float]:
    """
    Discrete Ornstein-Uhlenbeck mean reversion over wall-clock `dt_secs`:
      v_new = clip(mu_v + (v_prev - mu_v) * exp(-dt / tau_v) + delta_v, -1.0, 1.0)
    """
    dt = max(0.0, float(dt_secs))
    decay_v = math.exp(-dt / max(1.0, float(tau_v)))
    decay_a = math.exp(-dt / max(1.0, float(tau_a)))
    v_new = max(-1.0, min(1.0, float(mu_v) + (float(v_prev) - float(mu_v)) * decay_v + float(delta_v)))
    a_new = max(-1.0, min(1.0, float(mu_a) + (float(a_prev) - float(mu_a)) * decay_a + float(delta_a)))
    return round(v_new, 4), round(a_new, 4)


def describe_circumplex_mood(valence: float, arousal: float) -> str:
    """Translates continuous 2D `(valence, arousal)` into a brief natural mood cue."""
    v = float(valence)
    a = float(arousal)
    if v >= 0.35:
        return "upbeat and energized" if a >= 0.25 else ("relaxed and warm" if a <= -0.20 else "in a good, easygoing mood")
    if v <= -0.35:
        return "irritated and keyed up" if a >= 0.25 else ("drained and grumpy" if a <= -0.20 else "mildly annoyed")
    if a >= 0.40:
        return "alert and restless"
    if a <= -0.40:
        return "chill and low-energy"
    return "steady and neutral"


def get_and_tick_bot_internal_state(
    shared_cache_file: str,
    channel_id: int,
    bot_name: str,
    tick_ttl: bool = False,
) -> dict:
    """
    Reads (and optionally decays/ticks) the bot's internal carryover state:
    - Continuous 2D Russell Circumplex mood: `valence`, `arousal` in [-1.0, 1.0], `mood_ts`
    - Legacy TTL fields: `mood` (ttl=3), `inner_thought` (ttl=2), `arc_notes` (ttl=8)
    """
    if not shared_cache_file or not bot_name:
        return {}
    ch_id = int(channel_id or 0)
    bot_key = bot_name.strip()
    mu_v, mu_a = get_bot_mood_baseline(bot_key)
    now_val = time.time()

    if not tick_ttl:
        data = load_json_file(shared_cache_file, {})
        all_st = data.get("_bot_internal_state", {})
        if not isinstance(all_st, dict):
            return {}
        ch_st = all_st.get(ch_id) or all_st.get(str(ch_id)) or {}
        st = copy.deepcopy(ch_st.get(bot_key, {}) if isinstance(ch_st, dict) else {})
        if st:
            v_prev = float(st.get("valence", mu_v))
            a_prev = float(st.get("arousal", mu_a))
            m_ts = float(st.get("mood_ts", now_val) or now_val)
            v_dec, a_dec = ou_decay_mood(v_prev, a_prev, max(0.0, now_val - m_ts), mu_v=mu_v, mu_a=mu_a)
            st["valence"] = v_dec
            st["arousal"] = a_dec
        return st

    state_holder = {"state": {}}

    def _mutate(cache: dict) -> dict:
        all_states = cache.setdefault("_bot_internal_state", {})
        ch_states = all_states.get(ch_id)
        if not isinstance(ch_states, dict):
            legacy_ch = all_states.pop(str(ch_id), None)
            ch_states = legacy_ch if isinstance(legacy_ch, dict) else {}
            all_states[ch_id] = ch_states
        b_state = ch_states.get(bot_key)
        if not isinstance(b_state, dict):
            b_state = {}

        v_prev = float(b_state.get("valence", mu_v))
        a_prev = float(b_state.get("arousal", mu_a))
        m_ts = float(b_state.get("mood_ts", now_val) or now_val)
        v_dec, a_dec = ou_decay_mood(v_prev, a_prev, max(0.0, now_val - m_ts), mu_v=mu_v, mu_a=mu_a)
        b_state["valence"] = v_dec
        b_state["arousal"] = a_dec
        b_state["mood_ts"] = now_val

        # Tick mood TTL
        if "mood_ttl" in b_state:
            mood_ttl = int(b_state.get("mood_ttl", 0)) - 1
            if mood_ttl <= 0:
                b_state.pop("mood", None)
                b_state.pop("mood_ttl", None)
            else:
                b_state["mood_ttl"] = mood_ttl

        # Tick inner_thought TTL
        if "thought_ttl" in b_state:
            thought_ttl = int(b_state.get("thought_ttl", 0)) - 1
            if thought_ttl <= 0:
                b_state.pop("inner_thought", None)
                b_state.pop("thought_ttl", None)
            else:
                b_state["thought_ttl"] = thought_ttl

        # Tick rotating character arc_notes TTL (prevents Flanderization!)
        raw_arcs = b_state.get("arc_notes", [])
        kept_arcs = []
        if isinstance(raw_arcs, list):
            for item in raw_arcs:
                if isinstance(item, dict) and item.get("text"):
                    rem = int(item.get("ttl", 1)) - 1
                    if rem > 0:
                        kept_arcs.append({"text": str(item["text"]).strip(), "ttl": rem})
        if kept_arcs:
            b_state["arc_notes"] = kept_arcs[-2:]
        else:
            b_state.pop("arc_notes", None)

        ch_states[bot_key] = b_state
        state_holder["state"] = copy.deepcopy(b_state)
        return cache

    update_json_file(shared_cache_file, {}, _mutate)
    return state_holder["state"]


def synthesize_fallback_inner_thought(bot_reply_text: str, speaker_name: str = "", mood: str = "") -> str:
    """
    Synthesizes a concise in-character inner thought when neither Phase A `[THOUGHT:]`
    nor Phase B `bot_state.inner_thought` was emitted, ensuring the Web-UI Subconscious
    X-Ray stream never displays blank thought cards.
    """
    if not bot_reply_text:
        return f"Keeping an eye on {speaker_name or 'the room'}."
    # Check if the reply has an asterisk stage direction we can turn into subtext
    emote_m = re.search(r"\*([^*\n]{3,65})\*", bot_reply_text)
    cleaned_spoken = re.sub(r"\*[^*]+\*", " ", bot_reply_text)
    cleaned_spoken = re.sub(r"\s+", " ", cleaned_spoken).strip()
    first_sent = re.split(r"(?<=[.!?~])\s+", cleaned_spoken)[0].strip() if cleaned_spoken else ""
    if emote_m and first_sent:
        cand = f"({emote_m.group(1).strip()}) {first_sent}"
    elif first_sent:
        cand = first_sent
    elif emote_m:
        cand = f"*{emote_m.group(1).strip()}* toward {speaker_name or 'the chat'}."
    else:
        cand = bot_reply_text.strip()
    return cand[:155].rstrip() + ("..." if len(cand) > 155 else "")


def save_bot_thought_subtext(
    shared_cache_file: str,
    channel_id: int,
    bot_name: str,
    thought_text: str,
    speaker_name: str = "",
):
    """
    Saves the stripped `[THOUGHT: ...]` inner monologue from Phase A into
    `_bot_internal_state` (`ttl=2` turns) AND immediately appends/updates `_subconscious_xray_log`
    so every bot's `[THOUGHT:]` streams live to the Web-UI X-Ray tab even when multiple bots reply!
    """
    if not shared_cache_file or not bot_name or not thought_text:
        return
    clean_t = thought_text.strip()
    if not clean_t:
        return
    ch_id = int(channel_id or 0)
    bot_key = bot_name.strip()
    now_val = time.time()

    def _mutate(cache: dict) -> dict:
        all_states = cache.setdefault("_bot_internal_state", {})
        ch_states = all_states.get(ch_id)
        if not isinstance(ch_states, dict):
            legacy_ch = all_states.pop(str(ch_id), None)
            ch_states = legacy_ch if isinstance(legacy_ch, dict) else {}
            all_states[ch_id] = ch_states
        b_state = ch_states.setdefault(bot_key, {})
        b_state["inner_thought"] = clean_t[:220]
        b_state["thought_ttl"] = 2
        b_state["updated_at"] = now_val

        room_map = cache.get("_room_state", {})
        room_st = (room_map.get(ch_id) or room_map.get(str(ch_id)) or {}) if isinstance(room_map, dict) else {}
        if not isinstance(room_st, dict):
            room_st = {}
        xray_log = cache.setdefault("_subconscious_xray_log", [])
        if not isinstance(xray_log, list):
            xray_log = []
        xray_log.append({
            "ts": now_val,
            "channel_id": int(channel_id or 0),
            "bot": bot_key,
            "speaker": speaker_name or "User",
            "thought": clean_t[:180],
            "mood": str(b_state.get("mood", "Engaged"))[:50],
            "active_topic": str(room_st.get("active_topic", "Live conversation"))[:70],
            "room_vibe": str(room_st.get("room_vibe", "Active"))[:40],
            "facts_learned": 0,
        })
        cache["_subconscious_xray_log"] = xray_log[-40:]
        return cache

    update_json_file(shared_cache_file, {}, _mutate)


def build_subconscious_context_injection(
    shared_cache_file: str,
    channel_id: int,
    bot_name: str,
    current_speaker: str | None = None,
    is_speaker_bot: bool = False,
) -> tuple[str, list[str]]:
    """
    Builds the Phase 1 Subconscious Context Block for `build_active_user_context_block`:
    - Reunion Radar Alert (`>= 48h` absence)
    - Pre-computed `_room_state` (`active_topic`, `room_vibe`, `pace_guidance`, `active_props`, `exhausted_jokes`)
    - Bot Internal State (`mood` with TTL=3, `inner_thought` with TTL=2, `arc_notes` with TTL=8 framed as 5% flavor)
    - Rolling Episodic Storyline Chapters (`_episodic_chapters`)
    - Optional `[THOUGHT: ...]` inner-monologue instruction
    Returns `(formatted_prompt_block, semantic_tags_list)`.
    """
    if not shared_cache_file:
        return "", []

    cache_data = load_json_file(shared_cache_file, {})
    ch_id = int(channel_id or 0)
    ch_key = str(ch_id)
    room_map = cache_data.get("_room_state", {})
    room_state = (room_map.get(ch_id) or room_map.get(ch_key) or {}) if isinstance(room_map, dict) else {}
    if not isinstance(room_state, dict):
        room_state = {}

    semantic_tags = [
        str(t).strip() for t in (room_state.get("semantic_tags") or []) if t and str(t).strip()
    ]
    bullets = []

    # 1. Reunion Radar check (>= 48h human return)
    if current_speaker and not is_speaker_bot:
        is_reunion, gap_secs = record_and_check_user_reunion(
            shared_cache_file, channel_id, current_speaker, is_speaker_bot=False
        )
        if is_reunion:
            days = max(2, int(round(gap_secs / 86400.0)))
            bullets.append(
                f"- **REUNION RADAR ALERT**: **{current_speaker}** just returned to chat after **{days} days** away! "
                "Briefly welcome them back or acknowledge their return in your signature persona style!"
            )

    # 2. Live Room Blackboard (`_room_state`)
    active_topic = str(room_state.get("active_topic", "") or "").strip()
    room_vibe = str(room_state.get("room_vibe", "") or "").strip()
    pace_guide = str(room_state.get("pace_guidance", "") or "").strip()
    if active_topic or room_vibe:
        topic_part = f"Active Topic: *{active_topic}*" if active_topic else ""
        vibe_part = f"Room Vibe: *{room_vibe}*" if room_vibe else ""
        join_str = " | ".join(p for p in (topic_part, vibe_part) if p)
        bullets.append(f"- **Live Room Blackboard**: {join_str}" + (f" — {pace_guide}" if pace_guide else ""))

    # Shared Physical Room Props Blackboard (Crown Jewel #2 — 5-turn TTL object permanence)
    raw_props = room_state.get("active_props", [])
    if isinstance(raw_props, list) and raw_props:
        prop_strs = [
            str(p.get("item", "")).strip()
            for p in raw_props
            if isinstance(p, dict) and p.get("item") and int(p.get("ttl", 0)) > 0
        ]
        if prop_strs:
            bullets.append(
                f"- **Active Room Props & Scene Objects (Optional Flavor)**: {', '.join(prop_strs[:3])}"
            )

    exhausted = [
        str(x).strip() for x in (room_state.get("exhausted_jokes") or []) if x and str(x).strip()
    ]
    if exhausted:
        bullets.append(
            f"- **Exhausted Bits (DO NOT REPEAT)**: {', '.join(exhausted[:4])} — these jokes are retired for this session."
        )

    # 3. Bot Carryover Mood (2D OU Circumplex), Subtext & TTL Character Arc (Strictly 5% Flavor Only)
    if bot_name:
        all_b_states = cache_data.get("_bot_internal_state", {})
        ch_b_states = (all_b_states.get(ch_id) or all_b_states.get(ch_key) or {}) if isinstance(all_b_states, dict) else {}
        bot_state = ch_b_states.get(bot_name.strip(), {}) if isinstance(ch_b_states, dict) else {}
        mu_v, mu_a = get_bot_mood_baseline(bot_name)
        now_val = time.time()
        v_prev = float(bot_state.get("valence", mu_v)) if isinstance(bot_state, dict) else mu_v
        a_prev = float(bot_state.get("arousal", mu_a)) if isinstance(bot_state, dict) else mu_a
        m_ts = float(bot_state.get("mood_ts", now_val) or now_val) if isinstance(bot_state, dict) else now_val
        v_now, a_now = ou_decay_mood(v_prev, a_prev, max(0.0, now_val - m_ts), mu_v=mu_v, mu_a=mu_a)
        mood_cue = describe_circumplex_mood(v_now, a_now)

        sub_parts = [f"2D Mood State: *{mood_cue}* (v={v_now:+.2f}, a={a_now:+.2f})"]
        if isinstance(bot_state, dict) and bot_state:
            mood_str = str(bot_state.get("mood", "") or "").strip()
            thought_str = str(bot_state.get("inner_thought", "") or "").strip()
            arc_list = [
                str(a.get("text", "")).strip()
                for a in (bot_state.get("arc_notes") or [])
                if isinstance(a, dict) and a.get("text")
            ]
            if mood_str:
                sub_parts.append(f"Carryover Mood: *{mood_str}*")
            if thought_str:
                sub_parts.append(f"Previous Subtext: *\"{thought_str}\"*")
            if arc_list:
                sub_parts.append(f"Recent Mini-Arc: {'; '.join(arc_list[:2])}")
        bullets.append(
            "- **Your Internal Carryover State (5% Subtle Flavor Only — NEVER let this override your core persona bio!)**: "
            + " | ".join(sub_parts)
        )

    # 4. Rolling Episodic Storyline Chapters
    chapters = cache_data.get("_episodic_chapters", {}).get(ch_key, [])
    if isinstance(chapters, list) and chapters:
        recent_ch = chapters[-2:]
        ch_summaries = [
            f"*{c.get('title', 'Session')}*: {c.get('summary', '')}"
            for c in recent_ch
            if isinstance(c, dict) and c.get("summary")
        ]
        if ch_summaries:
            bullets.append(f"- **Recent Server Storyline Chapters**: {' || '.join(ch_summaries)}")

    # 5. Hidden Inner-Monologue Subtext Tag Support
    bullets.append(
        "- **Optional Hidden Subtext (`[THOUGHT: ...]`)**: Before your spoken reply, you may optionally start with a "
        "single-sentence `[THOUGHT: <your brief private in-character motive or subtext>]` tag. It will be stripped automatically before sending to Discord."
    )

    return ("\n" + "\n".join(bullets)) if bullets else "", semantic_tags


def _is_qwen3_thinking_model(model_name: str) -> bool:
    """Returns True for Qwen3 hybrid thinking models (which enable <think> reasoning by default)."""
    low = (model_name or "").strip().lower()
    return "qwen3" in low and "instruct" not in low


def _extract_balanced_json(raw_text: str) -> str | None:
    if not raw_text:
        return None
    # Strip closed <think>...</think> blocks and any unclosed <think> prefix before scanning for JSON
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>[\s\S]*?(?=\{\s*\"user_facts\")", "", cleaned, flags=re.IGNORECASE).strip()
    raw_text = cleaned
    start = raw_text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(raw_text)):
        ch = raw_text[idx]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return raw_text[start : idx + 1]
    return None


async def run_subconscious_cognitive_turn(
    *,
    channel_id: int,
    trigger_message_id: int | str,
    speaker_name: str,
    user_message: str,
    bot_reply_text: str,
    bot_thought_text: str | None = None,
    my_bot_name: str,
    is_speaker_bot: bool = False,
    raw_history: list[dict],
    user_profiles_file: str,
    long_term_memory_file: str,
    general_knowledge_file: str,
    shared_cache_file: str,
    other_bot_names: set[str] | list[str] | None = None,
    api_key: str,
    api_url: str,
    subconscious_model: str | None = None,
) -> dict:
    """
    Phase 1B — Unified Subconscious Cognitive Engine (`Qwen/Qwen3-30B-A3B`):
    Runs asynchronously via `asyncio.create_task` AFTER `channel.send()` (0ms typing latency!).
    - Uses an atomic single-leader lock (`_subconscious_leader_msg[str(trigger_message_id)]`)
      in `shared_image_cache.json` so even if 3 bots reply to the same message in a 50-bot server,
      ONLY 1 shared 30B harvest call runs for room state/lore/user facts, while every responding
      bot ticks its own TTL state and saves its `[THOUGHT:]` subtext!
    """
    ch_id = int(channel_id or 0)
    ch_key = str(ch_id)
    msg_key = str(trigger_message_id or "")

    # 1. Tick this bot's existing TTL state and record any new [THOUGHT:] subtext
    get_and_tick_bot_internal_state(shared_cache_file, channel_id, my_bot_name, tick_ttl=True)
    if bot_thought_text:
        save_bot_thought_subtext(shared_cache_file, channel_id, my_bot_name, bot_thought_text, speaker_name=speaker_name)

    if not api_key or not api_url:
        if shared_cache_file and not bot_thought_text and bot_reply_text:
            fb_t = synthesize_fallback_inner_thought(bot_reply_text, speaker_name=speaker_name)
            save_bot_thought_subtext(shared_cache_file, channel_id, my_bot_name, fb_t, speaker_name=speaker_name)
        return {"status": "non_leader_skipped", "bot": my_bot_name}

    # 2. Claim Single-Leader Lock for this trigger_message_id
    leader_holder = {"is_leader": False}
    now_val = time.time()

    def _claim_leader(cache: dict) -> dict:
        leaders = cache.setdefault("_subconscious_leader_msg", {})
        # Prune old leader claims (> 10 minutes old)
        stale_keys = [k for k, v in leaders.items() if isinstance(v, dict) and (now_val - float(v.get("ts", 0))) > 600.0]
        for k in stale_keys:
            leaders.pop(k, None)

        if msg_key and msg_key not in leaders:
            leaders[msg_key] = {"bot": my_bot_name, "ts": now_val}
            leader_holder["is_leader"] = True
        elif not msg_key:
            leader_holder["is_leader"] = True
        return cache

    if shared_cache_file:
        update_json_file(shared_cache_file, {}, _claim_leader)
    else:
        leader_holder["is_leader"] = True

    if not leader_holder["is_leader"]:
        if shared_cache_file and not bot_thought_text and bot_reply_text:
            fb_t = synthesize_fallback_inner_thought(bot_reply_text, speaker_name=speaker_name)
            save_bot_thought_subtext(shared_cache_file, channel_id, my_bot_name, fb_t, speaker_name=speaker_name)
        return {"status": "non_leader_skipped", "bot": my_bot_name}

    endpoint_label = api_url.rsplit("/", 1)[-1] if api_url else "completions"
    candidate_models = list(getattr(config, "FALLBACK_TEXT_MODELS", [DEFAULT_SUBCONSCIOUS_MODEL]) or [DEFAULT_SUBCONSCIOUS_MODEL])
    if subconscious_model and subconscious_model not in candidate_models:
        candidate_models.insert(0, subconscious_model)
    ranked_sub_models = rank_models_by_ewma_latency(candidate_models, endpoint_label)
    model_to_use = ranked_sub_models[0] if ranked_sub_models else DEFAULT_SUBCONSCIOUS_MODEL

    # Build compact recent transcript (last 8 messages) + velocity metrics
    recent_lines = []
    human_authored_text_by_user: dict[str, list[str]] = {}
    recent_ts = []
    recent_users_set: set[str] = {speaker_name} if speaker_name else set()
    for m in (raw_history or [])[-8:]:
        if not isinstance(m, dict) or m.get("role") == "system":
            continue
        a_name = str(m.get("author_name", "User") or "User").strip()
        recent_users_set.add(a_name)
        c_txt = str(m.get("content", "") or "").strip()
        if c_txt:
            recent_lines.append(f"[{a_name}]: {c_txt[:220]}")
            if not m.get("author_is_bot") and m.get("role") != "assistant":
                human_authored_text_by_user.setdefault(a_name.lower(), []).append(c_txt)
        if isinstance(m.get("timestamp"), (int, float)):
            recent_ts.append(float(m["timestamp"]))

    if speaker_name and user_message and not is_speaker_bot:
        human_authored_text_by_user.setdefault(speaker_name.lower(), []).append(user_message)

    exchange_summary = "\n".join(recent_lines[-6:])
    bot_reply_context = f"\n\nBot's Latest Reply (For Mood & Subtext ONLY — NEVER extract user_facts from claims made by the bot!):\n[{my_bot_name}]: {bot_reply_text[:240]}" if (bot_reply_text and my_bot_name) else ""

    msg_velocity_desc = "steady chat"
    if len(recent_ts) >= 3:
        avg_gap = (recent_ts[-1] - recent_ts[0]) / float(max(1, len(recent_ts) - 1))
        if avg_gap <= 15.0:
            msg_velocity_desc = "rapid-fire banter (<15s/msg)"
        elif avg_gap >= 300.0:
            msg_velocity_desc = "slow/relaxed pace (>5m/msg)"

    # Check if an episodic session chapter should be synthesized
    cache_snapshot = load_json_file(shared_cache_file, {}) if shared_cache_file else {}
    msg_counter_map = cache_snapshot.get("_episodic_msg_counter", {})
    msgs_since_chapter = int(msg_counter_map.get(ch_key, 0)) + 1
    needs_chapter = msgs_since_chapter >= EPISODIC_MIN_SESSION_MSGS

    sub_prompt = (
        "You are the Subconscious Cognitive Engine for a multi-bot Discord server.\n"
        f"Active Responder Bot: {my_bot_name}\n"
        f"Current Speaker: {speaker_name} ({'Fellow Bot' if is_speaker_bot else 'Human Member'})\n"
        f"Message Velocity: {msg_velocity_desc}\n\n"
        f"Recent Exchange:\n{exchange_summary}{bot_reply_context}\n\n"
        "Analyze this exchange and return ONLY a single valid JSON object with these keys:\n"
        "{\n"
        '  "user_facts": [\n'
        '    {"user": "ExactSpeakerName", "fact": "Enduring personal fact or boundary explicitly stated BY that user (NO last names, addresses, emails, phones, cards, or bot-invented claims)", "salience": 75, "category": "CORE|BOUNDARY|PROJECT|PREF|REL|HABIT|OPINION|SITUATIONAL", "action": "ADD|SUPERSEDE"}\n'
        "  ],\n"
        '  "server_lore": [{"fact": "Enduring server event/running lore", "salience": 65}],\n'
        '  "general_facts": [{"fact": "Universal trivia/technical fact", "salience": 60}],\n'
        '  "rapport_updates": [\n'
        '    {"target": "SpeakerOrBotName", "delta": 4, "trend": "Warming Up", "catalyst": "Brief reason (<60 chars)", "vibe_note": "Optional 1-sentence dynamic summary"}\n'
        "  ],\n"
        '  "triadic_events": [\n'
        '    {"actor": "SpeakerName", "target": "ThirdPartyOrBotName", "valence": 1.0}\n'
        "  ],\n"
        '  "receipts": [\n'
        '    {"user": "ExactSpeakerName", "text": "Brief factual mistake/awkward slip-up/annoying moment grounded in user message (<90 chars)", "severity": 1}\n'
        "  ],\n"
        '  "room_state": {\n'
        '    "active_topic": "3-6 word current topic",\n'
        '    "room_vibe": "2-4 word emotional vibe",\n'
        '    "conversational_pace": "rapid|normal|relaxed",\n'
        '    "pace_guidance": "1 short sentence of pacing advice",\n'
        '    "exhausted_jokes": ["any overused gag/word that should be dropped"],\n'
        '    "semantic_tags": ["3 to 6 lowercase topic/domain keywords for RAG"],\n'
        '    "active_props": ["up to 2 physical objects/snacks/items explicitly placed in the room"],\n'
        '    "open_hook": "unresolved user event/goal to check in on later, or empty string"\n'
        "  },\n"
        '  "bot_state": {\n'
        f'    "mood": "2-4 word carryover mood for {my_bot_name}",\n'
        '    "mood_delta": {"valence": 0.0, "arousal": 0.0},\n'
        f'    "inner_thought": "1 concise in-character inner monologue sentence (<130 chars) from {my_bot_name}s perspective reacting to {speaker_name}",\n'
        f'    "arc_note": "Optional temporary character callback (<70 chars) or empty string"\n'
        "  },\n"
        '  "other_bot_mood_nudges": [\n'
        '    {"bot": "OtherBotName", "valence": 0.0, "arousal": 0.0}\n'
        '  ]'
        + (
            ',\n  "episodic_chapter": {"title": "Short Chapter Title (3-6 words)", "summary": "1-2 sentence summary of this session storyline"}\n'
            if needs_chapter
            else "\n"
        )
        + "}\n"
        "STRICT PRIVACY & ATTRIBUTION RULES:\n"
        "1. NEVER extract last names/surnames, street addresses, emails, phone numbers, credit cards, or passwords (first names are fine).\n"
        "2. Only include `user_facts` if the target human user DIRECTLY stated or confirmed that fact in their own message. NEVER extract `user_facts` from claims or nicknames invented by a bot in `Bot's Latest Reply`!\n"
        "3. Always populate `bot_state.inner_thought` with a vivid 1-sentence in-character inner thought from the responder bot's point of view.\n"
        "4. `salience` is 1-100: CORE/BOUNDARY=90-100, PROJECT/PREF/REL=70-89, HABIT/OPINION/LORE=40-69, SITUATIONAL=10-39."
    )

    res = None
    parsed = None
    last_status = "api_skipped"
    last_raw_len = 0
    last_finish_reason = "unknown"
    last_parse_err = None
    attempted_models = 0

    for cand_m in ranked_sub_models:
        if attempted_models >= 2:
            break
        if is_model_circuit_open(f"{endpoint_label}:{cand_m}") and len(ranked_sub_models) > 1:
            continue
        attempted_models += 1
        model_to_use = cand_m
        is_thinking_m = _is_qwen3_thinking_model(model_to_use)
        user_msg_content = f"{sub_prompt}\n/no_think" if is_thinking_m else sub_prompt
        payload = {
            "model": model_to_use,
            "messages": [
                {"role": "system", "content": "Output ONLY a single valid JSON object. Do NOT output <think> tags or markdown prose."},
                {"role": "user", "content": user_msg_content},
            ],
            "temperature": 0.15,
            "max_tokens": 900,
            "response_format": {"type": "json_object"},
        }
        if is_thinking_m:
            payload["reasoning_effort"] = "none"

        res = await post_with_backoff(
            api_url,
            headers={"Authorization": f"Bearer {api_key}"},
            json_payload=payload,
            timeout=(6, 14),
            max_retries=1,
            bot_name=f"{my_bot_name}:Subconscious",
        )
        # Compatibility fallback if a non-DeepInfra OpenAI-compatible proxy rejects optional params
        if res is not None and res.status_code in (400, 422):
            compat_payload = {k: v for k, v in payload.items() if k not in ("reasoning_effort", "response_format")}
            res = await post_with_backoff(
                api_url,
                headers={"Authorization": f"Bearer {api_key}"},
                json_payload=compat_payload,
                timeout=(6, 14),
                max_retries=1,
                bot_name=f"{my_bot_name}:Subconscious",
            )

        if not res or res.status_code != 200:
            last_status = "api_skipped"
            continue

        try:
            body = res.json()
            choices = body.get("choices") if isinstance(body, dict) else None
            first_choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            msg_obj = first_choice.get("message") if isinstance(first_choice.get("message"), dict) else {}
            raw_content = str(msg_obj.get("content") or "").strip()
            last_raw_len = len(raw_content)
            last_finish_reason = str(first_choice.get("finish_reason") or "unknown")
            json_str = _extract_balanced_json(raw_content)
            if not json_str:
                last_status = "no_json"
                if raw_content:
                    # Non-empty truncated/non-JSON output was counted as HTTP 200 success by post_with_backoff
                    record_model_outcome(f"{endpoint_label}:{model_to_use}", success=False)
                continue
            cand_parsed = json.loads(json_str)
            if not isinstance(cand_parsed, dict):
                last_status = "no_json"
                record_model_outcome(f"{endpoint_label}:{model_to_use}", success=False)
                continue
            parsed = cand_parsed
            break
        except Exception as e:
            last_status = "parse_error"
            last_parse_err = e
            record_model_outcome(f"{endpoint_label}:{model_to_use}", success=False)
            continue

    if parsed is None:
        if last_status == "api_skipped":
            st_code = getattr(res, "status_code", "TIMEOUT")
            print(f"[{my_bot_name}] [SUBCONSCIOUS API WARN] Model '{model_to_use}' returned {st_code}")
        elif last_status == "no_json":
            print(
                f"[{my_bot_name}] [SUBCONSCIOUS JSON WARN] No balanced JSON found in output "
                f"from '{model_to_use}' ({last_raw_len} chars, finish_reason={last_finish_reason})"
            )
        else:
            print(f"[{my_bot_name}] [SUBCONSCIOUS PARSE WARN] Model '{model_to_use}': {last_parse_err}")
        if shared_cache_file and not bot_thought_text and bot_reply_text:
            fb_t = synthesize_fallback_inner_thought(bot_reply_text, speaker_name=speaker_name)
            save_bot_thought_subtext(shared_cache_file, channel_id, my_bot_name, fb_t, speaker_name=speaker_name)
        return {"status": last_status, "bot": my_bot_name}

    # Lazy import from memory_and_context to avoid circular imports at module load time
    from memory_and_context import (
        consolidate_and_append_fact,
        find_canonical_username,
        is_misattributed_hearsay,
        route_server_vs_general_facts,
        is_duplicate_fact,
        get_user_affinity_score,
    )

    # 3. Apply User Facts, Supersedes, Receipts, Triadic Events & Rapport Updates to `user_profiles.json`
    raw_u_facts = parsed.get("user_facts") or []
    raw_rapport = parsed.get("rapport_updates") or []
    raw_triadic = parsed.get("triadic_events") or []
    raw_receipts = parsed.get("receipts") or []
    if (raw_u_facts or raw_rapport or raw_triadic or raw_receipts) and user_profiles_file:
        def _mutate_profiles(profiles: dict) -> dict:
            for item in raw_u_facts:
                if not isinstance(item, dict):
                    continue
                u_raw = str(item.get("user", "") or "").strip()
                f_raw = str(item.get("fact", "") or "").strip().rstrip(".")
                if not u_raw or not f_raw:
                    continue
                canon_u = find_canonical_username(u_raw, profiles, recent_users_set)
                if not canon_u or canon_u.lower() == my_bot_name.lower():
                    continue
                if is_misattributed_hearsay(f_raw, canon_u, speaker_name, user_message):
                    continue
                u_authored_blobs = human_authored_text_by_user.get(canon_u.lower()) or human_authored_text_by_user.get(u_raw.lower()) or []
                if not is_speaker_bot and canon_u.lower() == speaker_name.lower() and user_message:
                    u_authored_blobs = list(u_authored_blobs) + [user_message]
                u_authored_tokens = set(_tokenize_bm25(" ".join(u_authored_blobs)))
                f_tokens = set(_tokenize_bm25(f_raw))
                if not f_tokens or not u_authored_tokens or len(f_tokens & u_authored_tokens) == 0:
                    print(f"[{my_bot_name}] [SUBCONSCIOUS FILTER] Blocked ungrounded/bot-induced fact for {canon_u}: '{f_raw}'")
                    continue
                safe_f = sanitize_or_reject_sensitive_pii(f_raw)
                if not safe_f:
                    continue
                try:
                    sal = int(item.get("salience", 68) or 68)
                except (ValueError, TypeError):
                    sal = 68
                cat = str(item.get("category", "GEN") or "GEN").strip().upper()
                fact_action = str(item.get("action", "ADD") or "ADD").strip().upper()
                packed_f = pack_salience_fact(safe_f, salience=sal, category=cat)
                u_list = profiles.setdefault(canon_u, [])
                consolidate_and_append_fact(packed_f, u_list, action=fact_action)

            rel_meta_root = profiles.setdefault("_rel_meta", {})
            if not isinstance(rel_meta_root, dict):
                rel_meta_root = {}
                profiles["_rel_meta"] = rel_meta_root

            for rec in raw_receipts:
                if not isinstance(rec, dict):
                    continue
                r_user = str(rec.get("user", "") or "").strip()
                r_txt = str(rec.get("text", "") or "").strip().rstrip(".")
                if not r_user or not r_txt or len(r_txt) < 6:
                    continue
                canon_r = find_canonical_username(r_user, profiles, recent_users_set)
                if not canon_r or canon_r.lower() == my_bot_name.lower():
                    continue
                u_blobs = human_authored_text_by_user.get(canon_r.lower()) or human_authored_text_by_user.get(r_user.lower()) or []
                if not is_speaker_bot and canon_r.lower() == speaker_name.lower() and user_message:
                    u_blobs = list(u_blobs) + [user_message]
                if not (set(_tokenize_bm25(r_txt)) & set(_tokenize_bm25(" ".join(u_blobs)))):
                    continue
                safe_r = sanitize_or_reject_sensitive_pii(r_txt)
                if not safe_r:
                    continue
                try:
                    sev = max(1, min(3, int(rec.get("severity", 1) or 1)))
                except (ValueError, TypeError):
                    sev = 1
                u_meta = rel_meta_root.setdefault(canon_r, {})
                if not isinstance(u_meta, dict):
                    u_meta = {}
                    rel_meta_root[canon_r] = u_meta
                rec_list = u_meta.setdefault("receipts", [])
                if not isinstance(rec_list, list):
                    rec_list = []
                if not any(safe_r.lower() == str(x.get("text", "")).lower() for x in rec_list if isinstance(x, dict)):
                    rec_list.append({"text": safe_r[:95], "ts": now_val, "severity": sev, "used_count": 0})
                u_meta["receipts"] = rec_list[-5:]

            for t_ev in raw_triadic:
                if not isinstance(t_ev, dict):
                    continue
                actor = str(t_ev.get("actor", "") or "").strip()
                target = str(t_ev.get("target", "") or "").strip()
                try:
                    t_val = max(-1.5, min(1.5, float(t_ev.get("valence", 0.0) or 0.0)))
                except (ValueError, TypeError):
                    t_val = 0.0
                if not actor or not target or abs(t_val) < 0.05:
                    continue
                canon_actor = find_canonical_username(actor, profiles, recent_users_set | set(other_bot_names or []))
                canon_target = find_canonical_username(target, profiles, recent_users_set | set(other_bot_names or []))
                if not canon_actor or not canon_target or canon_actor.lower() == my_bot_name.lower():
                    continue
                w_bot_to_b = get_user_affinity_score(profiles, canon_target)
                h_delta = compute_heider_triadic_balance_delta(w_bot_to_b, t_val)
                if h_delta != 0:
                    u_list = profiles.setdefault(canon_actor, [])
                    h_trend = "Warming — Shared Bond" if h_delta > 0 else "Cooling — Triadic Friction"
                    consolidate_and_append_fact(
                        f"__RAPPORT_SHIFT__:{h_delta}|{h_trend}|Heider balance via {canon_target}",
                        u_list,
                        rel_meta_dict=rel_meta_root.setdefault(canon_actor, {}),
                        channel_id=channel_id,
                        target_name=canon_actor,
                    )

            for r_item in raw_rapport:
                if not isinstance(r_item, dict):
                    continue
                t_raw = str(r_item.get("target", "") or "").strip()
                if not t_raw:
                    continue
                canon_t = find_canonical_username(t_raw, profiles, recent_users_set | set(other_bot_names or []))
                if not canon_t or canon_t.lower() == my_bot_name.lower():
                    continue
                try:
                    r_delta = max(-15, min(15, int(r_item.get("delta", 0))))
                except (ValueError, TypeError):
                    r_delta = 0
                vibe_note = sanitize_or_reject_sensitive_pii(str(r_item.get("vibe_note", "") or "").strip()[:110]) or ""
                u_meta = rel_meta_root.setdefault(canon_t, {})
                if vibe_note:
                    u_meta["vibe_note"] = vibe_note
                if r_delta == 0:
                    continue
                r_trend = str(r_item.get("trend", "Steady") or "Steady").strip()[:40]
                r_cat = sanitize_or_reject_sensitive_pii(str(r_item.get("catalyst", "") or "").strip()[:75]) or ""
                u_list = profiles.setdefault(canon_t, [])
                consolidate_and_append_fact(
                    f"__RAPPORT_SHIFT__:{r_delta}|{r_trend}|{r_cat}",
                    u_list,
                    rel_meta_dict=u_meta,
                    channel_id=channel_id,
                    target_name=canon_t,
                )
            return profiles

        update_json_file(user_profiles_file, {}, _mutate_profiles)

    # 4. Route & Save Server Lore and General Knowledge Facts
    raw_srv = [
        str(x.get("fact", "") if isinstance(x, dict) else x).strip()
        for x in (parsed.get("server_lore") or [])
        if x
    ]
    raw_gen = [
        str(x.get("fact", "") if isinstance(x, dict) else x).strip()
        for x in (parsed.get("general_facts") or [])
        if x
    ]
    if raw_srv or raw_gen:
        routed_srv, routed_gen = route_server_vs_general_facts(
            raw_srv, raw_gen, recent_users_set, set(other_bot_names or []), my_bot_name
        )
        if routed_srv and long_term_memory_file:
            def _mutate_ltm(ltm: list) -> list:
                if not isinstance(ltm, list):
                    ltm = []
                plain_existing = [unpack_salience_fact(str(x))["text"] for x in ltm]
                for sf in routed_srv:
                    safe_sf = sanitize_or_reject_sensitive_pii(sf)
                    if safe_sf and not is_duplicate_fact(safe_sf, plain_existing, threshold=0.62):
                        ltm.append(pack_salience_fact(safe_sf, salience=65, category="LORE"))
                        plain_existing.append(safe_sf)
                return evict_lowest_retention_facts(ltm, max_items=120)

            update_json_file(long_term_memory_file, [], _mutate_ltm)

        if routed_gen and general_knowledge_file:
            def _mutate_gen(gk: list) -> list:
                if not isinstance(gk, list):
                    gk = []
                plain_existing = [unpack_salience_fact(str(x))["text"] for x in gk]
                for gf in routed_gen:
                    safe_gf = sanitize_or_reject_sensitive_pii(gf)
                    if safe_gf and not is_duplicate_fact(safe_gf, plain_existing, threshold=0.62):
                        gk.append(pack_salience_fact(safe_gf, salience=62, category="GEN"))
                        plain_existing.append(safe_gf)
                return evict_lowest_retention_facts(gk, max_items=120)

            update_json_file(general_knowledge_file, [], _mutate_gen)

    # 5. Update Shared `_room_state`, `_bot_internal_state`, and `_episodic_chapters`
    if shared_cache_file:
        def _mutate_shared(cache: dict) -> dict:
            # Room State Blackboard + 5-turn TTL Room Props
            r_in = parsed.get("room_state")
            if isinstance(r_in, dict):
                room_map = cache.setdefault("_room_state", {})
                cur_room = room_map.get(ch_id)
                if not isinstance(cur_room, dict):
                    legacy_r = room_map.pop(ch_key, None)
                    cur_room = legacy_r if isinstance(legacy_r, dict) else {}

                # Tick existing props TTL (5 turns) and merge any new props
                existing_props = cur_room.get("active_props", [])
                kept_props: list[dict] = []
                if isinstance(existing_props, list):
                    for p in existing_props:
                        if isinstance(p, dict) and p.get("item"):
                            rem_ttl = int(p.get("ttl", 1)) - 1
                            if rem_ttl > 0:
                                kept_props.append({"item": str(p["item"]).strip(), "ttl": rem_ttl})
                for new_p in (r_in.get("active_props") or []):
                    p_str = str(new_p.get("item", "") if isinstance(new_p, dict) else new_p).strip()
                    if p_str and not any(p_str.lower() == kp["item"].lower() for kp in kept_props):
                        kept_props.append({"item": p_str[:65], "ttl": 5})

                cur_room.update({
                    "active_topic": str(r_in.get("active_topic", "") or "")[:80],
                    "room_vibe": str(r_in.get("room_vibe", "") or "")[:50],
                    "conversational_pace": str(r_in.get("conversational_pace", "normal") or "normal")[:24],
                    "pace_guidance": str(r_in.get("pace_guidance", "") or "")[:140],
                    "exhausted_jokes": [
                        str(x).strip()[:45] for x in (r_in.get("exhausted_jokes") or []) if x
                    ][:6],
                    "semantic_tags": [
                        str(x).strip().lower()[:30] for x in (r_in.get("semantic_tags") or []) if x
                    ][:8],
                    "active_props": kept_props[-3:],
                    "updated_at": now_val,
                })
                open_hook = str(r_in.get("open_hook", "") or "").strip()
                if open_hook:
                    cur_room["open_hook"] = {
                        "speaker": speaker_name,
                        "hook": open_hook[:120],
                        "ts": now_val,
                    }
                room_map[ch_id] = cur_room

            # Bot Internal State (TTL Mood, Inner Thought & Rotating Character Arc Note)
            b_in = parsed.get("bot_state") if isinstance(parsed.get("bot_state"), dict) else {}
            effective_thought = (
                (bot_thought_text or "").strip()
                or str(b_in.get("inner_thought", "") or "").strip()
                or synthesize_fallback_inner_thought(bot_reply_text, speaker_name=speaker_name)
            )[:180]
            if my_bot_name:
                all_b = cache.setdefault("_bot_internal_state", {})
                ch_b = all_b.get(ch_id)
                if not isinstance(ch_b, dict):
                    legacy_b = all_b.pop(ch_key, None)
                    ch_b = legacy_b if isinstance(legacy_b, dict) else {}
                    all_b[ch_id] = ch_b
                b_st = ch_b.setdefault(my_bot_name.strip(), {})
                mu_v, mu_a = get_bot_mood_baseline(my_bot_name)
                md = b_in.get("mood_delta") if isinstance(b_in.get("mood_delta"), dict) else {}
                try:
                    dv = max(-0.4, min(0.4, float(md.get("valence", 0.0) or 0.0)))
                except (ValueError, TypeError):
                    dv = 0.0
                try:
                    da = max(-0.4, min(0.4, float(md.get("arousal", 0.0) or 0.0)))
                except (ValueError, TypeError):
                    da = 0.0
                v_prev = float(b_st.get("valence", mu_v))
                a_prev = float(b_st.get("arousal", mu_a))
                m_ts = float(b_st.get("mood_ts", now_val) or now_val)
                v_new, a_new = ou_decay_mood(
                    v_prev, a_prev, max(0.0, now_val - m_ts),
                    mu_v=mu_v, mu_a=mu_a, delta_v=dv, delta_a=da,
                )
                b_st["valence"] = v_new
                b_st["arousal"] = a_new
                b_st["mood_ts"] = now_val

                mood_val = str(b_in.get("mood", "") or "").strip()
                if mood_val:
                    b_st["mood"] = mood_val[:60]
                    b_st["mood_ttl"] = 3
                if effective_thought:
                    b_st["inner_thought"] = effective_thought
                    b_st["thought_ttl"] = 2
                arc_val = str(b_in.get("arc_note", "") or "").strip()
                if arc_val:
                    arcs = b_st.get("arc_notes", [])
                    if not isinstance(arcs, list):
                        arcs = []
                    if not any(arc_val.lower() in str(a.get("text", "")).lower() for a in arcs if isinstance(a, dict)):
                        arcs.append({"text": arc_val[:85], "ttl": 8})
                    b_st["arc_notes"] = arcs[-2:]
                b_st["updated_at"] = now_val

                # Sync non-leader bots via lightweight leader nudges + deterministic OU decay tick
                nudges_by_bot: dict[str, tuple[float, float]] = {}
                for n_item in (parsed.get("other_bot_mood_nudges") or []):
                    if isinstance(n_item, dict) and n_item.get("bot"):
                        try:
                            nv = max(-0.3, min(0.3, float(n_item.get("valence", 0.0) or 0.0)))
                            na = max(-0.3, min(0.3, float(n_item.get("arousal", 0.0) or 0.0)))
                            nudges_by_bot[str(n_item["bot"]).strip().lower()] = (nv, na)
                        except (ValueError, TypeError):
                            pass
                for ob_name in (other_bot_names or []):
                    ob_clean = str(ob_name or "").strip()
                    if not ob_clean or ob_clean.lower() == my_bot_name.strip().lower():
                        continue
                    ob_st = ch_b.setdefault(ob_clean, {})
                    ob_mu_v, ob_mu_a = get_bot_mood_baseline(ob_clean)
                    ob_dv, ob_da = nudges_by_bot.get(ob_clean.lower(), (0.0, 0.0))
                    ob_vp = float(ob_st.get("valence", ob_mu_v))
                    ob_ap = float(ob_st.get("arousal", ob_mu_a))
                    ob_ts = float(ob_st.get("mood_ts", now_val) or now_val)
                    ob_vn, ob_an = ou_decay_mood(
                        ob_vp, ob_ap, max(0.0, now_val - ob_ts),
                        mu_v=ob_mu_v, mu_a=ob_mu_a, delta_v=ob_dv, delta_a=ob_da,
                    )
                    ob_st["valence"] = ob_vn
                    ob_st["arousal"] = ob_an
                    ob_st["mood_ts"] = now_val
                    ob_st["updated_at"] = now_val

            # Episodic Session Chapters
            cnt_map = cache.setdefault("_episodic_msg_counter", {})
            cur_ep_cnt = int(cnt_map.get(ch_key, 0) or 0) + 1
            ep_in = parsed.get("episodic_chapter")
            if needs_chapter and isinstance(ep_in, dict) and ep_in.get("summary"):
                ch_map = cache.setdefault("_episodic_chapters", {})
                ch_list = ch_map.setdefault(ch_key, [])
                if not isinstance(ch_list, list):
                    ch_list = []
                ch_list.append({
                    "title": str(ep_in.get("title", "Server Session") or "Server Session").strip()[:65],
                    "summary": str(ep_in.get("summary", "")).strip()[:240],
                    "date": _today_utc_str(),
                    "timestamp": now_val,
                })
                ch_map[ch_key] = ch_list[-MAX_EPISODIC_CHAPTERS:]
                cnt_map[ch_key] = 0
            else:
                cnt_map[ch_key] = cur_ep_cnt

            # Save or enrich latest Subconscious X-Ray telemetry entry for `orchestrator.py` Web-UI
            xray_log = cache.setdefault("_subconscious_xray_log", [])
            if not isinstance(xray_log, list):
                xray_log = []
            new_x_entry = {
                "ts": now_val,
                "channel_id": int(channel_id or 0),
                "bot": my_bot_name,
                "speaker": speaker_name,
                "thought": effective_thought,
                "mood": str(b_in.get("mood", "") or "Engaged")[:50],
                "active_topic": str((parsed.get("room_state") or {}).get("active_topic", "") or "Live conversation")[:70],
                "room_vibe": str((parsed.get("room_state") or {}).get("room_vibe", "") or "Active")[:40],
                "facts_learned": len(raw_u_facts) + len(raw_srv) + len(raw_gen),
            }
            if xray_log and isinstance(xray_log[-1], dict) and xray_log[-1].get("bot") == my_bot_name and (now_val - float(xray_log[-1].get("ts", 0))) < 15.0:
                xray_log[-1].update(new_x_entry)
            else:
                xray_log.append(new_x_entry)
            cache["_subconscious_xray_log"] = xray_log[-40:]
            return cache

        update_json_file(shared_cache_file, {}, _mutate_shared)

    return {"status": "ok", "bot": my_bot_name, "parsed": parsed}
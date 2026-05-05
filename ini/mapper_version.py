"""
LCSH + book recommender mapper

What this version adds compared with v0.2:
1. Accepts TXT or CSV keyword input
2. Broadens normalization for STEM + humanities/social sciences
3. Uses LCSH suggest to map user keywords to Library of Congress Subject Headings
4. Adds manual synonym / alias support for better matching
5. Recommends books using Open Library subject/search APIs
6. Writes a richer CSV with matched heading + top recommended books
7. [NEW v0.3] A->B->C->D fallback chain for non-matching keywords:
      A = direct LCSH suggest on keyword + aliases (original behavior)
      B = suffix stripping ("X studies" -> "X", "X science" -> "X")
      C = head-word extraction (last or most significant noun in phrase)
      D = parent-term map (curated broader concept fallback)
   The `fallback_level` column records which stage matched (A/B/C/D/none).

Install:
    pip install requests rapidfuzz pandas

Usage:
    python lcsh_book_mapper.py keywords.txt output.csv
    python lcsh_book_mapper.py keywords.csv output.csv --column keyword
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from rapidfuzz import fuzz

# -----------------------------
# Config
# -----------------------------
IDLOC_SUGGEST = "https://id.loc.gov/authorities/subjects/suggest/"
OPENLIB_SUBJECTS = "https://openlibrary.org/subjects/{slug}.json"
OPENLIB_SEARCH = "https://openlibrary.org/search.json"

USER_AGENT = "lcsh-book-mapper/0.3"
REQUEST_TIMEOUT = 20
SLEEP_BETWEEN_CALLS_SEC = 0.15
TOP_N_CANDIDATES = 10
MIN_SCORE_THRESHOLD = 72
DEFAULT_BOOK_LIMIT = 5

GOOGLE_BOOKS_VOLUMES = "https://www.googleapis.com/books/v1/volumes"

# Local noise / metadata terms you may want to skip
ADMIN_OR_NOISE = {
    "free", "offered", "purchased", "purchasing", "vendor",
    "incentive", "priorities", "need to know", "resource",
    "resources", "institution", "titles", "comparison",
    "method", "methods", "work",
}

# Common expansions / normalization tweaks
EXPANSIONS = {
    "oer": "open educational resources",
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "hci": "human computer interaction",
    "ux": "user experience",
    "ui": "user interface",
    "ir": "information retrieval",
    "um": "university of mississippi",
    "cs": "computer science",
    "eng": "engineering",
    "soc sci": "social sciences",
}

# Manual aliases to improve subject-heading matching
ALIASES: Dict[str, List[str]] = {
    "heart failure": ["cardiology", "ventricular dysfunction", "cardiac failure"],
    "internal medicine": ["medicine"],
    "medicine": ["medical care", "medical sciences"],
    "psychiatry": ["mental health", "psychiatric medicine"],
    "biology": ["life sciences"],
    "chemistry": ["chemical sciences"],
    "materials science": ["materials", "engineering materials"],
    "drug delivery": ["drug delivery systems", "pharmaceutical technology"],
    "3d printing": ["additive manufacturing"],
    "computer science": ["computing"],
    "artificial intelligence": ["machine learning", "intelligent systems"],
    "human computer interaction": ["user interfaces", "interaction design"],
    "digital humanities": ["humanities computing"],
    "history": ["historical studies"],
    "literature": ["literary studies"],
    "philosophy": ["philosophical thought"],
    "ethics": ["moral philosophy"],
    "political science": ["politics", "government"],
    "international relations": ["world politics"],
    "sociology": ["social structure", "social systems"],
    "anthropology": ["cultural anthropology", "ethnology"],
    "linguistics": ["language", "language and languages"],
    "religious studies": ["religion"],
    "art history": ["arts", "visual culture"],
    "gender studies": ["women's studies", "sex role"],
    "media studies": ["mass media", "communication"],
    "education": ["teaching", "learning", "pedagogy"],
    "curriculum studies": ["curriculum planning"],
    "public policy": ["policy sciences"],
    "law": ["legal studies"],
    "human rights": ["civil rights"],
    "economics": ["economic theory"],
    "finance": ["financial economics"],
    "marketing": ["markets", "consumer behavior"],
    "entrepreneurship": ["new business enterprises"],
    "communication studies": ["communication"],
    "environmental humanities": ["environmental studies"],
    "urban studies": ["cities and towns"],
}

# Simple LCC hints
KNOWN_LCSH_TO_LCC = {
    "information literacy": ["ZA"],
    "library science": ["Z"],
    "libraries": ["Z"],
    "library instruction": ["ZA"],
    "bibliometrics": ["Z"],
    "scientometrics": ["Z"],
    "higher education": ["LB"],
    "curriculum": ["LB"],
    "pedagogy": ["LB"],
    "open educational resources": ["LB"],
    "computer security": ["QA", "TK"],
    "computer networks": ["TK", "QA"],
    "world wide web": ["TK", "QA"],
    "copyright": ["K"],
    "intellectual property": ["K"],
    "economics": ["HB"],
    "microeconomics": ["HB"],
    "political science": ["J"],
    "psychology": ["BF"],
    "sociology": ["HM"],
    "philosophy": ["B"],
    "history": ["D"],
    "literature": ["PN"],
    "linguistics": ["P"],
    "religion": ["BL"],
    "education": ["L"],
    "art": ["N"],
    "music": ["M"],
    "law": ["K"],
    "anthropology": ["GN"],
}

# -----------------------------------------------------------------
# [NEW v0.3] Fallback chain configuration
# -----------------------------------------------------------------

# B: suffixes to strip before retrying LCSH
# Order matters — longer/more-specific patterns first
STRIP_SUFFIXES = [
    " studies",
    " science",
    " sciences",
    " research",
    " theory",
    " analysis",
    " methodology",
    " methods",
    " education",
    " management",
    " policy",
    " law",
]

# C: adjective prefixes commonly prepended to a base discipline.
# Strip these to recover the head noun for LCSH lookup.
STRIP_PREFIXES = [
    "ancient ", "modern ", "contemporary ", "classical ", "critical ",
    "applied ", "theoretical ", "comparative ", "computational ",
    "cultural ", "digital ", "environmental ", "global ", "historical ",
    "interdisciplinary ", "international ", "postcolonial ", "postmodern ",
    "quantitative ", "qualitative ", "structural ", "visual ", "cognitive ", "evolutionary ", "experimental ",
    "narrative ", "new ", "political ", "social ", "urban ",
]

SEMANTIC_PREFIXES = {
    "behavioral", "cognitive", "computational",
    "quantitative", "qualitative",
    "political", "social",
}

WEAK_PREFIXES = {
    "modern", "ancient", "contemporary",
    "new", "historical", "global",
}

# D: curated parent-term map for keywords that resist suffix/prefix stripping.
# Maps normalized keyword -> broader LCSH-friendly term to try.
PARENT_TERMS: Dict[str, str] = {
    "ai ethics": "ethics",
    "data ethics": "ethics",
    "bioethics": "ethics",
    "research ethics": "ethics",
    "behavioral science": "psychology",
    "business administration": "management",
    "chromatography": "chemistry",
    "computational social science": "social sciences",
    "cyber law": "law",
    "diabetes mellitus": "medicine",
    "epistemology": "philosophy",
    "ethnography": "anthropology",
    "global health": "public health",
    "learning sciences": "education",
    "migration studies": "emigration and immigration",
    "narrative studies": "literature",
    "postcolonial studies": "postcolonialism",
    "science and technology studies": "technology and civilization",
    "social theory": "sociology",
    "statistical analysis": "mathematical statistics",
    "survey methodology": "social surveys",
    "sustainability studies": "sustainability",
    "technology adoption": "technological innovations",
    "visual arts": "arts",
    # extras that commonly fail fuzzy matching
    "ancient history": "history ancient",
    "modern history": "history modern",
    "cultural history": "history",
}


# -----------------------------
# Models
# -----------------------------
@dataclass
class Candidate:
    label: str
    uri: str
    score: int
    matched_via: str


@dataclass
class Book:
    title: str
    authors: str
    first_publish_year: Optional[int]
    edition_count: Optional[int]
    work_key: Optional[str]
    source_method: str


@dataclass
class Result:
    keyword_raw: str
    keyword_norm: str
    keyword_type: str
    search_variants: str
    lcsh_label: Optional[str]
    lcsh_uri: Optional[str]
    lcsh_score: Optional[int]
    lcc_letters: Optional[str]
    recommended_book_1: Optional[str]
    recommended_book_2: Optional[str]
    recommended_book_3: Optional[str]
    recommended_book_4: Optional[str]
    recommended_book_5: Optional[str]
    recommendation_source: Optional[str]
    fallback_level: str   # A / B / C / D / none
    reason: str


# -----------------------------
# Helpers
# -----------------------------
def http_get_json(url: str, *, params: Optional[dict] = None) -> dict | list:
    headers = {"User-Agent": USER_AGENT}
    r = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.json()


def normalize_keyword(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[\(\)\[\]\{\}]", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^\w\s\-\/]", " ", s)
    s = s.replace("/", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if s in EXPANSIONS:
        s = EXPANSIONS[s]
    return s


def slugify_subject(s: str) -> str:
    s = normalize_keyword(s)
    s = s.replace(" ", "_")
    return s


def classify_keyword(norm: str) -> str:
    if not norm or len(norm) < 3:
        return "NOISE"
    if norm in ADMIN_OR_NOISE:
        return "ADMIN"
    if norm in {"traditional", "general", "other"}:
        return "NOISE"
    if "university of mississippi" in norm:
        return "GEO_ORG"
    if norm in {"library", "libraries"}:
        return "TOPIC"
    return "TOPIC"


def build_search_variants(keyword_norm: str) -> List[str]:
    variants = [keyword_norm]

    if keyword_norm in ALIASES:
        variants.extend(ALIASES[keyword_norm])

    for canonical, alias_list in ALIASES.items():
        if keyword_norm in alias_list:
            variants.append(canonical)

    deduped: List[str] = []
    seen: set = set()
    for item in variants:
        item_n = normalize_keyword(item)
        if item_n and item_n not in seen:
            seen.add(item_n)
            deduped.append(item_n)
    return deduped


# -----------------------------------------------------------------
# [NEW v0.3] Fallback term generators  (B, C, D)
# -----------------------------------------------------------------

def fallback_B_strip_suffix(keyword_norm: str) -> Optional[str]:
    """Strip common trailing words like 'studies', 'science', 'research'."""
    for suffix in STRIP_SUFFIXES:
        if keyword_norm.endswith(suffix):
            candidate = keyword_norm[: -len(suffix)].strip()
            if len(candidate) >= 3:
                return candidate
    return None


def fallback_C_strip_prefix(keyword_norm: str) -> Optional[str]:
    parts = keyword_norm.split()
    if len(parts) < 2:
        return None

    first = parts[0]

    # Do not strip meaningful semantic prefixes
    if first in SEMANTIC_PREFIXES:
        return None

    # Only strip weak/contextual prefixes
    if first in WEAK_PREFIXES:
        candidate = " ".join(parts[1:]).strip()
        return candidate if len(candidate) >= 3 else None

    return None


def fallback_D_parent_term(keyword_norm: str) -> Optional[str]:
    """Look up a curated broader/parent concept."""
    return PARENT_TERMS.get(keyword_norm)


# -----------------------------
# LCSH lookup
# -----------------------------
def lcsh_suggest(query: str) -> List[Tuple[str, str]]:
    data = http_get_json(IDLOC_SUGGEST, params={"q": query})
    if not isinstance(data, list) or len(data) < 3:
        return []
    labels = data[1] or []
    uris = data[2] or []
    pairs = []
    for label, uri in zip(labels, uris):
        if isinstance(label, str) and isinstance(uri, str):
            pairs.append((label, uri))
    return pairs


def rank_candidates(
    keyword_norm: str,
    search_variants: List[str],
    pairs: List[Tuple[str, str]],
) -> List[Candidate]:
    scored: List[Candidate] = []
    for label, uri in pairs:
        lbl_norm = normalize_keyword(label)
        best_score = 0
        best_via = "fuzzy"
        for variant in search_variants:
            score = 0
            via = "fuzzy"
            if lbl_norm == variant:
                score = 100
                via = "exact"
            elif variant in lbl_norm or lbl_norm in variant:
                score = 92
                via = "substring"
            else:
                token_ratio = int(fuzz.token_set_ratio(variant, lbl_norm))
                partial_ratio = int(fuzz.partial_ratio(variant, lbl_norm))
                score = max(token_ratio, partial_ratio)
                via = "fuzzy"
            if len(lbl_norm.split()) <= len(variant.split()) + 3:
                score += 2
            if score > best_score:
                best_score = min(score, 100)
                best_via = via
        scored.append(Candidate(label=label, uri=uri, score=best_score, matched_via=best_via))
    scored.sort(key=lambda c: (c.score, c.matched_via == "exact"), reverse=True)
    return scored[:TOP_N_CANDIDATES]


def choose_best(scored: List[Candidate]) -> Optional[Candidate]:
    if not scored:
        return None
    best = scored[0]
    if best.score < MIN_SCORE_THRESHOLD:
        return None
    return best


# -----------------------------------------------------------------
# [NEW v0.3] Core LCSH attempt — shared by every fallback stage
# -----------------------------------------------------------------

def attempt_lcsh(
    query_norm: str,
    original_norm: str,
) -> Optional[Candidate]:
    """
    Run LCSH suggest for `query_norm` (which may differ from the original
    keyword) and return the best Candidate, or None if nothing scores high
    enough.  `original_norm` is used for alias expansion so the ranker can
    still reward a close match to the original keyword.
    """
    variants = build_search_variants(query_norm)
    # Also include original variants so the scorer has more signal
    for v in build_search_variants(original_norm):
        if v not in variants:
            variants.append(v)

    all_pairs: List[Tuple[str, str]] = []
    seen_pairs: set = set()
    for variant in variants:
        try:
            pairs = lcsh_suggest(variant)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pairs = []
        for pair in pairs:
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                all_pairs.append(pair)

    if not all_pairs:
        return None

    scored = rank_candidates(query_norm, variants, all_pairs)
    return choose_best(scored)


# -----------------------------
# LCC mapping
# -----------------------------
def map_lcsh_to_lcc_letters(lcsh_label: str) -> List[str]:
    s = normalize_keyword(lcsh_label)
    if s in KNOWN_LCSH_TO_LCC:
        return KNOWN_LCSH_TO_LCC[s]
    letters: List[str] = []
    if any(t in s for t in ["library", "libraries", "cataloging", "bibliometrics", "information literacy"]):
        letters.append("Z")
    if any(t in s for t in ["education", "teaching", "learning", "curriculum", "pedagogy", "instruction"]):
        letters.append("LB")
    if any(t in s for t in ["computer", "computing", "web", "network", "cybersecurity", "security", "artificial intelligence"]):
        letters.extend(["QA", "TK"])
    if any(t in s for t in ["copyright", "intellectual property", "law", "legal", "human rights"]):
        letters.append("K")
    if "economics" in s or "finance" in s:
        letters.append("HB")
    if "political" in s or "government" in s:
        letters.append("J")
    if "psychology" in s:
        letters.append("BF")
    if "sociology" in s:
        letters.append("HM")
    if "philosophy" in s or "ethics" in s:
        letters.append("B")
    if "history" in s:
        letters.append("D")
    if any(t in s for t in ["literature", "poetry", "fiction", "language", "linguistics"]):
        letters.append("P")
    if any(t in s for t in ["art", "visual culture", "design"]):
        letters.append("N")
    if any(t in s for t in ["music", "musicology"]):
        letters.append("M")
    if any(t in s for t in ["religion", "theology", "mythology"]):
        letters.append("BL")
    if "anthropology" in s or "ethnology" in s:
        letters.append("GN")
    seen: set = set()
    out: List[str] = []
    for x in letters:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# -----------------------------
# Open Library recommendations
# -----------------------------

# Subject tags that strongly indicate fiction — used to down-rank or drop results
FICTION_SUBJECT_SIGNALS = {
    "fiction", "science fiction", "fantasy fiction", "detective and mystery stories",
    "horror tales", "adventure stories", "juvenile fiction", "young adult fiction",
    "fantasy", "thriller", "novel", "short stories", "graphic novels",
    "comics", "manga", "romance", "western stories",
}

# Known fiction authors — works by these are deprioritized for academic keywords
KNOWN_FICTION_AUTHORS = {
    "isaac asimov", "philip k. dick", "arthur c. clarke", "william gibson",
    "orson scott card", "ursula k. le guin", "robert a. heinlein",
    "stephen king", "michael crichton", "neal stephenson", "j.k. rowling",
    "tolkien", "george orwell", "aldous huxley", "margaret atwood",
    "stanislaw lem", "ray bradbury", "frank herbert",
}


def parse_openlibrary_work(item: dict, source_method: str) -> Book:
    if "authors" in item and isinstance(item["authors"], list):
        authors = ", ".join(a.get("name", "") for a in item["authors"] if isinstance(a, dict) and a.get("name"))
    else:
        authors_list = item.get("author_name") or []
        if isinstance(authors_list, list):
            authors = ", ".join(str(x) for x in authors_list[:3])
        else:
            authors = ""

    # Collect subject tags for fiction detection
    raw_subjects: List[str] = []
    for field in ("subject", "subjects"):
        val = item.get(field, [])
        if isinstance(val, list):
            raw_subjects.extend(str(s).lower() for s in val)

    return Book(
        title=str(item.get("title", "")).strip(),
        authors=authors.strip(),
        first_publish_year=item.get("first_publish_year") if isinstance(item.get("first_publish_year"), int) else None,
        edition_count=item.get("edition_count") if isinstance(item.get("edition_count"), int) else None,
        work_key=item.get("key") if isinstance(item.get("key"), str) else None,
        source_method=source_method,
    )


def _is_likely_fiction(item: dict) -> bool:
    """Return True if item looks like fiction based on subjects or known author."""
    # Check subject fields
    for field in ("subject", "subjects"):
        val = item.get(field, [])
        if isinstance(val, list):
            for s in val:
                if str(s).lower() in FICTION_SUBJECT_SIGNALS:
                    return True
    # Check author
    author_name = ""
    if "authors" in item and isinstance(item["authors"], list):
        author_name = " ".join(a.get("name", "") for a in item["authors"]).lower()
    elif "author_name" in item and isinstance(item["author_name"], list):
        author_name = " ".join(item["author_name"]).lower()
    for fa in KNOWN_FICTION_AUTHORS:
        if fa in author_name:
            return True
    return False


def _keyword_tokens(s: str) -> set:
    """Return meaningful tokens from a string for relevance filtering."""
    stop = {"the", "a", "an", "of", "in", "and", "or", "to", "for", "on", "with", "its", "by"}
    return {w for w in re.sub(r"[^\w\s]", "", s.lower()).split() if w not in stop and len(w) > 2}


def dedupe_books(books: List[Book]) -> List[Book]:
    seen: set = set()
    out: List[Book] = []
    for b in books:
        key = (b.title.lower().strip(), b.authors.lower().strip())
        if b.title and key not in seen:
            seen.add(key)
            out.append(b)
    return out


def _year_score(year: Optional[int]) -> float:
    if not year:
        return 0
    if year >= 2022: return 4
    if year >= 2018: return 3
    if year >= 2012: return 2
    if year >= 2005: return 1
    return 0

def _overlap_count(a: set, b: set) -> int:
    return len(a & b)

def _score_doc(doc: dict, keyword: str) -> Tuple[float, int]:
    kw_tokens = _keyword_tokens(keyword)
    title_tokens = _keyword_tokens(str(doc.get("title", "")))

    subject_tokens = set()
    for field in ("subject", "subjects"):
        val = doc.get(field, [])
        if isinstance(val, list):
            for s in val:
                subject_tokens |= _keyword_tokens(str(s))

    title_overlap = _overlap_count(kw_tokens, title_tokens)
    subject_overlap = _overlap_count(kw_tokens, subject_tokens)
    edition_count = doc.get("edition_count") or 0
    year = doc.get("first_publish_year")
    relevance = title_overlap + subject_overlap

    edition_score = min(edition_count / 50.0, 1.5)

    phrase_bonus = 0.0
    keyword_norm = " ".join(sorted(kw_tokens))
    title_norm = " ".join(sorted(title_tokens))
    if len(kw_tokens) >= 2 and all(tok in title_tokens for tok in kw_tokens):
        phrase_bonus = 5.0

    weak_match_penalty = 0.0
    if len(kw_tokens) >= 2 and title_overlap == 1 and subject_overlap == 0:
        weak_match_penalty = 4.0

    score = (
        6.0 * title_overlap +
        4.0 * subject_overlap +
        2.5 * _year_score(year) +
        0.8 * edition_score +
        phrase_bonus -
        weak_match_penalty
    )

    return score, relevance


def _filter_and_rank(docs: List[dict], keyword: str, limit: int) -> List[Book]:
    """
    Core post-processing applied to all fetch results:
    1. Drop likely fiction
    2. Filter out weak matches using keyword relevance
    3. Sort using weighted score
    4. Return top `limit`
    """
    nonfiction = [d for d in docs if not _is_likely_fiction(d)]
    pool = nonfiction if nonfiction else docs

    scored = [(d, *_score_doc(d, keyword)) for d in pool]
    scored = [(d, *_score_doc(d, keyword)) for d in pool]
    kw_tokens = _keyword_tokens(keyword)
    kw_count = len(kw_tokens)

    filtered = []

    for d, score, relevance in scored:
        title_tokens = _keyword_tokens(str(d.get("title", "")))
        title_overlap = _overlap_count(kw_tokens, title_tokens)
        source = d.get("_source", "")

        if kw_count <= 1:
            if relevance >= 1:
                filtered.append((d, score))
        else:
            if source == "google_books":
                if title_overlap >= 2:
                    filtered.append((d, score))
            else:
                if title_overlap >= 2 or relevance >= 2:
                    filtered.append((d, score))

    if not filtered:
        filtered = [(d, score) for d, score, relevance in scored if relevance > 0]

    filtered.sort(key=lambda x: x[1], reverse=True)
    pool = [d for d, _ in filtered]

    books = dedupe_books([
        parse_openlibrary_work(d, d.get("_source", "search"))
        for d in pool
        if isinstance(d, dict)
    ])
    return books[:limit]


def fetch_books_by_subject_api(subject_label: str, keyword: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    """Subject slug API — fetch more than needed so filtering has room to work."""
    slug = slugify_subject(subject_label)
    url = OPENLIB_SUBJECTS.format(slug=slug)
    data = http_get_json(url, params={"limit": limit * 4})
    works = data.get("works", []) if isinstance(data, dict) else []
    for w in works:
        w["_source"] = "subjects_api"
    return _filter_and_rank(works, keyword, limit)


def fetch_books_by_search_api(subject_label: str, keyword: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    """subject:"<term>" query — good for canonical LCSH headings."""
    params = {
        "q": f'subject:"{subject_label}"',
        "limit": limit * 4,
        "fields": "key,title,author_name,first_publish_year,edition_count,subject",
    }
    data = http_get_json(OPENLIB_SEARCH, params=params)
    docs = data.get("docs", []) if isinstance(data, dict) else []
    for d in docs:
        d["_source"] = "search_api"
    return _filter_and_rank(docs, keyword, limit)


def fetch_books_by_keyword_search(keyword: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    """Plain keyword search — best for compound terms without a formal subject slug."""
    params = {
        "q": keyword,
        "limit": limit * 4,
        "fields": "key,title,author_name,first_publish_year,edition_count,subject",
    }
    data = http_get_json(OPENLIB_SEARCH, params=params)
    docs = data.get("docs", []) if isinstance(data, dict) else []
    for d in docs:
        d["_source"] = "keyword_search"
    return _filter_and_rank(docs, keyword, limit)


def recommend_books(
    primary: Optional[str],
    fallback_label: Optional[str],
    limit: int = DEFAULT_BOOK_LIMIT,
) -> Tuple[List[Book], Optional[str]]:
    collected: List[Book] = []
    sources_used: List[str] = []

    def add_books(new_books: List[Book], source_name: str) -> None:
        nonlocal collected, sources_used
        if new_books:
            collected.extend(new_books)
            sources_used.append(source_name)

    # Google Books on primary keyword
    if primary:
        try:
            books = fetch_google_books(primary, limit=limit)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            add_books(books, "google_books")
        except Exception:
            pass

    # Open Library subject on primary
    if primary:
        try:
            books = fetch_books_by_subject_api(primary, primary, limit=limit)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            add_books(books, "subjects_api")
        except Exception:
            pass

    # Open Library keyword search on primary
    if primary:
        try:
            books = fetch_books_by_keyword_search(primary, limit=limit)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            add_books(books, "keyword_search")
        except Exception:
            pass

    # Google Books on fallback LCSH label
    if fallback_label and fallback_label != primary:
        try:
            books = fetch_google_books(fallback_label, limit=limit)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            add_books(books, "google_books_fallback")
        except Exception:
            pass

    # Open Library subject on fallback label
    if fallback_label and fallback_label != primary:
        try:
            books = fetch_books_by_subject_api(
                fallback_label,
                primary or fallback_label,
                limit=limit
            )
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            add_books(books, "subjects_api_fallback")
        except Exception:
            pass

    # Open Library search on fallback label
    if fallback_label and fallback_label != primary:
        try:
            books = fetch_books_by_search_api(
                fallback_label,
                primary or fallback_label,
                limit=limit
            )
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            add_books(books, "search_api_fallback")
        except Exception:
            pass

    if not collected:
        return [], None

    # Deduplicate merged results
    merged = dedupe_books(collected)

    # Keep best N after merge
    merged = merged[:limit]

    source_label = " + ".join(sources_used) if sources_used else None
    return merged, source_label

def fetch_google_books(keyword: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    params = {
        "q": keyword,
        "maxResults": min(limit * 4, 20),
        "printType": "books",
        "langRestrict": "en",
    }
    data = http_get_json(GOOGLE_BOOKS_VOLUMES, params=params)
    items = data.get("items", []) if isinstance(data, dict) else []

    docs = []
    for item in items:
        info = item.get("volumeInfo", {})
        docs.append({
            "title": info.get("title", ""),
            "author_name": info.get("authors", []),
            "first_publish_year": _extract_year(info.get("publishedDate")),
            "edition_count": 0,
            "subject": info.get("categories", []),
            "_source": "google_books",
        })

    return _filter_and_rank(docs, keyword, limit)

def _extract_year(published_date: Optional[str]) -> Optional[int]:
    if not published_date:
        return None
    m = re.match(r"(\d{4})", str(published_date))
    return int(m.group(1)) if m else None

def format_book(book: Book) -> str:
    parts = [book.title]
    if book.authors:
        parts.append(f"by {book.authors}")
    if book.first_publish_year:
        parts.append(f"({book.first_publish_year})")
    return " ".join(parts)


def pad_books(book_strings: List[str], n: int = 5) -> List[Optional[str]]:
    padded = book_strings[:n]
    while len(padded) < n:
        padded.append(None)
    return padded


# -----------------------------------------------------------------
# [NEW v0.3] Fallback chain runner
# -----------------------------------------------------------------

def run_fallback_chain(k_norm: str) -> Tuple[Optional[Candidate], str]:
    """
    Try A -> B -> C -> D in order.
    Returns (best_candidate_or_None, fallback_level_label).
    Level labels: "A", "B", "C", "D", "none"
    """
    # A — direct + aliases (already tried by caller, but we re-run cleanly here)
    best = attempt_lcsh(k_norm, k_norm)
    if best:
        return best, "A"

    # B — suffix stripping  ("migration studies" -> "migration")
    b_term = fallback_B_strip_suffix(k_norm)
    if b_term and b_term != k_norm:
        best = attempt_lcsh(b_term, k_norm)
        if best:
            return best, "B"

    # C — prefix stripping / head-word  ("behavioral economics" -> "economics")
    c_term = fallback_C_strip_prefix(k_norm)
    if c_term and c_term not in {k_norm, b_term}:
        best = attempt_lcsh(c_term, k_norm)
        if best:
            return best, "C"

    # D — curated parent term
    d_term = fallback_D_parent_term(k_norm)
    if d_term and d_term not in {k_norm, b_term, c_term}:
        best = attempt_lcsh(d_term, k_norm)
        if best:
            return best, "D"

    return None, "none"


# -----------------------------
# Pipeline
# -----------------------------
def process_keyword(keyword_raw: str, book_limit: int = DEFAULT_BOOK_LIMIT) -> Result:
    k_norm = normalize_keyword(keyword_raw)
    k_type = classify_keyword(k_norm)
    search_variants = build_search_variants(k_norm)

    if k_type in {"ADMIN", "NOISE"}:
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            search_variants=" | ".join(search_variants),
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            recommended_book_1=None,
            recommended_book_2=None,
            recommended_book_3=None,
            recommended_book_4=None,
            recommended_book_5=None,
            recommendation_source=None,
            fallback_level="skipped",
            reason="Skipped (admin/noise keyword)",
        )

    # Run the full A->B->C->D chain
    best, fallback_level = run_fallback_chain(k_norm)

    if not best:
        # Nothing worked — still try books via plain keyword search
        books, source = recommend_books(k_norm, None, limit=book_limit)
        book_strings = pad_books([format_book(b) for b in books])
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            search_variants=" | ".join(search_variants),
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            recommended_book_1=book_strings[0],
            recommended_book_2=book_strings[1],
            recommended_book_3=book_strings[2],
            recommended_book_4=book_strings[3],
            recommended_book_5=book_strings[4],
            recommendation_source=source,
            fallback_level="none",
            reason="No LCSH match after full fallback chain",
        )

    lcc = map_lcsh_to_lcc_letters(best.label)

    # For A-level matches the LCSH heading is precise, so use it as primary.
    # For B/C/D fallbacks the heading is broader (e.g. "Ethics" for "AI ethics"),
    # so use the original keyword as primary and the LCSH heading as fallback.
    if fallback_level == "A":
        books, source = recommend_books(best.label, k_norm, limit=book_limit)
    else:
        books, source = recommend_books(k_norm, best.label, limit=book_limit)

    book_strings = pad_books([format_book(b) for b in books])

    return Result(
        keyword_raw=keyword_raw,
        keyword_norm=k_norm,
        keyword_type=k_type,
        search_variants=" | ".join(search_variants),
        lcsh_label=best.label,
        lcsh_uri=best.uri,
        lcsh_score=best.score,
        lcc_letters=";".join(lcc) if lcc else None,
        recommended_book_1=book_strings[0],
        recommended_book_2=book_strings[1],
        recommended_book_3=book_strings[2],
        recommended_book_4=book_strings[3],
        recommended_book_5=book_strings[4],
        recommendation_source=source,
        fallback_level=fallback_level,
        reason="OK" if books else "OK (no books found)",
    )


# -----------------------------
# Input / output
# -----------------------------
def read_keywords(path: str, column: Optional[str] = None) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if p.suffix.lower() == ".txt":
        with open(p, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        if column and column in df.columns:
            series = df[column]
        else:
            possible = [c for c in df.columns if normalize_keyword(c) in {"keyword", "keywords", "term", "terms", "topic", "subjects"}]
            if possible:
                series = df[possible[0]]
            else:
                series = df.iloc[:, 0]
        return [str(x).strip() for x in series.dropna().tolist() if str(x).strip()]
    raise ValueError("Only .txt and .csv input files are supported")


def write_csv(results: List[Result], out_path: str) -> None:
    df = pd.DataFrame([asdict(r) for r in results])
    df.to_csv(out_path, index=False)


# -----------------------------
# CLI
# -----------------------------
def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="TXT or CSV file containing keywords")
    parser.add_argument("output_csv", help="Output CSV path")
    parser.add_argument("--column", default=None, help="Column name to read from CSV input")
    parser.add_argument("--book-limit", type=int, default=DEFAULT_BOOK_LIMIT, help="Max books per keyword (default: 5)")
    return parser.parse_args(argv[1:])


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    keywords = read_keywords(args.input_path, column=args.column)
    results = [process_keyword(k, book_limit=args.book_limit) for k in keywords]
    write_csv(results, args.output_csv)

    ok       = sum(1 for r in results if r.reason.startswith("OK"))
    skipped  = sum(1 for r in results if "Skipped" in r.reason)
    no_match = sum(1 for r in results if r.fallback_level == "none")
    by_level = {lvl: sum(1 for r in results if r.fallback_level == lvl) for lvl in ("A", "B", "C", "D")}

    print(f"Done. Total={len(results)}, OK={ok}, Skipped={skipped}, NoMatch={no_match}")
    print(f"Fallback breakdown — A:{by_level['A']}  B:{by_level['B']}  C:{by_level['C']}  D:{by_level['D']}")
    print(f"Wrote: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
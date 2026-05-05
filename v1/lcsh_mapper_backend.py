from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from rapidfuzz import fuzz

# NEW
import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------------
# Config
# -----------------------------
IDLOC_SUGGEST = "https://id.loc.gov/authorities/subjects/suggest/"
OPENLIB_SUBJECTS = "https://openlibrary.org/subjects/{slug}.json"
OPENLIB_SEARCH = "https://openlibrary.org/search.json"
GOOGLE_BOOKS_VOLUMES = "https://www.googleapis.com/books/v1/volumes"

USER_AGENT = "lcsh-book-mapper/0.5"
REQUEST_TIMEOUT = 20
SLEEP_BETWEEN_CALLS_SEC = 0.15
TOP_N_CANDIDATES = 10
MIN_SCORE_THRESHOLD = 65
DEFAULT_BOOK_LIMIT = 5

# NEW semantic settings
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEMANTIC_TOP_K = 8
SEMANTIC_ACCEPT_THRESHOLD = 0.60
SEMANTIC_MIN_CANDIDATE_THRESHOLD = 0.55

ADMIN_OR_NOISE = {
    "free", "offered", "purchased", "purchasing", "vendor",
    "incentive", "priorities", "need to know", "resource",
    "resources", "institution", "titles", "comparison",
    "method", "methods", "work",
}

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

RELATED_TERMS: Dict[str, List[str]] = {
    "behavioral economics": ["economics", "psychology", "economic psychology"],
    "behavioral science": ["psychology", "behavior", "social psychology"],
}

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

SEMANTIC_PREFIXES = {
    "behavioral", "cognitive", "computational",
    "quantitative", "qualitative",
    "political", "social",
}

WEAK_PREFIXES = {
    "modern", "ancient", "contemporary",
    "new", "historical", "global",
}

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
    "ancient history": "history ancient",
    "modern history": "history modern",
    "cultural history": "history",
}

FICTION_SUBJECT_SIGNALS = {
    "fiction", "science fiction", "fantasy fiction", "detective and mystery stories",
    "horror tales", "adventure stories", "juvenile fiction", "young adult fiction",
    "fantasy", "thriller", "novel", "short stories", "graphic novels",
    "comics", "manga", "romance", "western stories",
}

KNOWN_FICTION_AUTHORS = {
    "isaac asimov", "philip k. dick", "arthur c. clarke", "william gibson",
    "orson scott card", "ursula k. le guin", "robert a. heinlein",
    "stephen king", "michael crichton", "neal stephenson", "j.k. rowling",
    "tolkien", "george orwell", "aldous huxley", "margaret atwood",
    "stanislaw lem", "ray bradbury", "frank herbert",
}

DIRECT_LCSH = {
    "behavioral economics": "Behavioral economics",
    "computer science": "Computer science",
    "data structures": "Data structures (Computer science)",
    "artificial intelligence": "Artificial intelligence",
    "machine learning": "Machine learning",
}

# Small curated seed list for semantic retrieval.
# Expand this over time or load from a file later.
SEMANTIC_LCSH_HEADINGS = [
    "Disinformation",
    "Propaganda",
    "Mass media",
    "Information literacy",
    "Behavioral economics",
    "Aesthetics",
    "Artificial intelligence",
    "Machine learning",
    "Computer science",
    "Data structures (Computer science)",
    "Psychology",
    "Economic psychology",
    "Decision making",
    "Consumer behavior",
    "Communication",
    "Social psychology",
    "Ethics",
    "Philosophy",
    "Sociology",
    "Political science",
    "Education",
    "Libraries",
    "Library science",
    "Bibliometrics",
    "Scientometrics",
    "Human-computer interaction",
    "User interfaces (Computer systems)",
    "Interface design",
    "Art",
    "Art--Philosophy",
    "Beauty, Personal",
    "Taste (Aesthetics)",
    "Perception",
]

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
    lcsh_matched_via: Optional[str]

    related_lcsh_1: Optional[str]
    related_lcsh_2: Optional[str]
    related_lcsh_3: Optional[str]

    lcc_letters: Optional[str]

    recommended_book_1: Optional[str]
    recommended_book_2: Optional[str]
    recommended_book_3: Optional[str]
    recommended_book_4: Optional[str]
    recommended_book_5: Optional[str]

    recommendation_source: Optional[str]
    fallback_level: str
    reason: str


# -----------------------------
# Semantic model cache
# -----------------------------
_SEMANTIC_MODEL: Optional[SentenceTransformer] = None
_SEMANTIC_EMBEDDINGS: Optional[np.ndarray] = None
_SEMANTIC_LABELS_NORM: Optional[List[str]] = None


def get_semantic_model() -> SentenceTransformer:
    global _SEMANTIC_MODEL
    if _SEMANTIC_MODEL is None:
        _SEMANTIC_MODEL = SentenceTransformer(SEMANTIC_MODEL_NAME)
    return _SEMANTIC_MODEL


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return arr / norms


def build_semantic_index() -> None:
    global _SEMANTIC_EMBEDDINGS, _SEMANTIC_LABELS_NORM

    if _SEMANTIC_EMBEDDINGS is not None and _SEMANTIC_LABELS_NORM is not None:
        return

    labels = []
    seen = set()

    for label in SEMANTIC_LCSH_HEADINGS:
        norm = normalize_keyword(label)
        if norm and norm not in seen:
            labels.append(label)
            seen.add(norm)

    _SEMANTIC_LABELS_NORM = [normalize_keyword(x) for x in labels]

    model = get_semantic_model()
    emb = model.encode(labels, convert_to_numpy=True, normalize_embeddings=True)
    _SEMANTIC_EMBEDDINGS = emb


def semantic_lcsh_candidates(keyword_norm: str, top_k: int = SEMANTIC_TOP_K) -> List[Tuple[str, float]]:
    build_semantic_index()

    if _SEMANTIC_EMBEDDINGS is None or _SEMANTIC_LABELS_NORM is None:
        return []

    model = get_semantic_model()
    query_emb = model.encode([keyword_norm], convert_to_numpy=True, normalize_embeddings=True)[0]

    sims = _SEMANTIC_EMBEDDINGS @ query_emb
    idxs = np.argsort(-sims)[:top_k]

    results = []
    for idx in idxs:
        score = float(sims[idx])
        label = SEMANTIC_LCSH_HEADINGS[idx]
        if score >= SEMANTIC_MIN_CANDIDATE_THRESHOLD:
            results.append((label, score))
    return results


def try_semantic_lcsh(keyword_norm: str) -> Tuple[Optional[Candidate], List[Candidate], str]:
    """
    Semantic bridge:
    - retrieve nearest authorized-looking headings from local semantic index
    - validate each candidate using existing lcsh suggest/ranking logic
    - only accept if validated and strong enough
    """
    semantic_hits = semantic_lcsh_candidates(keyword_norm, top_k=SEMANTIC_TOP_K)
    validated_related: List[Candidate] = []

    best_candidate: Optional[Candidate] = None
    best_similarity = -1.0

    for label, sim in semantic_hits:
        label_norm = normalize_keyword(label)

        # Validate semantic candidate on its own, not mixed with original keyword
        scored = attempt_lcsh_with_scored(label_norm, label_norm)
        if not scored:
            continue

        validated = choose_best(scored)
        if not validated:
            continue

        if normalize_keyword(validated.label) == label_norm:
            validated_related.append(
                Candidate(
                    label=validated.label,
                    uri=validated.uri,
                    score=int(round(sim * 100)),
                    matched_via="semantic",
                )
            )

            if sim > best_similarity:
                best_similarity = sim
                best_candidate = Candidate(
                    label=validated.label,
                    uri=validated.uri,
                    score=int(round(sim * 100)),
                    matched_via="semantic",
                )

    if best_candidate and best_similarity >= SEMANTIC_ACCEPT_THRESHOLD:
        related = choose_related(validated_related, best_candidate, keyword_norm)
        return best_candidate, related, "SEM"

    return None, [], "none"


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


# -----------------------------
# Fallback term generators
# -----------------------------
def fallback_B_strip_suffix(keyword_norm: str) -> Optional[str]:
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
    if first in SEMANTIC_PREFIXES:
        return None

    if first in WEAK_PREFIXES:
        candidate = " ".join(parts[1:]).strip()
        return candidate if len(candidate) >= 3 else None

    return None


def fallback_D_parent_term(keyword_norm: str) -> Optional[str]:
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
    return [(label, uri) for label, uri in zip(labels, uris) if isinstance(label, str) and isinstance(uri, str)]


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
    return scored[0]


def choose_related(
    scored: List[Candidate],
    best: Optional[Candidate],
    keyword_norm: Optional[str] = None,
    max_related: int = 3,
    score_window: int = 8,
) -> List[Candidate]:
    related: List[Candidate] = []
    seen = set()

    if best:
        seen.add(normalize_keyword(best.label))

    for cand in scored:
        cand_norm = normalize_keyword(cand.label)
        if cand_norm in seen:
            continue
        if best and cand.score >= MIN_SCORE_THRESHOLD and cand.score >= best.score - score_window:
            related.append(cand)
            seen.add(cand_norm)
        if len(related) >= max_related:
            return related

    if keyword_norm and keyword_norm in RELATED_TERMS:
        for term in RELATED_TERMS[keyword_norm]:
            term_norm = normalize_keyword(term)
            if term_norm in seen:
                continue
            related.append(Candidate(label=term, uri="", score=0, matched_via="related"))
            seen.add(term_norm)
            if len(related) >= max_related:
                break

    return related


def attempt_lcsh_with_scored(query_norm: str, original_norm: str) -> List[Candidate]:
    variants = build_search_variants(query_norm)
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
        return []

    return rank_candidates(query_norm, variants, all_pairs)


def attempt_lcsh(query_norm: str, original_norm: str) -> Optional[Candidate]:
    scored = attempt_lcsh_with_scored(query_norm, original_norm)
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

    out: List[str] = []
    seen: set = set()
    for x in letters:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# -----------------------------
# Book helpers
# -----------------------------
def parse_openlibrary_work(item: dict, source_method: str) -> Book:
    if "authors" in item and isinstance(item["authors"], list):
        authors = ", ".join(a.get("name", "") for a in item["authors"] if isinstance(a, dict) and a.get("name"))
    else:
        authors_list = item.get("author_name") or []
        authors = ", ".join(str(x) for x in authors_list[:3]) if isinstance(authors_list, list) else ""

    return Book(
        title=str(item.get("title", "")).strip(),
        authors=authors.strip(),
        first_publish_year=item.get("first_publish_year") if isinstance(item.get("first_publish_year"), int) else None,
        edition_count=item.get("edition_count") if isinstance(item.get("edition_count"), int) else None,
        work_key=item.get("key") if isinstance(item.get("key"), str) else None,
        source_method=source_method,
    )


def _is_likely_fiction(item: dict) -> bool:
    for field in ("subject", "subjects"):
        val = item.get(field, [])
        if isinstance(val, list):
            for s in val:
                if str(s).lower() in FICTION_SUBJECT_SIGNALS:
                    return True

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
    if year >= 2022:
        return 4
    if year >= 2018:
        return 3
    if year >= 2012:
        return 2
    if year >= 2005:
        return 1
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
    if len(kw_tokens) >= 2 and all(tok in title_tokens for tok in kw_tokens):
        phrase_bonus = 5.0

    weak_match_penalty = 0.0
    if len(kw_tokens) >= 2 and title_overlap == 1 and subject_overlap == 0:
        weak_match_penalty = 4.0

    score = (
        6.0 * title_overlap
        + 4.0 * subject_overlap
        + 2.5 * _year_score(year)
        + 0.8 * edition_score
        + phrase_bonus
        - weak_match_penalty
    )

    return score, relevance


def _filter_and_rank(docs: List[dict], keyword: str, limit: int) -> List[Book]:
    nonfiction = [d for d in docs if not _is_likely_fiction(d)]
    pool = nonfiction if nonfiction else docs

    scored = [(d, *_score_doc(d, keyword)) for d in pool]
    kw_tokens = _keyword_tokens(keyword)
    kw_count = len(kw_tokens)

    filtered = []
    for d, score, relevance in scored:
        title_tokens = _keyword_tokens(str(d.get("title", "")))
        title_overlap = _overlap_count(kw_tokens, title_tokens)
        source = d.get("_source", "")

        if kw_count <= 1:
            if title_overlap >= 1:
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


# -----------------------------
# Book retrieval
# -----------------------------
def fetch_books_by_subject_api(subject_label: str, keyword: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    slug = slugify_subject(subject_label)
    url = OPENLIB_SUBJECTS.format(slug=slug)
    data = http_get_json(url, params={"limit": limit * 4})
    works = data.get("works", []) if isinstance(data, dict) else []
    for w in works:
        w["_source"] = "subjects_api"
    return _filter_and_rank(works, keyword, limit)


def fetch_books_by_search_api(subject_label: str, keyword: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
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


def _extract_year(published_date: Optional[str]) -> Optional[int]:
    if not published_date:
        return None
    m = re.match(r"(\d{4})", str(published_date))
    return int(m.group(1)) if m else None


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


def recommend_books(primary: Optional[str], fallback_label: Optional[str], limit: int = DEFAULT_BOOK_LIMIT) -> Tuple[List[Book], Optional[str]]:
    collected: List[Book] = []
    sources_used: List[str] = []

    def add_books(new_books: List[Book], source_name: str) -> None:
        if new_books:
            collected.extend(new_books)
            sources_used.append(source_name)

    if primary:
        try:
            add_books(fetch_google_books(primary, limit=limit), "google_books")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if primary:
        try:
            add_books(fetch_books_by_subject_api(primary, primary, limit=limit), "subjects_api")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if primary:
        try:
            add_books(fetch_books_by_keyword_search(primary, limit=limit), "keyword_search")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if fallback_label and fallback_label != primary:
        try:
            add_books(fetch_google_books(fallback_label, limit=limit), "google_books_fallback")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if fallback_label and fallback_label != primary:
        try:
            add_books(fetch_books_by_subject_api(fallback_label, primary or fallback_label, limit=limit), "subjects_api_fallback")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if fallback_label and fallback_label != primary:
        try:
            add_books(fetch_books_by_search_api(fallback_label, primary or fallback_label, limit=limit), "search_api_fallback")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if not collected:
        return [], None

    merged = dedupe_books(collected)[:limit]
    source_label = " + ".join(sources_used) if sources_used else None
    return merged, source_label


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


# -----------------------------
# Fallback chain runner
# -----------------------------
def run_fallback_chain(k_norm: str) -> Tuple[Optional[Candidate], List[Candidate], str]:
    scored = attempt_lcsh_with_scored(k_norm, k_norm)
    if scored:
        best = choose_best(scored)
        if best:
            return best, choose_related(scored, best, k_norm), "A"

    b_term = fallback_B_strip_suffix(k_norm)
    if b_term and b_term != k_norm:
        scored = attempt_lcsh_with_scored(b_term, k_norm)
        if scored:
            best = choose_best(scored)
            if best:
                return best, choose_related(scored, best, k_norm), "B"

    c_term = fallback_C_strip_prefix(k_norm)
    if c_term and c_term not in {k_norm, b_term}:
        scored = attempt_lcsh_with_scored(c_term, k_norm)
        if scored:
            best = choose_best(scored)
            if best:
                return best, choose_related(scored, best, k_norm), "C"

    d_term = fallback_D_parent_term(k_norm)
    if d_term and d_term not in {k_norm, b_term, c_term}:
        scored = attempt_lcsh_with_scored(d_term, k_norm)
        if scored:
            best = choose_best(scored)
            if best:
                return best, choose_related(scored, best, k_norm), "D"

    return None, [], "none"


# -----------------------------
# Pipeline
# -----------------------------
NON_PREFERRED_EXACT_TERMS = {
    "misinformation",
}

def should_try_semantic_override(keyword_norm: str, best: Optional[Candidate], fallback_level: str) -> bool:
    if not best:
        return False
    if fallback_level != "A":
        return False
    if normalize_keyword(best.label) == keyword_norm and keyword_norm in NON_PREFERRED_EXACT_TERMS:
        return True
    return False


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
            lcsh_matched_via=None,
            related_lcsh_1=None,
            related_lcsh_2=None,
            related_lcsh_3=None,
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

    direct_match = DIRECT_LCSH.get(k_norm)

    if direct_match:
        best = Candidate(
            label=direct_match,
            uri="",
            score=100,
            matched_via="direct",
        )
        related = choose_related([], best, k_norm)
        fallback_level = "A"
    else:
        best, related, fallback_level = run_fallback_chain(k_norm)

    # Preferred-heading override hook:
    # if lexical A-stage returns a known problematic non-preferred term,
    # allow semantic resolution to replace it.
    # Always try semantic if A-stage result is weak or suspicious
    if best and fallback_level == "A":
        sem_best, sem_related, sem_level = try_semantic_lcsh(k_norm)

        if sem_best:
            # Prefer semantic if:
            # 1. exact string match but known problematic
            # 2. semantic confidence is strong
            if normalize_keyword(best.label) == k_norm:
                # exact lexical match → suspicious → allow semantic override
                best, related, fallback_level = sem_best, sem_related, sem_level

            elif sem_best.score >= 75:
                # strong semantic signal → override weaker lexical
                best, related, fallback_level = sem_best, sem_related, sem_level

    if not best:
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
            lcsh_matched_via=None,
            related_lcsh_1=None,
            related_lcsh_2=None,
            related_lcsh_3=None,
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

    books = []
    source = "lcsh_strict"

    try:
        books.extend(fetch_books_by_subject_api(best.label, k_norm, limit=book_limit))
    except Exception:
        pass

    try:
        books.extend(fetch_books_by_search_api(best.label, k_norm, limit=book_limit))
    except Exception:
        pass

    if not books:
        books, source = recommend_books(k_norm, best.label, limit=book_limit)
        source = "fallback_keyword"

    books = dedupe_books(books)[:book_limit]
    book_strings = pad_books([format_book(b) for b in books])

    related_labels = [c.label for c in related[:3]]
    while len(related_labels) < 3:
        related_labels.append(None)

    return Result(
        keyword_raw=keyword_raw,
        keyword_norm=k_norm,
        keyword_type=k_type,
        search_variants=" | ".join(search_variants),
        lcsh_label=best.label,
        lcsh_uri=best.uri,
        lcsh_score=best.score,
        lcsh_matched_via=best.matched_via,
        related_lcsh_1=related_labels[0],
        related_lcsh_2=related_labels[1],
        related_lcsh_3=related_labels[2],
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
            series = df[possible[0]] if possible else df.iloc[:, 0]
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

    # Warm semantic index once for batch runs
    try:
        build_semantic_index()
    except Exception as e:
        print(f"[WARN] Semantic index failed to initialize: {e}")

    keywords = read_keywords(args.input_path, column=args.column)
    results = [process_keyword(k, book_limit=args.book_limit) for k in keywords]
    write_csv(results, args.output_csv)

    ok = sum(1 for r in results if r.reason.startswith("OK"))
    skipped = sum(1 for r in results if "Skipped" in r.reason)
    no_match = sum(1 for r in results if r.fallback_level == "none")
    by_level = {lvl: sum(1 for r in results if r.fallback_level == lvl) for lvl in ("A", "SEM", "B", "C", "D")}

    print(f"Done. Total={len(results)}, OK={ok}, Skipped={skipped}, NoMatch={no_match}")
    print(
        f"Fallback breakdown — "
        f"A:{by_level.get('A', 0)}  "
        f"SEM:{by_level.get('SEM', 0)}  "
        f"B:{by_level.get('B', 0)}  "
        f"C:{by_level.get('C', 0)}  "
        f"D:{by_level.get('D', 0)}"
    )
    print(f"Wrote: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
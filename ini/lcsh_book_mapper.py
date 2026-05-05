"""
LCSH + book recommender mapper

What this version adds compared with the MVP:
1. Accepts TXT or CSV keyword input
2. Broadens normalization for STEM + humanities/social sciences
3. Uses LCSH suggest to map user keywords to Library of Congress Subject Headings
4. Adds manual synonym / alias support for better matching
5. Recommends books using Open Library subject/search APIs
6. Writes a richer CSV with matched heading + top recommended books

Install:
    pip install requests rapidfuzz pandas

Usage:
    python lcsh_book_mapper.py keywords.txt output.csv
    python lcsh_book_mapper.py keywords.csv output.csv --column keyword
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests
from rapidfuzz import fuzz

# -----------------------------
# Config
# -----------------------------
IDLOC_SUGGEST = "https://id.loc.gov/authorities/subjects/suggest/"
OPENLIB_SUBJECTS = "https://openlibrary.org/subjects/{slug}.json"
OPENLIB_SEARCH = "https://openlibrary.org/search.json"

USER_AGENT = "lcsh-book-mapper/0.2"
REQUEST_TIMEOUT = 20
SLEEP_BETWEEN_CALLS_SEC = 0.15
TOP_N_CANDIDATES = 10
MIN_SCORE_THRESHOLD = 72
DEFAULT_BOOK_LIMIT = 5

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
# These do NOT force the final match; they just make the search smarter.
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

# Simple LCC hints if you still want them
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

    # Also allow reverse lookups: if keyword appears as an alias elsewhere
    for canonical, alias_list in ALIASES.items():
        if keyword_norm in alias_list:
            variants.append(canonical)

    deduped = []
    seen = set()
    for item in variants:
        item_n = normalize_keyword(item)
        if item_n and item_n not in seen:
            seen.add(item_n)
            deduped.append(item_n)
    return deduped


# -----------------------------
# LCSH lookup
# -----------------------------
def lcsh_suggest(query: str) -> List[Tuple[str, str]]:
    """
    id.loc.gov suggest endpoint response format:
      [query, labels[], uris[], ...]
    """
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


def rank_candidates(keyword_norm: str, search_variants: List[str], pairs: List[Tuple[str, str]]) -> List[Candidate]:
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

            # slight preference for shorter, cleaner headings when ties occur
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

    seen = set()
    out = []
    for x in letters:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# -----------------------------
# Open Library recommendations
# -----------------------------
def parse_openlibrary_work(item: dict, source_method: str) -> Book:
    if "authors" in item and isinstance(item["authors"], list):
        authors = ", ".join(a.get("name", "") for a in item["authors"] if isinstance(a, dict) and a.get("name"))
    else:
        authors_list = item.get("author_name") or []
        if isinstance(authors_list, list):
            authors = ", ".join(str(x) for x in authors_list[:3])
        else:
            authors = ""

    first_publish_year = item.get("first_publish_year")
    edition_count = item.get("edition_count")
    work_key = item.get("key")

    return Book(
        title=str(item.get("title", "")).strip(),
        authors=authors.strip(),
        first_publish_year=first_publish_year if isinstance(first_publish_year, int) else None,
        edition_count=edition_count if isinstance(edition_count, int) else None,
        work_key=work_key if isinstance(work_key, str) else None,
        source_method=source_method,
    )


def dedupe_books(books: List[Book]) -> List[Book]:
    seen = set()
    out = []
    for b in books:
        key = (b.title.lower().strip(), b.authors.lower().strip())
        if b.title and key not in seen:
            seen.add(key)
            out.append(b)
    return out


def fetch_books_by_subject_api(subject_label: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    slug = slugify_subject(subject_label)
    url = OPENLIB_SUBJECTS.format(slug=slug)
    data = http_get_json(url, params={"limit": limit})

    works = data.get("works", []) if isinstance(data, dict) else []
    books = [parse_openlibrary_work(item, "subjects_api") for item in works if isinstance(item, dict)]
    return dedupe_books(books)


def fetch_books_by_search_api(subject_label: str, limit: int = DEFAULT_BOOK_LIMIT) -> List[Book]:
    # Broad but robust fallback search
    params = {
        "q": f'subject:"{subject_label}"',
        "limit": limit,
        "fields": "key,title,author_name,first_publish_year,edition_count",
    }
    data = http_get_json(OPENLIB_SEARCH, params=params)
    docs = data.get("docs", []) if isinstance(data, dict) else []
    books = [parse_openlibrary_work(item, "search_api") for item in docs if isinstance(item, dict)]
    return dedupe_books(books)


def recommend_books(subject_label: Optional[str], keyword_norm: str, limit: int = DEFAULT_BOOK_LIMIT) -> Tuple[List[Book], Optional[str]]:
    candidates = []
    if subject_label:
        candidates.append(subject_label)
    if keyword_norm and keyword_norm not in candidates:
        candidates.append(keyword_norm)

    for candidate in candidates:
        try:
            books = fetch_books_by_subject_api(candidate, limit=limit)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            if books:
                return books[:limit], "subjects_api"
        except Exception:
            pass

        try:
            books = fetch_books_by_search_api(candidate, limit=limit)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            if books:
                return books[:limit], "search_api"
        except Exception:
            pass

    return [], None


def format_book(book: Book) -> str:
    parts = [book.title]
    if book.authors:
        parts.append(f"by {book.authors}")
    if book.first_publish_year:
        parts.append(f"({book.first_publish_year})")
    return " ".join(parts)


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
            reason="Skipped (admin/noise keyword)",
        )

    all_pairs: List[Tuple[str, str]] = []
    seen_pairs = set()

    # Query LCSH suggest for all search variants
    for variant in search_variants:
        try:
            pairs = lcsh_suggest(variant)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception as e:
            pairs = []
            if variant == search_variants[0]:
                first_error = str(e)
            else:
                first_error = None

        for pair in pairs:
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                all_pairs.append(pair)

    if not all_pairs:
        books, source = recommend_books(None, k_norm, limit=book_limit)
        book_strings = [format_book(b) for b in books][:5]
        while len(book_strings) < 5:
            book_strings.append(None)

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
            reason="No LCSH suggestions returned",
        )

    scored = rank_candidates(k_norm, search_variants, all_pairs)
    best = choose_best(scored)

    if not best:
        books, source = recommend_books(None, k_norm, limit=book_limit)
        book_strings = [format_book(b) for b in books][:5]
        while len(book_strings) < 5:
            book_strings.append(None)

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
            reason="No confident LCSH match",
        )

    lcc = map_lcsh_to_lcc_letters(best.label)
    books, source = recommend_books(best.label, k_norm, limit=book_limit)
    book_strings = [format_book(b) for b in books][:5]
    while len(book_strings) < 5:
        book_strings.append(None)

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
            # pick the first plausible column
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
    parser.add_argument("--book-limit", type=int, default=DEFAULT_BOOK_LIMIT, help="Max books to fetch per keyword (default: 5)")
    return parser.parse_args(argv[1:])


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    keywords = read_keywords(args.input_path, column=args.column)
    results = [process_keyword(k, book_limit=args.book_limit) for k in keywords]
    write_csv(results, args.output_csv)

    ok = sum(1 for r in results if r.reason.startswith("OK"))
    skipped = sum(1 for r in results if "Skipped" in r.reason)
    nomatch = sum(1 for r in results if r.reason == "No confident LCSH match")
    no_suggest = sum(1 for r in results if r.reason == "No LCSH suggestions returned")

    print(f"Done. Total={len(results)}, OK={ok}, Skipped={skipped}, NoMatch={nomatch}, NoSuggest={no_suggest}")
    print(f"Wrote: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

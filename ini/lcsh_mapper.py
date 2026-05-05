"""
LCSH + LCC class-letter mapper (MVP)

Usage:
  - Put keywords in a text file, one per line (keywords.txt)
  - Run:
      python lcsh_mapper.py keywords.txt output.csv

Dependencies:
  pip install requests rapidfuzz
"""

from __future__ import annotations

import csv
import re
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import requests
from rapidfuzz import fuzz


# -----------------------------
# Config
# -----------------------------
IDLOC_SUGGEST = "https://id.loc.gov/authorities/subjects/suggest/"
USER_AGENT = "lcsh-lcc-mapper/0.1"
REQUEST_TIMEOUT = 15
SLEEP_BETWEEN_CALLS_SEC = 0.15  # be polite
TOP_N_CANDIDATES = 8
MIN_SCORE_THRESHOLD = 72  # tune this

# Terms that are usually metadata/admin, not LCSH-worthy in your dataset
ADMIN_OR_NOISE = {
    "free", "offered", "purchased", "purchasing", "vendor",
    "incentive", "priorities", "need to know", "resource (disambiguation)",
    "institution", "university", "titles", "comparison", "method",
    # add your local “glue” tags here as you discover them
}

# Simple expansions for common shorthand (extend as needed)
EXPANSIONS = {
    "oer": "open educational resources",
    "um": "university of mississippi",
}


# -----------------------------
# Data models
# -----------------------------
@dataclass
class Candidate:
    label: str
    uri: str
    score: int


@dataclass
class Result:
    keyword_raw: str
    keyword_norm: str
    keyword_type: str
    lcsh_label: Optional[str]
    lcsh_uri: Optional[str]
    lcsh_score: Optional[int]
    lcc_letters: Optional[str]
    reason: str


# -----------------------------
# Normalization / classification
# -----------------------------
def normalize_keyword(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\(\)\[\]\{\}]", "", s)
    s = re.sub(r"[^\w\s\-\/]", " ", s)  # keep words, spaces, dash, slash
    s = re.sub(r"\s+", " ", s).strip()
    # expansion for common shorthands
    if s in EXPANSIONS:
        s = EXPANSIONS[s]
    return s


def classify_keyword(norm: str) -> str:
    if not norm or len(norm) < 3:
        return "NOISE"
    if norm in ADMIN_OR_NOISE:
        return "ADMIN"
    # crude but useful: single generic tokens often not topical
    if norm in {"work", "traditional", "resources"}:
        return "NOISE"
    # geo/org heuristics
    if "mississippi" in norm:
        return "GEO_ORG"
    if "university" in norm or "libraries" in norm or "library" == norm:
        # can still be topical, but often org-ish in your set
        return "GEO_ORG"
    return "TOPIC"


# -----------------------------
# LCSH lookup via id.loc.gov suggest
# -----------------------------
def lcsh_suggest(query: str) -> List[Tuple[str, str]]:
    """
    Returns a list of (label, uri) from the id.loc.gov LCSH suggest endpoint.
    Response format is JSON array: [query, labels[], urls[], ...]
    """
    params = {"q": query}
    headers = {"User-Agent": USER_AGENT}
    r = requests.get(IDLOC_SUGGEST, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()

    # Defensive parsing
    if not isinstance(data, list) or len(data) < 3:
        return []
    labels = data[1] or []
    uris = data[2] or []
    pairs = []
    for lbl, uri in zip(labels, uris):
        if isinstance(lbl, str) and isinstance(uri, str):
            pairs.append((lbl, uri))
    return pairs


def rank_candidates(keyword_norm: str, pairs: List[Tuple[str, str]], top_n: int = TOP_N_CANDIDATES) -> List[Candidate]:
    scored: List[Candidate] = []
    for label, uri in pairs:
        lbl_norm = normalize_keyword(label)

        # scoring: exact > phrase > fuzzy
        score = 0
        if lbl_norm == keyword_norm:
            score = 100
        elif keyword_norm in lbl_norm or lbl_norm in keyword_norm:
            score = max(score, 90)
        else:
            score = max(score, int(fuzz.token_set_ratio(keyword_norm, lbl_norm)))

        scored.append(Candidate(label=label, uri=uri, score=score))

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:top_n]


def choose_best(scored: List[Candidate]) -> Optional[Candidate]:
    if not scored:
        return None
    best = scored[0]
    if best.score < MIN_SCORE_THRESHOLD:
        return None
    return best


# -----------------------------
# LCSH -> LCC class letters mapping
# -----------------------------
KNOWN_LCSH_TO_LCC = {
    # LIS / libraries
    "information literacy": ["ZA"],
    "library science": ["Z"],
    "libraries": ["Z"],
    "library instruction": ["ZA"],
    "bibliometrics": ["Z"],
    "scientometrics": ["Z"],

    # education / pedagogy
    "higher education": ["LB"],
    "curriculum": ["LB"],
    "pedagogy": ["LB"],
    "open educational resources": ["LB"],

    # computing / web / security
    "computer security": ["QA", "TK"],
    "computer networks": ["TK", "QA"],
    "world wide web": ["TK", "QA"],

    # law / copyright
    "copyright": ["K"],
    "intellectual property": ["K"],

    # econ / soc / psych / poli sci (broad)
    "economics": ["HB"],
    "microeconomics": ["HB"],
    "political science": ["J"],
    "psychology": ["BF"],
    "sociology": ["HM"],
}


def map_lcsh_to_lcc_letters(lcsh_label: str) -> List[str]:
    """
    Map an LCSH label to 1+ LCC class letters using:
      1) direct known table
      2) fallback heuristics
    """
    s = normalize_keyword(lcsh_label)

    # 1) direct mapping table (best)
    if s in KNOWN_LCSH_TO_LCC:
        return KNOWN_LCSH_TO_LCC[s]

    # 2) fallback heuristics (good coverage)
    letters: List[str] = []

    # LIS
    if any(t in s for t in ["library", "libraries", "cataloging", "bibliometrics", "scholarly communication", "information literacy"]):
        letters.append("Z")  # or ZA, but Z is safer fallback

    # Education
    if any(t in s for t in ["education", "teaching", "learning", "curriculum", "pedagogy", "instruction"]):
        letters.append("LB")

    # Computing / web
    if any(t in s for t in ["computer", "computing", "web", "world wide web", "network", "cybersecurity", "security"]):
        letters.extend(["QA", "TK"])

    # Law
    if any(t in s for t in ["copyright", "intellectual property", "law", "legal"]):
        letters.append("K")

    # Social sciences general (very rough)
    if any(t in s for t in ["economics", "microeconomics"]):
        letters.append("HB")
    if "political" in s:
        letters.append("J")
    if "psychology" in s:
        letters.append("BF")
    if "sociology" in s:
        letters.append("HM")

    # Arts / media
    if any(t in s for t in ["visual arts", "art"]):
        letters.append("N")
    if any(t in s for t in ["media", "communication", "multimedia"]):
        letters.append("P")

    # de-dup while preserving order
    seen = set()
    out = []
    for x in letters:
        if x not in seen:
            seen.add(x)
            out.append(x)

    return out or []


# -----------------------------
# Pipeline
# -----------------------------
def process_keyword(keyword_raw: str) -> Result:
    k_norm = normalize_keyword(keyword_raw)
    k_type = classify_keyword(k_norm)

    if k_type in {"ADMIN", "NOISE"}:
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            reason="Skipped (admin/noise keyword)"
        )

    # LCSH suggest + rank
    try:
        pairs = lcsh_suggest(k_norm)
        time.sleep(SLEEP_BETWEEN_CALLS_SEC)
    except Exception as e:
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            reason=f"Lookup failed: {e}"
        )

    scored = rank_candidates(k_norm, pairs)
    best = choose_best(scored)

    if not best:
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            reason="No confident LCSH match"
        )

    lcc = map_lcsh_to_lcc_letters(best.label)
    return Result(
        keyword_raw=keyword_raw,
        keyword_norm=k_norm,
        keyword_type=k_type,
        lcsh_label=best.label,
        lcsh_uri=best.uri,
        lcsh_score=best.score,
        lcc_letters=";".join(lcc) if lcc else None,
        reason="OK" if lcc else "OK (no LCC letter inferred)"
    )


def read_keywords(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    return [ln for ln in lines if ln]


def write_csv(results: List[Result], out_path: str) -> None:
    fields = [
        "keyword_raw",
        "keyword_norm",
        "keyword_type",
        "lcsh_label",
        "lcsh_uri",
        "lcsh_score",
        "lcc_letters",
        "reason",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: getattr(r, k) for k in fields})


def main(argv: List[str]) -> int:
    if len(argv) < 3:
        print("Usage: python lcsh_mapper.py <keywords.txt> <output.csv>")
        return 2

    keywords_path = argv[1]
    out_path = argv[2]

    keywords = read_keywords(keywords_path)
    results = [process_keyword(k) for k in keywords]
    write_csv(results, out_path)

    # Simple summary
    ok = sum(1 for r in results if r.reason.startswith("OK"))
    skipped = sum(1 for r in results if "Skipped" in r.reason)
    nomatch = sum(1 for r in results if r.reason == "No confident LCSH match")
    print(f"Done. OK={ok}, Skipped={skipped}, NoMatch={nomatch}. Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

"""
LCSH + LCC class-letter mapper (Inference-enabled v0.2 + terminal logging)

Edits in this version:
- Adds SYNONYMS + extra_variants()
- Plugs extra_variants() into generate_queries() so you get:
  - hyphen/space/no-hyphen variants
  - basic singular/plural toggles for single-token queries
  - synonym-based query expansions (your “inference” layer)

Usage:
  python lcsh_mapper.py keywords.txt output.csv --verbose
  python lcsh_mapper.py keywords.txt output.csv --quiet

Dependencies:
  pip install requests rapidfuzz
"""

from __future__ import annotations

import csv
import re
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import requests
from rapidfuzz import fuzz


# -----------------------------
# Config
# -----------------------------
IDLOC_SUGGEST = "https://id.loc.gov/authorities/subjects/suggest/"
USER_AGENT = "lcsh-lcc-mapper/0.2"
REQUEST_TIMEOUT = 15
SLEEP_BETWEEN_CALLS_SEC = 0.15  # be polite

TOP_N_CANDIDATES = 10

# Two thresholds:
# - STRICT: only accept very confident matches
# - INFERRED: accept decent matches but flag them as inferred
MIN_SCORE_STRICT = 72
MIN_SCORE_INFERRED = 58

# Cap total queries per keyword so we don't hammer the endpoint
MAX_QUERIES_PER_KEYWORD = 10  # bumped up because we're adding synonym variants

# Terms that are usually metadata/admin, not LCSH-worthy in your dataset
ADMIN_OR_NOISE = {
    "free", "offered", "purchased", "purchasing", "vendor",
    "incentive", "priorities", "need to know", "resource (disambiguation)",
    "institution", "university", "titles", "comparison", "method",
    # add your local “glue” tags here as you discover them
}

# Simple expansions for common shorthand / local terms (extend as needed)
EXPANSIONS: Dict[str, str] = {
    "oer": "open educational resources",
    "um": "university of mississippi",
    # examples you may want:
    "e-book": "electronic books",
    "ebook": "electronic books",
    "ebooks": "electronic books",
    "dda": "demand driven acquisitions",
    "ebrary": "electronic books",
}

STOPWORDS = {"and", "or", "of", "the", "a", "an", "for", "to", "in", "on", "with", "by", "at", "from"}

# Generic tails that often reduce match quality
GENERIC_TAILS = {"management", "studies", "methods", "resources", "systems", "services"}

# Candidate “looks-like” penalties to reduce bad disambiguations
PLACE_MARKERS = {"ill.", "tas.", "france", "chicago", "miss.", "ala.", "n.y.", "calif."}
BAD_ENTITY_MARKERS = {"building", "bay", "street", "avenue", "airport", "bubble"}  # tune as you see patterns


# -----------------------------
# Synonym / inference layer (your add)
# -----------------------------
SYNONYMS = {
    "co-citation": ["citation analysis", "bibliometrics", "scientometrics"],
    "data science": ["data mining", "big data"],
    "engineering management": ["management", "industrial management"],
    "media studies": ["mass media", "communication"],
    "mathematics education": ["mathematics -- study and teaching", "mathematics--study and teaching"],
    "library instruction": ["information literacy", "library instruction"],
    "demand driven acquisitions": ["acquisitions (libraries)", "collection development (libraries)"],
}


def extra_variants(norm: str) -> List[str]:
    """
    Extra NLP-lite variants:
    - hyphen variants: "e-learning" -> "e learning" and "elearning"
    - basic singular/plural toggle for 1-token queries
    - synonym expansions (domain inference)
    """
    v: List[str] = []

    # hyphen variants
    if "-" in norm:
        v.append(norm.replace("-", " "))
        v.append(norm.replace("-", ""))

    # simple plural/singular toggles (very basic)
    toks = norm.split()
    if len(toks) == 1:
        t = toks[0]
        if t.endswith("s") and len(t) > 3:
            v.append(t[:-1])
        else:
            v.append(t + "s")

    # synonym expansions
    if norm in SYNONYMS:
        v.extend(SYNONYMS[norm])

    return v


# -----------------------------
# Simple terminal logger
# -----------------------------
class Logger:
    def __init__(self, verbose: bool = False, quiet: bool = False):
        self.verbose = verbose
        self.quiet = quiet

    def info(self, msg: str) -> None:
        if not self.quiet:
            print(msg, file=sys.stderr)

    def debug(self, msg: str) -> None:
        if self.verbose and not self.quiet:
            print(msg, file=sys.stderr)

    def warn(self, msg: str) -> None:
        if not self.quiet:
            print(f"[WARN] {msg}", file=sys.stderr)

    def error(self, msg: str) -> None:
        print(f"[ERROR] {msg}", file=sys.stderr)


# -----------------------------
# Data models
# -----------------------------
@dataclass
class Candidate:
    label: str
    uri: str
    score: int
    base_score: int
    penalty: int


@dataclass
class Result:
    keyword_raw: str
    keyword_norm: str
    keyword_type: str
    lcsh_label: Optional[str]
    lcsh_uri: Optional[str]
    lcsh_score: Optional[int]
    lcc_letters: Optional[str]
    match_mode: str               # STRICT / INFERRED / NONE / SKIPPED / ERROR
    queries_tried: str            # semicolon-joined
    top_candidates: str           # compact debug string
    reason: str


# -----------------------------
# Normalization / classification
# -----------------------------
def normalize_keyword(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\(\)\[\]\{\}]", "", s)
    s = re.sub(r"[^\w\s\-\/]", " ", s)  # keep words, spaces, dash, slash
    s = re.sub(r"\s+", " ", s).strip()
    if s in EXPANSIONS:
        s = EXPANSIONS[s]
    return s


def classify_keyword(norm: str) -> str:
    if not norm or len(norm) < 3:
        return "NOISE"
    if norm in ADMIN_OR_NOISE:
        return "ADMIN"
    if norm in {"work", "traditional", "resources"}:
        return "NOISE"
    if "mississippi" in norm:
        return "GEO_ORG"
    if "university" in norm or "libraries" in norm or norm == "library":
        return "GEO_ORG"
    return "TOPIC"


# -----------------------------
# Query generation (alternatives)
# -----------------------------
def generate_queries(norm: str) -> List[str]:
    if not norm:
        return []

    queries: List[str] = [norm]

    # Split on "and/or", slashes, commas, semicolons
    parts = re.split(r"\s+(?:and|or)\s+|\/|,|;", norm)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > 1:
        queries.extend(parts)

    # Stopword removal
    toks = [t for t in norm.split() if t not in STOPWORDS]
    if len(toks) >= 2:
        queries.append(" ".join(toks))

    # Drop a generic tail word if present and there are enough tokens
    if toks and toks[-1] in GENERIC_TAILS and len(toks) >= 3:
        queries.append(" ".join(toks[:-1]))

    # Add NLP-lite variants + synonym expansions
    queries.extend(extra_variants(norm))

    # De-dup preserve order + cap
    seen = set()
    out: List[str] = []
    for q in queries:
        qn = normalize_keyword(q)  # normalize each query variant
        if qn and qn not in seen:
            seen.add(qn)
            out.append(qn)
        if len(out) >= MAX_QUERIES_PER_KEYWORD:
            break
    return out


# -----------------------------
# LCSH lookup via id.loc.gov suggest
# -----------------------------
def lcsh_suggest(query: str) -> List[Tuple[str, str]]:
    params = {"q": query}
    headers = {"User-Agent": USER_AGENT}
    r = requests.get(IDLOC_SUGGEST, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()

    if not isinstance(data, list) or len(data) < 3:
        return []
    labels = data[1] or []
    uris = data[2] or []

    pairs: List[Tuple[str, str]] = []
    for lbl, uri in zip(labels, uris):
        if isinstance(lbl, str) and isinstance(uri, str):
            pairs.append((lbl, uri))
    return pairs


# -----------------------------
# Candidate scoring + disambiguation penalties
# -----------------------------
def base_similarity_score(keyword_norm: str, label_norm: str) -> int:
    if label_norm == keyword_norm:
        return 100
    if keyword_norm in label_norm or label_norm in keyword_norm:
        return 90
    return int(fuzz.token_set_ratio(keyword_norm, label_norm))


def candidate_penalty(keyword_norm: str, keyword_type: str, label: str) -> int:
    lbl_low = label.strip().lower()
    penalty = 0
    has_parens = "(" in lbl_low and ")" in lbl_low

    if has_parens and keyword_type == "TOPIC":
        penalty += 12

    if keyword_type != "GEO_ORG":
        if any(m in lbl_low for m in PLACE_MARKERS):
            penalty += 10
        if any(m in lbl_low for m in BAD_ENTITY_MARKERS):
            penalty += 8

    if len(keyword_norm.split()) == 1:
        if has_parens:
            penalty += 8
        if ":" in lbl_low:
            penalty += 6

    if keyword_norm in {"citation", "citations"} and "plane" in lbl_low:
        penalty += 25

    return penalty


def rank_candidates(keyword_norm: str, keyword_type: str, pairs: List[Tuple[str, str]], top_n: int = TOP_N_CANDIDATES) -> List[Candidate]:
    scored: List[Candidate] = []

    for label, uri in pairs:
        lbl_norm = normalize_keyword(label)
        base = base_similarity_score(keyword_norm, lbl_norm)
        pen = candidate_penalty(keyword_norm, keyword_type, label)
        final = max(base - pen, 0)
        scored.append(Candidate(label=label, uri=uri, score=final, base_score=base, penalty=pen))

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:top_n]


def choose_best(scored: List[Candidate]) -> Tuple[Optional[Candidate], str]:
    if not scored:
        return None, "NONE"
    best = scored[0]
    if best.score >= MIN_SCORE_STRICT:
        return best, "STRICT"
    if best.score >= MIN_SCORE_INFERRED:
        return best, "INFERRED"
    return None, "NONE"


def format_top_candidates(scored: List[Candidate], k: int = 5) -> str:
    out = []
    for c in scored[:k]:
        out.append(f"{c.label}|{c.score}(b{c.base_score}-p{c.penalty})")
    return "; ".join(out)


# -----------------------------
# LCSH -> LCC class letters mapping
# -----------------------------
import re
from typing import List, Tuple

# Tier 1: exact, keep small & high-confidence
KNOWN_LCSH_TO_LCC = {
    "information literacy": ["ZA"],
    "library instruction": ["ZA"],
    "library science": ["Z"],
    "libraries": ["Z"],
    "bibliometrics": ["Z"],
    "scientometrics": ["Z"],
    "electronic books": ["Z"],
    "open educational resources": ["LB"],
}

# Tier 2: scalable rule set (ordered, first-hit or multi-hit)
# Each rule: (pattern, [letters], reason_tag)
LCC_RULES: List[Tuple[re.Pattern, List[str], str]] = [
    # --- Library & Information Science ---
    (re.compile(r"\b(library|libraries|librarianship|cataloging|metadata|archives|archival|information literacy)\b", re.I), ["Z"], "LIS"),
    (re.compile(r"\b(information literacy|library instruction)\b", re.I), ["ZA"], "LIS-instruction"),
    (re.compile(r"\b(bibliometric|scientometric|citation analysis|altmetric)\b", re.I), ["Z"], "LIS-metrics"),
    (re.compile(r"\b(electronic books?|ebooks?)\b", re.I), ["Z"], "LIS-ebooks"),

    # --- Education ---
    (re.compile(r"\b(education|teaching|learning|curriculum|pedagogy|instruction|students?|faculty)\b", re.I), ["LB"], "Education"),

    # --- Computing / IT ---
    (re.compile(r"\b(computer|computing|software|programming|algorithms?|data structures?)\b", re.I), ["QA"], "Computing-QA"),
    (re.compile(r"\b(network|internet|world wide web|web|cybersecurity|security|cryptography)\b", re.I), ["TK"], "Computing-TK"),

    # --- Law ---
    (re.compile(r"\b(copyright|intellectual property|law|legal|licensing|patents?|trademark)\b", re.I), ["K"], "Law"),

    # --- Business / Management ---
    (re.compile(r"\b(marketing|advertising|business|management|leadership|entrepreneurship|finance|accounting)\b", re.I), ["HF"], "Business"),

    # --- Health / Medicine ---
    (re.compile(r"\b(medicine|medical|health|clinical|nursing|public health|epidemiolog)\b", re.I), ["R"], "Health"),

    # --- Social sciences umbrella ---
    (re.compile(r"\b(sociolog|social science|public opinion|survey|qualitative|quantitative|research method|methodology)\b", re.I), ["H"], "SocialSci-umbrella"),
    (re.compile(r"\b(psycholog|behavior|behaviour|attitude|personality)\b", re.I), ["BF"], "Psychology"),
    (re.compile(r"\b(political science|politics|government|policy|elections?)\b", re.I), ["J"], "PoliticalSci"),
    (re.compile(r"\b(economic|economics|microeconomics|macroeconomics)\b", re.I), ["HB"], "Economics"),

    # --- Communication / Media ---
    (re.compile(r"\b(media|communication|journalism|mass media)\b", re.I), ["P"], "Media"),
]

def map_lcsh_to_lcc_letters(lcsh_label: str) -> List[str]:
    s = normalize_keyword(lcsh_label)

    # Tier 1: exact
    if s in KNOWN_LCSH_TO_LCC:
        return KNOWN_LCSH_TO_LCC[s]

    letters: List[str] = []
    for pattern, add_letters, _tag in LCC_RULES:
        if pattern.search(lcsh_label):
            letters.extend(add_letters)

    # de-dup preserve order
    seen = set()
    out = []
    for x in letters:
        if x not in seen:
            seen.add(x)
            out.append(x)

    return out


# -----------------------------
# Pipeline
# -----------------------------
def process_keyword(keyword_raw: str, logger: Logger, log_topk: int = 5, idx: int = 0, total: int = 0) -> Result:
    k_norm = normalize_keyword(keyword_raw)
    k_type = classify_keyword(k_norm)

    prefix = f"[{idx}/{total}] " if total else ""
    logger.info(f"{prefix}Keyword: '{keyword_raw}' -> norm='{k_norm}' type={k_type}")

    if k_type in {"ADMIN", "NOISE"}:
        logger.debug(f"{prefix}  -> SKIP ({k_type})")
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            match_mode="SKIPPED",
            queries_tried="",
            top_candidates="",
            reason="Skipped (admin/noise keyword)",
        )

    queries = generate_queries(k_norm)
    logger.debug(f"{prefix}  Queries tried ({len(queries)}): {queries}")

    all_pairs: List[Tuple[str, str]] = []
    try:
        for q in queries:
            pairs = lcsh_suggest(q)
            all_pairs.extend(pairs)
            logger.debug(f"{prefix}    suggest(q='{q}') -> {len(pairs)} candidates")
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
    except Exception as e:
        logger.error(f"{prefix}  Lookup failed: {e}")
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            match_mode="ERROR",
            queries_tried=";".join(queries),
            top_candidates="",
            reason=f"Lookup failed: {e}",
        )

    scored = rank_candidates(k_norm, k_type, all_pairs, top_n=TOP_N_CANDIDATES)
    logger.debug(f"{prefix}  Top candidates: {format_top_candidates(scored, k=log_topk)}")

    best, mode = choose_best(scored)
    if not best:
        logger.warn(f"{prefix}  -> NONE (no match >= {MIN_SCORE_INFERRED})")
        return Result(
            keyword_raw=keyword_raw,
            keyword_norm=k_norm,
            keyword_type=k_type,
            lcsh_label=None,
            lcsh_uri=None,
            lcsh_score=None,
            lcc_letters=None,
            match_mode="NONE",
            queries_tried=";".join(queries),
            top_candidates=format_top_candidates(scored),
            reason="No confident LCSH match",
        )

    lcc = map_lcsh_to_lcc_letters(best.label)
    lcc_str = ";".join(lcc) if lcc else None

    if mode == "STRICT":
        reason = "OK" if lcc_str else "OK (no LCC letter inferred)"
    else:
        reason = "INFERRED_LCSH" if lcc_str else "INFERRED_LCSH (no LCC letter inferred)"

    logger.info(f"{prefix}  -> {mode}: '{best.label}' score={best.score} LCC={lcc_str or '-'}")

    return Result(
        keyword_raw=keyword_raw,
        keyword_norm=k_norm,
        keyword_type=k_type,
        lcsh_label=best.label,
        lcsh_uri=best.uri,
        lcsh_score=best.score,
        lcc_letters=lcc_str,
        match_mode=mode,
        queries_tried=";".join(queries),
        top_candidates=format_top_candidates(scored),
        reason=reason,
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
        "match_mode",
        "queries_tried",
        "top_candidates",
        "reason",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: getattr(r, k) for k in fields})


def parse_args(argv: List[str]) -> Tuple[str, str, bool, bool, int]:
    if len(argv) < 3:
        raise ValueError("Usage: python lcsh_mapper.py <keywords.txt> <output.csv> [--verbose|--quiet] [--log-topk N]")

    keywords_path = argv[1]
    out_path = argv[2]

    verbose = "--verbose" in argv or "-v" in argv
    quiet = "--quiet" in argv or "-q" in argv

    log_topk = 5
    if "--log-topk" in argv:
        i = argv.index("--log-topk")
        if i + 1 >= len(argv):
            raise ValueError("--log-topk requires an integer")
        log_topk = int(argv[i + 1])

    if quiet and verbose:
        verbose = False

    return keywords_path, out_path, verbose, quiet, log_topk


def main(argv: List[str]) -> int:
    try:
        keywords_path, out_path, verbose, quiet, log_topk = parse_args(argv)
    except Exception as e:
        print(str(e), file=sys.stderr)
        return 2

    logger = Logger(verbose=verbose, quiet=quiet)

    keywords = read_keywords(keywords_path)
    total = len(keywords)
    logger.info(f"Loaded {total} keywords from: {keywords_path}")

    results: List[Result] = []
    for i, k in enumerate(keywords, start=1):
        results.append(process_keyword(k, logger=logger, log_topk=log_topk, idx=i, total=total))

    write_csv(results, out_path)

    ok_strict = sum(1 for r in results if r.match_mode == "STRICT")
    ok_infer = sum(1 for r in results if r.match_mode == "INFERRED")
    skipped = sum(1 for r in results if r.match_mode == "SKIPPED")
    nomatch = sum(1 for r in results if r.match_mode == "NONE")
    errors = sum(1 for r in results if r.match_mode == "ERROR")

    logger.info(
        f"Done. STRICT={ok_strict}, INFERRED={ok_infer}, "
        f"SKIPPED={skipped}, NONE={nomatch}, ERROR={errors}. "
        f"Wrote: {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
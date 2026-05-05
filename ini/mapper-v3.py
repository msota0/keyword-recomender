"""
LCSH + LCC class-letter mapper (Inference-enabled v0.3 + terminal logging)

What’s new vs your v0.2:
- Fixes bad disambiguations for single-token queries (e.g., "citation" -> avoids "Citation automobile")
  - containment scoring now decays with length gap (instead of always 90)
  - adds length-based penalty for single-token keywords matching long labels
  - adds "bad sense" markers (automobile/aircraft/etc.) + numeric-title penalties for generic words like "survey"
- Adds SYNONYMS + extra_variants() and plugs them into generate_queries()
- Expands LCC mapping with Tier 2 rules for common “no-letter” headings:
  - academic writing (PE), publishing (Z), engineering/engineering ethics (TA/BJ),
    literacy (LC), neurosciences (QP), operations research (T57), survey methods (HA),
    perception (BF), numbers (QA), librarians (Z), adventure/adventurers (GV)

Usage:
  python lcsh_mapper.py keywords.txt output.csv --verbose
  python lcsh_mapper.py keywords.txt output.csv --quiet
  python lcsh_mapper.py keywords.txt output.csv --log-topk 8 --verbose

Dependencies:
  pip install requests rapidfuzz
"""

from __future__ import annotations

import csv
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests
from rapidfuzz import fuzz


# -----------------------------
# Config
# -----------------------------
IDLOC_SUGGEST = "https://id.loc.gov/authorities/subjects/suggest/"
USER_AGENT = "lcsh-lcc-mapper/0.3"
REQUEST_TIMEOUT = 15
SLEEP_BETWEEN_CALLS_SEC = 0.15  # be polite

TOP_N_CANDIDATES = 10

# Two thresholds:
# - STRICT: only accept very confident matches
# - INFERRED: accept decent matches but flag them as inferred
MIN_SCORE_STRICT = 72
MIN_SCORE_INFERRED = 58

# Cap total queries per keyword so we don't hammer the endpoint
MAX_QUERIES_PER_KEYWORD = 10

# Terms that are usually metadata/admin, not LCSH-worthy in your dataset
ADMIN_OR_NOISE = {
    "free", "offered", "purchased", "purchasing", "vendor",
    "incentive", "priorities", "need to know", "resource (disambiguation)",
    "institution", "university", "titles", "comparison", "method",
}

# Simple expansions for common shorthand / local terms
EXPANSIONS: Dict[str, str] = {
    "oer": "open educational resources",
    "um": "university of mississippi",
    "e-book": "electronic books",
    "ebook": "electronic books",
    "ebooks": "electronic books",
    "dda": "demand driven acquisitions",
    "ebrary": "electronic books",
}

STOPWORDS = {"and", "or", "of", "the", "a", "an", "for", "to", "in", "on", "with", "by", "at", "from"}

# Generic tails that often reduce match quality
GENERIC_TAILS = {"management", "studies", "methods", "resources", "systems", "services", "applications"}

# Candidate “looks-like” penalties to reduce bad disambiguations
PLACE_MARKERS = {"ill.", "tas.", "france", "chicago", "miss.", "ala.", "n.y.", "calif."}
BAD_ENTITY_MARKERS = {"building", "bay", "street", "avenue", "airport", "bubble"}

# Extra “bad senses” for generic one-word queries (tune as you see patterns)
BAD_SENSE_MARKERS = {
    "automobile", "car", "vehicle", "aircraft", "plane", "airport",
    "battle", "war", "bubble", "crash", "riot", "massacre",
}


# -----------------------------
# Synonym / inference layer
# -----------------------------
SYNONYMS: Dict[str, List[str]] = {
    "co-citation": ["citation analysis", "bibliometrics", "scientometrics"],
    "data science": ["data mining", "big data"],
    "engineering management": ["management", "industrial management"],
    "media studies": ["mass media", "communication"],
    "mathematics education": ["mathematics -- study and teaching", "mathematics--study and teaching"],
    "library instruction": ["information literacy", "library instruction"],
    "demand driven acquisitions": ["acquisitions (libraries)", "collection development (libraries)"],

    # helpful additions
    "archives management": ["archives", "archival administration", "records management"],
    "archival management": ["archives", "archival administration", "records management"],

    # Q-methodology normalization (method umbrella)
    "q methodology": ["q technique"],
    "q-methodology": ["q technique"],
    "q methodology applications": ["q technique"],
    "q-methodology applications": ["q technique"],
}


def extra_variants(norm: str) -> List[str]:
    """
    NLP-lite variants:
    - hyphen variants: "e-learning" -> "e learning" and "elearning"
    - basic singular/plural toggle for 1-token queries
    - synonym expansions (domain inference)
    - strip trailing "applications" to improve recall
    """
    v: List[str] = []

    # hyphen variants
    if "-" in norm:
        v.append(norm.replace("-", " "))
        v.append(norm.replace("-", ""))

    # strip a generic trailing token like "applications"
    if norm.endswith(" applications"):
        v.append(norm.replace(" applications", ""))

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

    # Drop a generic tail token if present and there are enough tokens
    if toks and toks[-1] in GENERIC_TAILS and len(toks) >= 3:
        queries.append(" ".join(toks[:-1]))

    # Add NLP-lite variants + synonym expansions
    queries.extend(extra_variants(norm))

    # De-dup preserve order + cap
    seen = set()
    out: List[str] = []
    for q in queries:
        qn = normalize_keyword(q)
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
    """
    Fixes over-boosting for single-token containment.
    Previously: keyword in label => 90 (bad for "citation" -> "Citation automobile")
    Now: containment score decays with length gap.
    """
    kw_toks = keyword_norm.split()
    lb_toks = label_norm.split()

    if label_norm == keyword_norm:
        return 100

    if keyword_norm in label_norm or label_norm in keyword_norm:
        gap = abs(len(lb_toks) - len(kw_toks))

        # For single-token keyword, avoid auto-winning long labels
        if len(kw_toks) == 1 and len(lb_toks) > 1:
            return max(70 - 5 * (len(lb_toks) - 1), 45)

        # Otherwise mild decay
        return max(90 - 4 * gap, 70)

    return int(fuzz.token_set_ratio(keyword_norm, label_norm))


def candidate_penalty(keyword_norm: str, keyword_type: str, label: str) -> int:
    lbl_low = label.strip().lower()
    penalty = 0
    has_parens = "(" in lbl_low and ")" in lbl_low

    kw_toks = keyword_norm.split()
    lb_toks = normalize_keyword(label).split()

    # Parenthetical disambiguation often means specific entity; penalize for topic queries
    if has_parens and keyword_type == "TOPIC":
        penalty += 12

    # Places/buildings: penalize unless keyword is GEO_ORG
    if keyword_type != "GEO_ORG":
        if any(m in lbl_low for m in PLACE_MARKERS):
            penalty += 10
        if any(m in lbl_low for m in BAD_ENTITY_MARKERS):
            penalty += 8

    # Length penalty for single-token keywords matching long labels
    if len(kw_toks) == 1 and len(lb_toks) > 1:
        penalty += 6 * (len(lb_toks) - 1)

    # Bad-sense markers for generic single-token keywords
    if len(kw_toks) == 1 and any(m in lbl_low for m in BAD_SENSE_MARKERS):
        penalty += 20

    # Punish named survey/report titles when keyword is generic "survey"
    if keyword_norm == "survey" and any(ch.isdigit() for ch in lbl_low):
        penalty += 18

    # Punish "Mississippi Bubble, France, 1720" when keyword is "mississippi"
    if keyword_norm == "mississippi" and ("," in lbl_low and any(ch.isdigit() for ch in lbl_low)):
        penalty += 25

    # Keep your very specific anti-plane rule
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
# LCSH -> LCC class letters mapping (Tier 1 + Tier 2 rules)
# -----------------------------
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
    "q technique": ["H"],  # umbrella research-method mapping
}

# Tier 2: scalable rule set (ordered; multi-hit allowed)
# Each rule: (pattern, [letters], reason_tag)
LCC_RULES: List[Tuple[re.Pattern, List[str], str]] = [
    # --- Library & Information Science ---
    (re.compile(r"\b(library|libraries|librarianship|cataloging|metadata|archives|archival|information literacy)\b", re.I), ["Z"], "LIS"),
    (re.compile(r"\b(information literacy|library instruction)\b", re.I), ["ZA"], "LIS-instruction"),
    (re.compile(r"\b(bibliometric|scientometric|citation analysis|altmetric)\b", re.I), ["Z"], "LIS-metrics"),
    (re.compile(r"\b(electronic books?|ebooks?)\b", re.I), ["Z"], "LIS-ebooks"),
    (re.compile(r"\blibrarians\b", re.I), ["Z"], "LIS-people"),

    # --- Education ---
    (re.compile(r"\b(education|teaching|learning|curriculum|pedagogy|instruction|students?|faculty)\b", re.I), ["LB"], "Education"),
    (re.compile(r"\bmathematics\s*--\s*study and teaching\b", re.I), ["QA", "LB"], "MathEd"),

    # --- Computing / IT ---
    (re.compile(r"\b(computer|computing|software|programming|algorithms?|data structures?)\b", re.I), ["QA"], "Computing-QA"),
    (re.compile(r"\b(network|internet|world wide web|web|cybersecurity|security|cryptography)\b", re.I), ["TK"], "Computing-TK"),

    # --- Law ---
    (re.compile(r"\b(copyright|intellectual property|law|legal|licensing|patents?|trademark)\b", re.I), ["K"], "Law"),

    # --- Business / Management ---
    (re.compile(r"\b(marketing|advertising|business|management|leadership|entrepreneurship|finance|accounting)\b", re.I), ["HF"], "Business"),

    # --- Engineering ---
    (re.compile(r"\bengineering ethics\b", re.I), ["TA", "BJ"], "EngineeringEthics"),
    (re.compile(r"\bengineering\b", re.I), ["TA"], "Engineering"),

    # --- Health / Medicine ---
    (re.compile(r"\b(medicine|medical|health|clinical|nursing|public health|epidemiolog)\b", re.I), ["R"], "Health"),
    (re.compile(r"\b(neuroscience|neurosciences)\b", re.I), ["QP"], "Neuroscience"),

    # --- Social sciences umbrella / methods ---
    (re.compile(r"\b(surveys?|survey research)\b", re.I), ["HA"], "SurveyMethod"),
    (re.compile(r"\b(qualitative|quantitative|research method|methodology)\b", re.I), ["H"], "MethodUmbrella"),
    (re.compile(r"\b(psycholog|behavior|behaviour|attitude|personality)\b", re.I), ["BF"], "Psychology"),
    (re.compile(r"\bperception\b", re.I), ["BF"], "Perception"),
    (re.compile(r"\b(political science|politics|government|policy|elections?)\b", re.I), ["J"], "PoliticalSci"),
    (re.compile(r"\b(economic|economics|microeconomics|macroeconomics)\b", re.I), ["HB"], "Economics"),
    (re.compile(r"\boperations research\b", re.I), ["T57"], "OperationsResearch"),

    # --- Writing / publishing ---
    (re.compile(r"\bacademic writing\b", re.I), ["PE"], "AcademicWriting"),
    (re.compile(r"\b(publishing|publishers|book industries)\b", re.I), ["Z"], "Publishing"),

    # --- Literacy ---
    (re.compile(r"\bliteracy\b", re.I), ["LC"], "Literacy"),

    # --- Math / Numbers ---
    (re.compile(r"\bnumber(s)?\b", re.I), ["QA"], "Math-Number"),

    # --- Communication / Media ---
    (re.compile(r"\b(media|communication|journalism|mass media)\b", re.I), ["P"], "Media"),

    # --- Adventure (optional; can be noisy) ---
    (re.compile(r"\badventure and adventurers\b", re.I), ["GV"], "Adventure"),
]


def map_lcsh_to_lcc_letters(lcsh_label: str) -> List[str]:
    s = normalize_keyword(lcsh_label)

    # Tier 1 exact
    if s in KNOWN_LCSH_TO_LCC:
        return KNOWN_LCSH_TO_LCC[s]

    letters: List[str] = []
    for pattern, add_letters, _tag in LCC_RULES:
        if pattern.search(lcsh_label):
            letters.extend(add_letters)

    # de-dup preserve order
    seen = set()
    out: List[str] = []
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
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime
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
REQUEST_TIMEOUT = 6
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
    # Library / Information science
    "information literacy": ["ZA"], "library science": ["Z"], "libraries": ["Z"],
    "library instruction": ["ZA"], "bibliometrics": ["Z"], "scientometrics": ["Z"],
    "information retrieval": ["ZA", "QA"],
    # Education
    "higher education": ["LB"], "curriculum": ["LB"], "pedagogy": ["LB"],
    "open educational resources": ["LB"], "education": ["L"], "teaching": ["LB"], "learning": ["LB"],
    # Computer science / Engineering
    "computer science": ["QA"], "artificial intelligence": ["QA"], "machine learning": ["QA"],
    "deep learning": ["QA"], "data science": ["QA"], "algorithms": ["QA"],
    "data structures": ["QA"], "computer security": ["QA", "TK"], "cybersecurity": ["QA", "TK"],
    "computer networks": ["TK", "QA"], "world wide web": ["TK", "QA"],
    "human computer interaction": ["QA"], "software engineering": ["QA"],
    "robotics": ["TJ", "QA"], "electrical engineering": ["TK"], "electronics": ["TK"],
    "nanotechnology": ["T", "QC"], "materials science": ["TA", "QC"], "engineering materials": ["TA"],
    # Mathematics / Statistics
    "mathematics": ["QA"], "statistics": ["QA"], "mathematical statistics": ["QA"], "probability": ["QA"],
    # Physics
    "physics": ["QC"], "optics": ["QC"], "photonics": ["QC"], "quantum mechanics": ["QC"],
    "thermodynamics": ["QC"], "electromagnetism": ["QC"], "nuclear physics": ["QC"],
    "biophysics": ["QC", "QH"], "spectroscopy": ["QC"], "fluorescence": ["QC", "QD"],
    "photochemistry": ["QD", "QC"],
    # Chemistry
    "chemistry": ["QD"], "organic chemistry": ["QD"], "inorganic chemistry": ["QD"],
    "physical chemistry": ["QD"], "analytical chemistry": ["QD"], "biochemistry": ["QP", "QD"],
    "environmental chemistry": ["QD", "TD"], "polymer chemistry": ["QD"],
    "computational chemistry": ["QD", "QA"], "electrochemistry": ["QD"],
    "medicinal chemistry": ["QD", "RS"], "mass spectrometry": ["QD"], "chromatography": ["QD"],
    "mass spectrometry imaging": ["QD", "RC"], "metabolomics": ["QP", "QD"],
    "proteomics": ["QP", "QD"], "genomics": ["QH", "QP"],
    "hydrogen peroxide": ["QD"], "hydrogen sulfide": ["QD"], "sulfur": ["QD"],
    "sulfur compounds": ["QD"], "sulfur compounds in biology": ["QD", "QP"],
    "molecular sensors": ["QD", "TK"], "ion detection": ["QD"],
    "chemical sensors": ["QD", "TK"],
    "metabolomics and mass spectrometry studies": ["QP", "QD"],
    "molecular sensors and ion detection": ["QD", "TK"],
    "mass spectrometry techniques and applications": ["QD"],
    # Biology / Life sciences
    "biology": ["QH"], "cell biology": ["QH"], "molecular biology": ["QH"],
    "genetics": ["QH"], "evolutionary biology": ["QH"], "ecology": ["QH"],
    "botany": ["QK"], "zoology": ["QL"], "microbiology": ["QR"], "bacteriology": ["QR"],
    "bacteria": ["QR"], "virology": ["QR"], "immunology": ["QR"],
    "computational biology": ["QH", "QA"], "systems biology": ["QH", "QP"],
    "bioinformatics": ["QH", "QA"], "structural biology": ["QH", "QP"],
    "neuroscience": ["QP"], "neurobiology": ["QP"],
    # Physiology / Biochemistry
    "physiology": ["QP"], "metabolism": ["QP"], "enzymology": ["QP"],
    "pharmacology": ["QP", "RS"],
    # Medicine / Health sciences
    "medicine": ["R"], "internal medicine": ["RC"], "clinical medicine": ["RC"],
    "pathology": ["RB"], "oncology": ["RC"], "cardiology": ["RC"],
    "neurology": ["RC"], "psychiatry": ["RC"], "public health": ["RA"],
    "epidemiology": ["RA"], "pharmacy": ["RS"], "pharmaceutical sciences": ["RS"],
    "drug delivery": ["RS"],
    # Environmental / Earth sciences
    "environmental science": ["TD", "GE"], "environmental sciences": ["TD", "GE"],
    "geology": ["QE"], "geochemistry": ["QE", "QD"], "climate change": ["QC", "GE"],
    "oceanography": ["GC"], "atmospheric science": ["QC"],
    # Social sciences
    "political science": ["J"], "economics": ["HB"], "microeconomics": ["HB"],
    "macroeconomics": ["HB"], "sociology": ["HM"], "psychology": ["BF"],
    "anthropology": ["GN"], "communication": ["P"], "media studies": ["P"],
    # Humanities
    "philosophy": ["B"], "ethics": ["BJ"], "history": ["D"], "literature": ["PN"],
    "linguistics": ["P"], "religion": ["BL"], "art": ["N"], "music": ["M"],
    "law": ["K"], "copyright": ["K"], "intellectual property": ["K"],
    "artificial intelligence moral and ethical aspects": ["Q", "BJ"],
    "information technology moral and ethical aspects": ["T", "BJ"],
    "technological innovations": ["T"],
    "sustainability": ["GE", "HC"],
    "emigration and immigration": ["JV"],
    "learning": ["LB", "BF"],
    "social sciences data processing": ["H", "QA"],
    "postcolonialism": ["JV", "PN"],
    "human ecology": ["GF", "GE"],
    "cyberlaw": ["K"],
    "computer crimes": ["K"],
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
    authors: str = ""
    first_publish_year: Optional[int] = None
    edition_count: Optional[int] = None
    work_key: Optional[str] = None
    source_method: str = ""
    publisher: str = ""
    description: str = ""
    isbn: str = ""
    source_url: str = ""
    score: float = 0.0
    relevance_reason: str = ""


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
# Set to False permanently if the model fails to load (e.g. PyTorch version mismatch).
# All semantic calls become no-ops and the system falls back to lexical matching only.
_SEMANTIC_AVAILABLE: bool = True


def get_semantic_model() -> Optional[SentenceTransformer]:
    global _SEMANTIC_MODEL, _SEMANTIC_AVAILABLE
    if not _SEMANTIC_AVAILABLE:
        return None
    if _SEMANTIC_MODEL is None:
        try:
            _SEMANTIC_MODEL = SentenceTransformer(SEMANTIC_MODEL_NAME)
        except Exception as e:
            print(
                f"[WARN] SentenceTransformer failed to load ({type(e).__name__}: {e}). "
                "Semantic matching disabled — falling back to lexical matching only."
            )
            _SEMANTIC_AVAILABLE = False
            return None
    return _SEMANTIC_MODEL


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return arr / norms


def build_semantic_index() -> None:
    global _SEMANTIC_EMBEDDINGS, _SEMANTIC_LABELS_NORM, _SEMANTIC_AVAILABLE

    if not _SEMANTIC_AVAILABLE:
        return
    if _SEMANTIC_EMBEDDINGS is not None and _SEMANTIC_LABELS_NORM is not None:
        return

    try:
        labels = []
        seen = set()
        for label in SEMANTIC_LCSH_HEADINGS:
            norm = normalize_keyword(label)
            if norm and norm not in seen:
                labels.append(label)
                seen.add(norm)

        _SEMANTIC_LABELS_NORM = [normalize_keyword(x) for x in labels]

        model = get_semantic_model()
        if model is None:
            return

        emb = model.encode(labels, convert_to_numpy=True, normalize_embeddings=True)
        _SEMANTIC_EMBEDDINGS = emb
    except Exception as e:
        print(
            f"[WARN] build_semantic_index failed ({type(e).__name__}: {e}). "
            "Semantic matching disabled."
        )
        _SEMANTIC_AVAILABLE = False
        _SEMANTIC_EMBEDDINGS = None
        _SEMANTIC_LABELS_NORM = None


def semantic_lcsh_candidates(keyword_norm: str, top_k: int = SEMANTIC_TOP_K) -> List[Tuple[str, float]]:
    if not _SEMANTIC_AVAILABLE:
        return []

    try:
        build_semantic_index()
    except Exception:
        return []

    if _SEMANTIC_EMBEDDINGS is None or _SEMANTIC_LABELS_NORM is None:
        return []

    try:
        model = get_semantic_model()
        if model is None:
            return []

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
    except Exception as e:
        print(f"[WARN] semantic_lcsh_candidates failed ({type(e).__name__}: {e}).")
        return []


def try_semantic_lcsh(keyword_norm: str) -> Tuple[Optional[Candidate], List[Candidate], str]:
    """
    Semantic bridge:
    - retrieve nearest authorized-looking headings from local semantic index
    - validate each candidate using existing lcsh suggest/ranking logic
    - only accept if validated and strong enough
    - returns (None, [], "none") silently if semantic model is unavailable
    """
    if not _SEMANTIC_AVAILABLE:
        return None, [], "none"

    try:
        semantic_hits = semantic_lcsh_candidates(keyword_norm, top_k=SEMANTIC_TOP_K)
    except Exception:
        return None, [], "none"

    validated_related: List[Candidate] = []
    best_candidate: Optional[Candidate] = None
    best_similarity = -1.0

    for label, sim in semantic_hits:
        label_norm = normalize_keyword(label)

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


# ─────────────────────────────────────────────────────────────────────────────
# LCC mapping  —  subclass letters  +  numeric call number inference
# ─────────────────────────────────────────────────────────────────────────────

# Maps a normalized keyword/LCSH label to one or more specific LCC call numbers
# (subclass + number, e.g. "QD415" not just "QD").  Ranges are stated as the
# start of the range; the actual span is noted in a comment.
#
# Sources: LC Classification Outline, published LCC schedules, and
#          representative catalogue records.
KNOWN_LCC_CALL_NUMBERS: Dict[str, List[str]] = {
    # ── Psychology (BF) ──────────────────────────────────────────────────────
    "psychology": ["BF121"],            # General psychology
    "cognitive psychology": ["BF311"],  # Cognition, mental processes
    "cognitive science": ["BF311"],
    "perception": ["BF311"],
    "memory": ["BF371"],                # Memory & learning
    "learning": ["BF318"],
    "thinking": ["BF441"],              # Thought & thinking
    "decision making": ["BF441"],
    "problem solving": ["BF441"],
    "reasoning": ["BF441"],
    "intelligence": ["BF431"],          # Intelligence
    "attention": ["BF321"],
    "emotion": ["BF531"],               # Emotions & feelings
    "motivation": ["BF503"],
    "personality": ["BF698"],           # Personality
    "social psychology": ["HM1001"],    # (note: also HM)
    "behavioral science": ["BF199"],
    "behavioral economics": ["BF441", "HB74.P8"],
    "psycholinguistics": ["BF455"],
    "developmental psychology": ["BF721"],
    "child psychology": ["BF721"],
    "educational psychology": ["LB1051"],
    "neuropsychology": ["QP360"],
    "clinical psychology": ["RC467"],
    "counseling psychology": ["BF636"],
    "positive psychology": ["BF204"],

    # ── Philosophy / Ethics (B / BJ) ─────────────────────────────────────────
    "philosophy": ["B72"],
    "ethics": ["BJ1012"],               # General ethics
    "moral philosophy": ["BJ1012"],
    "bioethics": ["QH332"],
    "research ethics": ["BJ1012"],
    "ai ethics": ["BJ1012", "Q335"],
    "artificial intelligence moral and ethical aspects": ["Q335", "BJ1012"],
    "data ethics": ["BJ1012", "T58.5"],
    "information technology moral and ethical aspects": ["T58.5", "BJ1012"],
    "technology adoption": ["T14.5"],
    "technological innovations": ["T14.5"],
    "sustainability studies": ["GE195"],
    "sustainability": ["GE195"],
    "migration studies": ["JV6035"],
    "emigration and immigration": ["JV6035"],
    "learning sciences": ["LB1060"],
    "learning": ["LB1060", "BF318"],
    "computational social science": ["H61.3", "QA76.9.D3"],
    "social sciences data processing": ["H61.3"],
    "postcolonial studies": ["JV51"],
    "postcolonialism": ["JV51"],
    "environmental humanities": ["GF75"],
    "human ecology": ["GF75"],
    "cyber law": ["K564.C6"],
    "cyberlaw": ["K564.C6"],
    "computer crimes": ["K564.C6"],
    "epistemology": ["BD143"],
    "logic": ["BC51"],
    "metaphysics": ["BD111"],
    "philosophy of science": ["Q175"],
    "philosophy of mind": ["BD418"],

    # ── Chemistry (QD) ───────────────────────────────────────────────────────
    "chemistry": ["QD31"],              # General
    "organic chemistry": ["QD251"],     # QD251-441
    "inorganic chemistry": ["QD146"],   # QD146-197
    "physical chemistry": ["QD450"],    # QD450-801
    "analytical chemistry": ["QD71"],   # QD71-142
    "electrochemistry": ["QD551"],
    "photochemistry": ["QD708"],
    "polymer chemistry": ["QD380"],
    "computational chemistry": ["QD455"],
    "medicinal chemistry": ["RS403"],
    "environmental chemistry": ["QD31", "TD193"],
    "mass spectrometry": ["QD96.M3"],   # analytical instruments
    "chromatography": ["QD79.C4"],
    "spectroscopy": ["QD95"],
    "nmr spectroscopy": ["QD96.N8"],
    "fluorescence spectroscopy": ["QD96.F56"],
    "fluorescence": ["QD96.F56"],
    "metabolomics": ["QP171"],
    "proteomics": ["QP551"],
    "hydrogen peroxide": ["QD181.O1"],
    "hydrogen sulfide": ["QD181.S1"],
    "sulfur": ["QD181.S1"],
    "sulfur compounds": ["QD412.S1"],
    "sulfur compounds in biology": ["QP801.S9"],
    "mass spectrometry imaging": ["QH324.9.M37"],
    "molecular sensors": ["QD77"],
    "chemical sensors": ["QD77"],
    "ion detection": ["QD561"],
    "metabolomics and mass spectrometry studies": ["QP171", "QD96.M3"],
    "molecular sensors and ion detection": ["QD77"],
    "mass spectrometry techniques and applications": ["QD96.M3"],

    # ── Physics (QC) ─────────────────────────────────────────────────────────
    "physics": ["QC21"],
    "optics": ["QC355"],                # QC355-467
    "photonics": ["QC446"],
    "laser": ["QC688"],
    "spectroscopy (physics)": ["QC450"],
    "quantum mechanics": ["QC174"],
    "thermodynamics": ["QC310"],
    "electromagnetism": ["QC760"],
    "nuclear physics": ["QC770"],
    "biophysics": ["QH505"],
    "nanotechnology": ["QC176.8.N35"],
    "materials science": ["QC176"],
    "semiconductor": ["QC611"],
    "plasma physics": ["QC718"],

    # ── Mathematics / Computer Science (QA) ──────────────────────────────────
    "mathematics": ["QA37"],
    "algebra": ["QA152"],
    "calculus": ["QA303"],
    "statistics": ["QA276"],
    "probability": ["QA273"],
    "computer science": ["QA75"],
    "algorithms": ["QA9.58"],
    "data structures": ["QA76.9.D35"],
    "machine learning": ["Q325.5"],
    "artificial intelligence": ["Q335"],
    "deep learning": ["Q325.5"],
    "neural networks": ["QA76.87"],
    "natural language processing": ["QA76.87"],
    "computer vision": ["TA1634"],
    "human computer interaction": ["QA76.9.H85"],
    "software engineering": ["QA76.758"],
    "cryptography": ["QA268"],
    "information theory": ["Q350"],
    "bioinformatics": ["QH324.2"],
    "computational biology": ["QH324.2"],

    # ── Biology / Life sciences (QH) ─────────────────────────────────────────
    "biology": ["QH307"],
    "cell biology": ["QH573"],          # QH573-671
    "molecular biology": ["QH506"],
    "genetics": ["QH426"],              # QH426-470
    "genomics": ["QH447"],
    "ecology": ["QH541"],               # QH540-549
    "evolutionary biology": ["QH366"],
    "structural biology": ["QH506"],
    "systems biology": ["QH324.2"],

    # ── Botany (QK) ───────────────────────────────────────────────────────────
    "botany": ["QK47"],
    "plant physiology": ["QK711"],
    "plant biology": ["QK47"],

    # ── Zoology (QL) ─────────────────────────────────────────────────────────
    "zoology": ["QL45"],
    "animal behavior": ["QL750"],

    # ── Physiology / Biochemistry (QP) ────────────────────────────────────────
    "physiology": ["QP34"],
    "biochemistry": ["QP501"],          # QP501-801
    "metabolism": ["QP171"],
    "enzymology": ["QP601"],
    "protein biochemistry": ["QP551"],
    "neuroscience": ["QP355"],
    "neurophysiology": ["QP355"],
    "pharmacology": ["QP901"],
    "cell signaling": ["QP517.C45"],

    # ── Microbiology / Bacteriology (QR) ─────────────────────────────────────
    "microbiology": ["QR41"],
    "bacteriology": ["QR74"],
    "bacteria": ["QR74"],
    "virology": ["QR355"],
    "immunology": ["QR180"],
    "antimicrobial": ["QR46"],

    # ── Medicine (R, RC, RA, RS) ──────────────────────────────────────────────
    "medicine": ["R130"],
    "internal medicine": ["RC46"],
    "pathology": ["RB25"],
    "oncology": ["RC254"],
    "cancer": ["RC254"],
    "cardiology": ["RC666"],
    "neurology": ["RC346"],
    "psychiatry": ["RC435"],
    "public health": ["RA425"],
    "epidemiology": ["RA650"],
    "pharmacy": ["RS122"],
    "drug delivery": ["RS199.5"],
    "clinical medicine": ["RC46"],

    # ── Environmental / Earth sciences ────────────────────────────────────────
    "environmental science": ["GE105"],
    "environmental sciences": ["GE105"],
    "environmental chemistry": ["TD193"],
    "geology": ["QE28"],
    "geochemistry": ["QE515"],
    "climate change": ["QC981.8.C5"],
    "oceanography": ["GC11"],

    # ── Engineering (TA, TK, TJ) ──────────────────────────────────────────────
    "materials science (engineering)": ["TA403"],
    "electrical engineering": ["TK145"],
    "electronics": ["TK7800"],
    "robotics": ["TJ211"],
    "nanotechnology (engineering)": ["T174.7"],

    # ── Social sciences ───────────────────────────────────────────────────────
    "political science": ["JA66"],
    "economics": ["HB71"],
    "sociology": ["HM435"],
    "anthropology": ["GN316"],
    "communication": ["P90"],

    # ── Humanities ────────────────────────────────────────────────────────────
    "history": ["D13"],
    "linguistics": ["P121"],
    "law": ["K230"],
    "art history": ["N7420"],
    "music theory": ["MT6"],
    "religion": ["BL48"],
}


def map_lcsh_to_lcc_letters(lcsh_label: str) -> List[str]:
    """
    Map an LCSH heading to one or more LCC subclass codes (e.g. QD, QP).
    Checks exact lookup table first, then keyword-pattern rules.
    For full numeric call numbers use map_lcsh_to_call_numbers().
    """
    s = normalize_keyword(lcsh_label)
    if s in KNOWN_LCSH_TO_LCC:
        return KNOWN_LCSH_TO_LCC[s]

    letters: List[str] = []
    if any(t in s for t in ["organic chemistry","inorganic chemistry","physical chemistry",
        "analytical chemistry","polymer","electrochemistry","chromatography",
        "spectrometry","spectroscopy","photochemistry","photocatalysis","fluorescence",
        "hydrogen peroxide","hydrogen sulfide","sulfur compound","chemical reaction",
        "chemical synthesis","reagent","ion detection","molecular sensor","chemical sensor",
        "metabolomics","mass spectrometry"]):
        letters.append("QD")
    if "chemistry" in s:
        letters.append("QD")
    if any(t in s for t in ["biochemistry","biochemical","metabolism","metabolic",
        "metabolomics","proteomics","enzyme","enzymology","protein","amino acid",
        "lipid","carbohydrate","hormone","receptor","signal transduction",
        "physiology","physiological","pharmacology","cell signaling","biosynthesis"]):
        letters.append("QP")
    if any(t in s for t in ["microbiology","bacteriology","bacteria","bacterial",
        "microorganism","pathogen","virology","virus","immunology","immune",
        "antibiotic","antimicrobial","fungus","fungi"]):
        letters.append("QR")
    if any(t in s for t in ["cell biology","molecular biology","genetics","genomics",
        "ecology","evolutionary","evolution","bioinformatics","systems biology",
        "computational biology","structural biology","biodiversity"]):
        letters.append("QH")
    if s in {"biology","life sciences","biological sciences"}:
        letters.append("QH")
    if any(t in s for t in ["botany","plant biology","plant science","plant physiology"]):
        letters.append("QK")
    if any(t in s for t in ["zoology","animal biology","entomology"]):
        letters.append("QL")
    if any(t in s for t in ["optics","photonics","laser","quantum","thermodynamics",
        "electromagnetism","nuclear physics","particle physics","astrophysics",
        "biophysics","nanotechnology","nanoscience","materials science","semiconductor",
        "acoustic","wave","radiation"]):
        letters.append("QC")
    if s in {"physics","physical science"}:
        letters.append("QC")
    if any(t in s for t in ["computer","computing","artificial intelligence","machine learning",
        "algorithm","data structure","software","programming","mathematics","mathematical",
        "statistics","statistical","probability","calculus","algebra","cryptography",
        "information theory","neural network","deep learning","natural language processing",
        "computer vision","human computer interaction","bioinformatics"]):
        letters.append("QA")
    if any(t in s for t in ["electrical engineering","electronics","circuit",
        "telecommunications","wireless","signal processing","molecular sensor"]):
        letters.append("TK")
    if any(t in s for t in ["civil engineering","structural engineering",
        "materials engineering","engineering material"]):
        letters.append("TA")
    if any(t in s for t in ["mechanical engineering","robotics","automation"]):
        letters.append("TJ")
    if any(t in s for t in ["cancer","oncology","tumor","diabetes","cardiovascular",
        "cardiology","cardiac","neurology","neurological","psychiatric","psychiatry",
        "pathology","disease","syndrome","disorder","clinical","therapeutic",
        "therapy","treatment","drug","pharmaceutical","pharmacology","drug delivery"]):
        letters.append("RC")
    if any(t in s for t in ["public health","epidemiology","biostatistics","health policy"]):
        letters.append("RA")
    if "pharmacy" in s or "pharmaceutical" in s or "drug delivery" in s:
        letters.append("RS")
    if s in {"medicine","medical science","medical sciences"}:
        letters.append("R")
    if any(t in s for t in ["environmental science","environmental chemistry",
        "pollution","contamination","remediation","water quality","air quality","waste"]):
        letters.extend(["TD","GE"])
    if any(t in s for t in ["geology","geochemistry","mineralogy","petrology"]):
        letters.append("QE")
    if any(t in s for t in ["climate","atmosphere","meteorology"]):
        letters.append("QC")
    if any(t in s for t in ["political science","political theory","government","democracy"]):
        letters.append("J")
    if any(t in s for t in ["economics","econom","finance","market","trade"]):
        letters.append("HB")
    if "sociology" in s or "social structure" in s:
        letters.append("HM")
    if "psychology" in s or "cognitive science" in s or "behavioral science" in s:
        letters.append("BF")
    if "anthropology" in s or "ethnology" in s or "ethnography" in s:
        letters.append("GN")
    if "philosophy" in s or "metaphysics" in s or "epistemology" in s:
        letters.append("B")
    if "ethics" in s or "moral" in s:
        letters.append("BJ")
    if "history" in s:
        letters.append("D")
    if any(t in s for t in ["literature","poetry","fiction","literary"]):
        letters.append("PN")
    if any(t in s for t in ["linguistics","language","grammar","phonology"]):
        letters.append("P")
    if any(t in s for t in ["religion","theology","mythology","spirituality"]):
        letters.append("BL")
    if any(t in s for t in ["art history","visual art","painting","sculpture"]):
        letters.append("N")
    if any(t in s for t in ["music","musicology","musical"]):
        letters.append("M")
    if any(t in s for t in ["law","legal","copyright","intellectual property","human rights"]):
        letters.append("K")
    if any(t in s for t in ["library","libraries","cataloging","bibliometrics"]):
        letters.append("Z")
    if any(t in s for t in ["education","teaching","curriculum","pedagogy","instruction"]):
        letters.append("LB")

    out: List[str] = []
    seen: set = set()
    for x in letters:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def map_lcsh_to_call_numbers(lcsh_label: str) -> List[str]:
    """
    Return specific LCC call numbers (subclass + number, e.g. ["QD96.M3", "QP171"])
    for a given LCSH label or raw keyword.

    Falls back to subclass-only codes (e.g. ["QD"]) when no numeric range
    is known.  Always returns something if map_lcsh_to_lcc_letters() would.
    """
    s = normalize_keyword(lcsh_label)

    # 1. Exact match in numeric table
    if s in KNOWN_LCC_CALL_NUMBERS:
        return KNOWN_LCC_CALL_NUMBERS[s]

    # 2. Prefix / substring scan — catches "mass spectrometry imaging" hitting
    #    "mass spectrometry" etc.
    best: List[str] = []
    best_len = 0
    for key, codes in KNOWN_LCC_CALL_NUMBERS.items():
        if key in s and len(key) > best_len:
            best = codes
            best_len = len(key)
    if best:
        return best

    # 3. Fall back to subclass letters
    return map_lcsh_to_lcc_letters(lcsh_label)


# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Cross-keyword call number synthesis
# ─────────────────────────────────────────────────────────────────────────────

LCC_SUBCLASS_LABELS: Dict[str, str] = {
    "QA": "Mathematics / Computer Science", "QB": "Astronomy",
    "QC": "Physics / Optics", "QD": "Chemistry",
    "QE": "Geology / Earth Sciences", "QH": "Biology / Cell Biology",
    "QK": "Botany", "QL": "Zoology", "QM": "Human Anatomy",
    "QP": "Physiology / Biochemistry", "QR": "Microbiology / Bacteriology",
    "R":  "Medicine (General)", "RA": "Public Health / Epidemiology",
    "RB": "Pathology", "RC": "Internal Medicine / Clinical", "RS": "Pharmacy / Pharmaceutics",
    "TA": "Engineering (General) / Materials", "TJ": "Mechanical Engineering / Robotics",
    "TK": "Electrical / Computer Engineering", "T":  "Technology (General)",
    "TD": "Environmental Engineering", "GE": "Environmental Sciences",
    "GC": "Oceanography", "J":  "Political Science", "HB": "Economics",
    "HM": "Sociology", "BF": "Psychology", "GN": "Anthropology",
    "B":  "Philosophy", "BJ": "Ethics", "BL": "Religion / Theology",
    "D":  "History (World)", "PN": "Literature (General)", "P":  "Linguistics / Language",
    "N":  "Fine Arts", "M":  "Music", "K":  "Law",
    "L":  "Education (General)", "LB": "Education / Pedagogy",
    "Z":  "Library Science / Bibliography", "ZA": "Information Resources",
}


@dataclass
class CallNumberSummary:
    ranked_lcc: List[str]
    lcc_labels: Dict[str, str]
    # Subclass codes ranked by vote (e.g. ["QD", "QP"])
    primary_range: str            # e.g. "QD / QP / QH"
    # Specific numeric call numbers inferred from top keywords
    specific_call_numbers: List[str]   # e.g. ["QD96.M3", "QP171", "QH573"]
    coverage: float
    vote_counts: Dict[str, int]


def synthesize_call_numbers(
    keywords: List[str],
    lcsh_labels: Optional[List[Optional[str]]] = None,
) -> CallNumberSummary:
    """
    Aggregate LCC codes AND specific call numbers across all keywords + LCSH labels.
    Returns both subclass-level ranking (QD, QP …) and numeric call numbers
    (QD96.M3, QP171 …) for display.
    """
    from collections import Counter
    vote: Counter = Counter()
    cn_vote: Counter = Counter()
    terms_with_lcc = 0

    sources: List[str] = list(keywords)
    if lcsh_labels:
        for lbl in lcsh_labels:
            if lbl:
                sources.append(lbl)

    for term in sources:
        if not term:
            continue
        # Subclass vote
        codes = map_lcsh_to_lcc_letters(term)
        if not codes:
            codes = map_lcsh_to_lcc_letters(normalize_keyword(term))
        if codes:
            terms_with_lcc += 1
            for code in codes:
                vote[code] += 1
        # Numeric call number vote
        specific = map_lcsh_to_call_numbers(term)
        for cn in specific:
            if len(cn) > 2:   # only count numeric ones, skip bare subclass
                cn_vote[cn] += 1

    ranked = [code for code, _ in vote.most_common()]
    labels = {code: LCC_SUBCLASS_LABELS.get(code, code) for code in ranked}
    primary_codes = ranked[:3] if ranked else []
    primary_range = " / ".join(primary_codes) if primary_codes else "—"

    # Top specific call numbers, deduplicated, top 10
    specific_cns = [cn for cn, _ in cn_vote.most_common(10)]

    coverage = terms_with_lcc / len(sources) if sources else 0.0

    return CallNumberSummary(
        ranked_lcc=ranked,
        lcc_labels=labels,
        primary_range=primary_range,
        specific_call_numbers=specific_cns,
        coverage=coverage,
        vote_counts=dict(vote),
    )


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



# -----------------------------
# Ranked domain-level book recommendations
# -----------------------------
def _safe_int_year(value) -> Optional[int]:
    if isinstance(value, int):
        return value
    if not value:
        return None
    m = re.search(r"\b(19|20)\d{2}\b", str(value))
    return int(m.group(0)) if m else None


def _book_identity(book: Book) -> str:
    if book.isbn:
        return f"isbn:{book.isbn.lower()}"
    return re.sub(r"[^a-z0-9]+", " ", f"{book.title} {book.authors}".lower()).strip()


def parse_google_volume(item: dict, source_method: str, query: str) -> Optional[Book]:
    info = item.get("volumeInfo", {}) if isinstance(item, dict) else {}
    title = str(info.get("title", "")).strip()
    if not title:
        return None

    authors = ", ".join(info.get("authors", [])[:3]) if isinstance(info.get("authors"), list) else ""
    published_year = _safe_int_year(info.get("publishedDate"))
    publisher = str(info.get("publisher", "") or "")
    description = str(info.get("description", "") or "")

    isbn = ""
    for ident in info.get("industryIdentifiers", []) or []:
        if isinstance(ident, dict) and ident.get("identifier"):
            isbn = str(ident.get("identifier"))
            break

    return Book(
        title=title,
        authors=authors,
        first_publish_year=published_year,
        edition_count=0,
        work_key=item.get("id"),
        source_method=source_method,
        publisher=publisher,
        description=description,
        isbn=isbn,
        source_url=info.get("infoLink", "") or "",
        relevance_reason="Google Books result",
    )


def fetch_google_books_ranked(query: str, *, order_by: str = "relevance", limit: int = 20) -> List[Book]:
    params = {
        "q": query,
        "maxResults": min(max(limit, 1), 40),
        "printType": "books",
        "langRestrict": "en",
        "orderBy": order_by if order_by in {"relevance", "newest"} else "relevance",
    }
    data = http_get_json(GOOGLE_BOOKS_VOLUMES, params=params)
    items = data.get("items", []) if isinstance(data, dict) else []
    books = []
    for item in items:
        b = parse_google_volume(item, f"google_books_{order_by}", query)
        if b:
            books.append(b)
    return books


def fetch_openlibrary_subject_ranked(subject_label: str, keyword_context: str, limit: int = 20) -> List[Book]:
    books = fetch_books_by_subject_api(subject_label, keyword_context or subject_label, limit=limit)
    for b in books:
        b.source_method = "openlibrary_subject"
        b.relevance_reason = f"Open Library subject match for {subject_label}"
    return books


def _score_domain_book(book: Book, *, keywords: List[str], lcsh_labels: List[str], call_numbers: List[str], mode: str = "balanced") -> Tuple[float, str]:
    mode = (mode or "balanced").lower()
    now_year = datetime.now().year

    text = " ".join([
        book.title or "",
        book.authors or "",
        book.publisher or "",
        book.description or "",
        " ".join(call_numbers or []),
    ]).lower()

    keyword_hits = []
    for kw in keywords:
        kw_norm = normalize_keyword(kw)
        if not kw_norm:
            continue
        kw_tokens = _keyword_tokens(kw_norm)
        if kw_norm in text or (kw_tokens and len(kw_tokens & _keyword_tokens(text)) >= max(1, min(2, len(kw_tokens)))):
            keyword_hits.append(kw)

    lcsh_hits = []
    for label in lcsh_labels:
        label_norm = normalize_keyword(label)
        if label_norm and label_norm in text:
            lcsh_hits.append(label)

    year = book.first_publish_year
    if year:
        age = max(0, now_year - year)
        if age <= 3:
            recent_score = 20
        elif age <= 7:
            recent_score = 16
        elif age <= 15:
            recent_score = 11
        elif age <= 25:
            recent_score = 6
        else:
            recent_score = 2
    else:
        recent_score = 0

    keyword_score = min(40, len(keyword_hits) * 12)
    lcsh_score = min(25, len(lcsh_hits) * 10)
    metadata_score = (5 if book.description else 0) + (5 if book.isbn else 0)

    source_bonus = 0
    if book.source_method == "google_books_relevance":
        source_bonus = 5
    elif book.source_method == "google_books_newest":
        source_bonus = 4
    elif book.source_method == "openlibrary_subject":
        source_bonus = 4

    if mode == "recent":
        score = keyword_score * 0.45 + lcsh_score * 0.20 + recent_score * 1.60 + metadata_score + source_bonus
    elif mode == "relevant":
        score = keyword_score * 1.25 + lcsh_score * 1.15 + recent_score * 0.45 + metadata_score + source_bonus
    else:
        score = keyword_score * 1.00 + lcsh_score * 0.85 + recent_score * 0.90 + metadata_score + source_bonus

    reasons = []
    if keyword_hits:
        reasons.append("matches " + ", ".join(keyword_hits[:3]))
    if lcsh_hits:
        reasons.append("aligns with LCSH " + ", ".join(lcsh_hits[:2]))
    if year and now_year - year <= 15:
        reasons.append(f"recent edition/year ({year})")
    elif year:
        reasons.append(f"published {year}")
    if book.isbn:
        reasons.append("has ISBN metadata")
    if not reasons:
        reasons.append("retrieved from subject/relevance search")

    return round(float(score), 2), "; ".join(reasons)


def recommend_domain_books_ranked(
    *,
    keywords: List[str],
    lcsh_labels: List[str],
    call_numbers: List[str],
    mode: str = "balanced",
    limit: int = 10,
) -> List[Book]:
    """
    Domain-level recommendations for the aggregate call-number section.
    Uses Google Books newest + Google Books relevance + Open Library subject,
    then dedupes and ranks by relevance + recency + metadata quality.
    """
    keywords = [k for k in keywords if k]
    lcsh_labels = [x for x in lcsh_labels if x]
    call_numbers = [x for x in call_numbers if x]

    query_terms: List[str] = []
    seen_terms = set()
    for term in lcsh_labels[:5] + keywords[:8]:
        norm = normalize_keyword(term)
        if norm and norm not in seen_terms:
            query_terms.append(term)
            seen_terms.add(norm)

    broad_query = " ".join(query_terms[:6]) or " ".join(keywords[:6])
    collected: List[Book] = []

    if broad_query:
        try:
            collected.extend(fetch_google_books_ranked(broad_query, order_by="newest", limit=20))
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    if broad_query:
        try:
            collected.extend(fetch_google_books_ranked(broad_query, order_by="relevance", limit=20))
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    # Important: broad multi-term queries can be too restrictive.
    # Add focused searches for the strongest individual terms so the aggregate
    # domain section still gets useful, recent books.
    focused_terms = []
    for term in (lcsh_labels[:6] + keywords[:8]):
        norm = normalize_keyword(term)
        if norm and norm not in {normalize_keyword(x) for x in focused_terms}:
            focused_terms.append(term)

    for term in focused_terms[:8]:
        try:
            collected.extend(fetch_google_books_ranked(term, order_by="relevance", limit=8))
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    for term in focused_terms[:5]:
        try:
            collected.extend(fetch_google_books_ranked(term, order_by="newest", limit=8))
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    for subject in (lcsh_labels[:6] + keywords[:6]):
        try:
            collected.extend(fetch_openlibrary_subject_ranked(subject, broad_query or subject, limit=8))
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    merged: List[Book] = []
    seen = set()
    for book in collected:
        if not book or not book.title:
            continue
        ident = _book_identity(book)
        if ident and ident not in seen:
            seen.add(ident)
            merged.append(book)

    ranked = []
    for book in merged:
        score, reason = _score_domain_book(
            book,
            keywords=keywords,
            lcsh_labels=lcsh_labels,
            call_numbers=call_numbers,
            mode=mode,
        )
        book.score = score
        book.relevance_reason = reason
        ranked.append(book)

    ranked.sort(key=lambda b: (b.score, b.first_publish_year or 0), reverse=True)
    return ranked[:limit]


def book_to_dict(book: Book) -> dict:
    return {
        "title": book.title,
        "authors": book.authors,
        "year": book.first_publish_year,
        "publisher": book.publisher,
        "isbn": book.isbn,
        "source": book.source_method,
        "source_url": book.source_url,
        "score": book.score,
        "reason": book.relevance_reason,
    }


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

# Local exact fallback for common teaching/research terms.
# This prevents known call-number terms from being marked "no match"
# just because id.loc.gov did not return a clean suggestion for that exact phrase.
LOCAL_LCSH_FALLBACKS: Dict[str, str] = {
    "biology": "Biology",
    "cell biology": "Cell biology",
    "molecular biology": "Molecular biology",
    "biochemistry": "Biochemistry",
    "metabolomics": "Metabolomics",
    "proteomics": "Proteomics",
    "genetics": "Genetics",
    "ecology": "Ecology",
    "bacteria": "Bacteria",
    "microbiology": "Microbiology",
    "biophysics": "Biophysics",
    "medicine": "Medicine",
    "pharmacology": "Pharmacology",
    "drug delivery": "Drug delivery systems",
    "cancer": "Cancer",
    "immunology": "Immunology",

    # Safer preferred headings for mixed social/technology fallback cases.
    # These prevent id.loc.gov suggestions like "Environmental Studies Building"
    # or "CYBER 172 (Computer)" from entering the recommendation pipeline.
    "ai ethics": "Artificial intelligence--Moral and ethical aspects",
    "data ethics": "Information technology--Moral and ethical aspects",
    "technology adoption": "Technological innovations",
    "sustainability studies": "Sustainability",
    "migration studies": "Emigration and immigration",
    "learning sciences": "Learning",
    "computational social science": "Social sciences--Data processing",
    "postcolonial studies": "Postcolonialism",
    "environmental humanities": "Human ecology",
    "cyber law": "Cyberlaw",
}

def local_lcsh_fallback(keyword_norm: str) -> Optional[Candidate]:
    label = LOCAL_LCSH_FALLBACKS.get(keyword_norm)
    if not label:
        # If we already know an exact LCC call number for this term,
        # use the term as a safe local heading instead of treating it as unmatched.
        if keyword_norm in KNOWN_LCC_CALL_NUMBERS or keyword_norm in KNOWN_LCSH_TO_LCC:
            label = keyword_norm.title()
    if not label:
        return None
    return Candidate(
        label=label,
        uri="",
        score=100,
        matched_via="local_dictionary",
    )

# Terms where the local preferred heading is safer than the top id.loc.gov
# suggestion because the remote API can return unrelated proper nouns.
PREFER_LOCAL_OVER_LCSH = {
    "ai ethics",
    "data ethics",
    "technology adoption",
    "sustainability studies",
    "migration studies",
    "learning sciences",
    "computational social science",
    "postcolonial studies",
    "environmental humanities",
    "cyber law",
}

BAD_LCSH_PATTERNS = {
    "environmental studies building",
    "cyber 172",
    "computer cyber 172",
}

def is_bad_lcsh_match(label: Optional[str]) -> bool:
    if not label:
        return False
    s = normalize_keyword(label)
    if s in BAD_LCSH_PATTERNS:
        return True
    if "environmental studies building" in s:
        return True
    if s.startswith("cyber 172") or "cyber 172" in s:
        return True
    return False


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

    if not best:
        local_best = local_lcsh_fallback(k_norm)
        if local_best:
            best = local_best
            related = choose_related([], best, k_norm)
            fallback_level = "LOCAL"

    # Preferred-heading override hook:
    # if lexical A-stage returns a known problematic non-preferred term,
    # allow semantic resolution to replace it.
    # Always try semantic if A-stage result is weak or suspicious
    if (not best) or (best and best.score < 80):
        sem_best, sem_related, sem_level = try_semantic_lcsh(k_norm)

        if sem_best:
            # If there was no lexical/local match, take the semantic result.
            if not best:
                best, related, fallback_level = sem_best, sem_related, sem_level

            # Prefer semantic if:
            # 1. exact string match but known problematic
            # 2. semantic confidence is strong
            elif normalize_keyword(best.label) == k_norm and k_norm in NON_PREFERRED_EXACT_TERMS:
                best, related, fallback_level = sem_best, sem_related, sem_level

            elif sem_best.score >= 75 and best.score < 80:
                # strong semantic signal → override weaker lexical
                best, related, fallback_level = sem_best, sem_related, sem_level

    # Use safer local headings for known problematic broad/fallback terms.
    if k_norm in PREFER_LOCAL_OVER_LCSH:
        local_best = local_lcsh_fallback(k_norm)
        if local_best:
            best = local_best
            related = choose_related([], best, k_norm)
            fallback_level = "LOCAL"

    # Reject known noisy LCSH suggestions and fall back to local preferred heading.
    if best and is_bad_lcsh_match(best.label):
        local_best = local_lcsh_fallback(k_norm)
        if local_best:
            best = local_best
            related = choose_related([], best, k_norm)
            fallback_level = "LOCAL"
        else:
            best = None
            related = []
            fallback_level = "none"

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


# =====================================================================
# Domain Profiling  (multi-keyword faculty analysis)
# =====================================================================

@dataclass
class DomainProfile:
    """
    Aggregated subject profile for a single faculty member derived from
    all of their research keywords processed together.
    """
    # Identity
    faculty_id: Optional[str]          # pass-through from CSV (name / ID)

    # Per-keyword result rows (one Result per keyword)
    keyword_results: List[Result]

    # ── LCSH consensus ──
    # Ranked list of LCSH headings that appeared most often across keywords
    # (primary heading + related headings all counted)
    top_lcsh_headings: List[str]        # up to 5, highest-frequency first

    # ── LCC call-number domain ──
    # Ranked list of LCC letter codes derived from all matched headings
    dominant_lcc_letters: List[str]     # e.g. ["QA", "TK", "HB"]

    # ── Domain label (human-readable) ──
    inferred_domain: str                # e.g. "Computer Science / Engineering"

    # ── Domain-informed book recommendations ──
    # Books selected to cover the breadth of the faculty member's profile
    domain_books: List[str]             # up to 10 formatted book strings

    # ── Diagnostics ──
    keyword_count: int
    matched_count: int                  # keywords with a valid LCSH match
    skipped_count: int
    no_match_count: int


# LCC letter → human-readable discipline label
LCC_DISCIPLINE_LABELS: Dict[str, str] = {
    "A":  "General Works",
    "B":  "Philosophy / Ethics",
    "BF": "Psychology",
    "BL": "Religion / Theology",
    "C":  "Auxiliary Sciences of History",
    "D":  "History (World)",
    "E":  "History (Americas)",
    "F":  "Local History",
    "G":  "Geography / Anthropology",
    "GN": "Anthropology / Ethnology",
    "H":  "Social Sciences",
    "HB": "Economics",
    "HM": "Sociology",
    "HQ": "Family / Gender / Sexuality",
    "J":  "Political Science",
    "K":  "Law",
    "L":  "Education",
    "LB": "Education / Pedagogy",
    "M":  "Music",
    "N":  "Fine Arts",
    "P":  "Language / Literature / Linguistics",
    "PN": "Literature (General)",
    "Q":  "Science",
    "QA": "Mathematics / Computer Science",
    "QB": "Astronomy",
    "QC": "Physics",
    "QD": "Chemistry",
    "QH": "Biology",
    "QP": "Physiology",
    "QR": "Microbiology",
    "R":  "Medicine",
    "RC": "Internal Medicine",
    "RS": "Pharmacy",
    "S":  "Agriculture",
    "T":  "Technology",
    "TK": "Electrical / Computer Engineering",
    "TS": "Manufacturing",
    "U":  "Military Science",
    "V":  "Naval Science",
    "Z":  "Library Science / Bibliography",
    "ZA": "Information Resources",
}


def _lcc_to_label(lcc: str) -> str:
    return LCC_DISCIPLINE_LABELS.get(lcc, lcc)


def _infer_domain_label(lcc_letters: List[str]) -> str:
    """Combine top-2 LCC disciplines into a readable domain string."""
    if not lcc_letters:
        return "Unknown / General"
    labels = []
    seen: set = set()
    for lcc in lcc_letters[:3]:
        label = _lcc_to_label(lcc)
        if label not in seen:
            seen.add(label)
            labels.append(label)
        if len(labels) == 2:
            break
    return " / ".join(labels) if labels else "General"


def _aggregate_lcc(keyword_results: List[Result]) -> List[str]:
    """
    Count how many keywords map to each LCC letter code.
    Returns codes sorted by frequency (descending).
    """
    from collections import Counter
    counter: Counter = Counter()
    for r in keyword_results:
        if r.lcc_letters:
            for code in r.lcc_letters.split(";"):
                code = code.strip()
                if code:
                    counter[code] += 1
    return [code for code, _ in counter.most_common()]


def _aggregate_lcsh(keyword_results: List[Result]) -> List[str]:
    """
    Collect all LCSH labels (primary + related) from all keyword results,
    ranked by how many times they appear across the set.
    """
    from collections import Counter
    counter: Counter = Counter()
    for r in keyword_results:
        for label in [r.lcsh_label, r.related_lcsh_1, r.related_lcsh_2, r.related_lcsh_3]:
            if label:
                counter[label] += 1
    return [label for label, _ in counter.most_common(5)]


def _fetch_domain_books(
    top_lcsh: List[str],
    top_lcc: List[str],
    keyword_results: List[Result],
    limit: int = 10,
) -> List[str]:
    """
    Fetch books that cover the *breadth* of the faculty member's domain.
    Strategy:
      1. For each of the top-3 LCSH headings, pull books via subject API.
      2. Merge, deduplicate, and re-rank by how many domain LCSH headings
         appear in the book's subjects.
      3. Supplement with keyword-search fallback if needed.
    """
    collected: List[Book] = []
    seen_titles: set = set()

    # Use up to 3 most common LCSH headings as primary queries
    query_headings = top_lcsh[:3]

    # Also include the normalized raw keywords of strong matches as secondary
    secondary_kws = [
        r.keyword_norm
        for r in keyword_results
        if r.fallback_level in ("A", "SEM") and r.keyword_norm
    ][:5]

    for heading in query_headings:
        try:
            books = fetch_books_by_subject_api(heading, heading, limit=limit)
            collected.extend(books)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass
        try:
            books = fetch_books_by_search_api(heading, heading, limit=limit)
            collected.extend(books)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    for kw in secondary_kws:
        if len(collected) >= limit * 4:
            break
        try:
            books = fetch_books_by_keyword_search(kw, limit=5)
            collected.extend(books)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    # Deduplicate
    deduped: List[Book] = []
    for b in collected:
        key = b.title.lower().strip()
        if key and key not in seen_titles:
            seen_titles.add(key)
            deduped.append(b)

    # Re-score: prefer books whose titles / subjects overlap with more domain headings
    domain_tokens: set = set()
    for heading in top_lcsh:
        domain_tokens |= _keyword_tokens(heading)
    for kw in secondary_kws:
        domain_tokens |= _keyword_tokens(kw)

    def _domain_score(b: Book) -> float:
        title_tokens = _keyword_tokens(b.title)
        overlap = len(title_tokens & domain_tokens)
        year_bonus = _year_score(b.first_publish_year)
        edition_bonus = min((b.edition_count or 0) / 50.0, 1.5)
        return overlap * 3.0 + year_bonus * 2.0 + edition_bonus

    deduped.sort(key=_domain_score, reverse=True)

    return [format_book(b) for b in deduped[:limit]]


def process_faculty_row(
    keywords: List[str],
    faculty_id: Optional[str] = None,
    book_limit: int = 10,
) -> DomainProfile:
    """
    Process a list of keywords belonging to a single faculty member.

    Steps:
      1. Run process_keyword() for each keyword (reuses all existing LCSH/LCC logic).
      2. Aggregate LCC codes and LCSH headings across all results to build
         a domain profile.
      3. Fetch domain-aware book recommendations using the top LCSH headings.

    Returns a DomainProfile dataclass.
    """
    keyword_results: List[Result] = []
    for kw in keywords:
        kw = kw.strip()
        if kw:
            try:
                r = process_keyword(kw, book_limit=5)
            except Exception as exc:
                # Create a stub result so we don't lose the keyword
                r = Result(
                    keyword_raw=kw,
                    keyword_norm=normalize_keyword(kw),
                    keyword_type="TOPIC",
                    search_variants=kw,
                    lcsh_label=None, lcsh_uri=None,
                    lcsh_score=None, lcsh_matched_via=None,
                    related_lcsh_1=None, related_lcsh_2=None, related_lcsh_3=None,
                    lcc_letters=None,
                    recommended_book_1=None, recommended_book_2=None,
                    recommended_book_3=None, recommended_book_4=None,
                    recommended_book_5=None,
                    recommendation_source=None,
                    fallback_level="none",
                    reason=f"Error: {exc}",
                )
            keyword_results.append(r)

    top_lcsh = _aggregate_lcsh(keyword_results)
    dominant_lcc = _aggregate_lcc(keyword_results)
    inferred_domain = _infer_domain_label(dominant_lcc)

    domain_books = _fetch_domain_books(
        top_lcsh=top_lcsh,
        top_lcc=dominant_lcc,
        keyword_results=keyword_results,
        limit=book_limit,
    )

    matched_count = sum(1 for r in keyword_results if r.reason.startswith("OK"))
    skipped_count = sum(1 for r in keyword_results if r.fallback_level == "skipped")
    no_match_count = sum(1 for r in keyword_results if r.fallback_level == "none")

    return DomainProfile(
        faculty_id=faculty_id,
        keyword_results=keyword_results,
        top_lcsh_headings=top_lcsh,
        dominant_lcc_letters=dominant_lcc,
        inferred_domain=inferred_domain,
        domain_books=domain_books,
        keyword_count=len(keyword_results),
        matched_count=matched_count,
        skipped_count=skipped_count,
        no_match_count=no_match_count,
    )


def domain_profile_to_rows(profile: DomainProfile) -> List[dict]:
    """
    Flatten a DomainProfile into a list of dicts suitable for a CSV.
    One row per keyword, with domain-level columns repeated on every row.
    """
    domain_cols = {
        "faculty_id": profile.faculty_id or "",
        "inferred_domain": profile.inferred_domain,
        "dominant_lcc": "; ".join(profile.dominant_lcc_letters),
        "top_lcsh_1": profile.top_lcsh_headings[0] if len(profile.top_lcsh_headings) > 0 else "",
        "top_lcsh_2": profile.top_lcsh_headings[1] if len(profile.top_lcsh_headings) > 1 else "",
        "top_lcsh_3": profile.top_lcsh_headings[2] if len(profile.top_lcsh_headings) > 2 else "",
        "domain_book_1": profile.domain_books[0] if len(profile.domain_books) > 0 else "",
        "domain_book_2": profile.domain_books[1] if len(profile.domain_books) > 1 else "",
        "domain_book_3": profile.domain_books[2] if len(profile.domain_books) > 2 else "",
        "domain_book_4": profile.domain_books[3] if len(profile.domain_books) > 3 else "",
        "domain_book_5": profile.domain_books[4] if len(profile.domain_books) > 4 else "",
        "domain_book_6": profile.domain_books[5] if len(profile.domain_books) > 5 else "",
        "domain_book_7": profile.domain_books[6] if len(profile.domain_books) > 6 else "",
        "domain_book_8": profile.domain_books[7] if len(profile.domain_books) > 7 else "",
        "domain_book_9": profile.domain_books[8] if len(profile.domain_books) > 8 else "",
        "domain_book_10": profile.domain_books[9] if len(profile.domain_books) > 9 else "",
    }
    rows = []
    for r in profile.keyword_results:
        row = {**asdict(r), **domain_cols}
        rows.append(row)
    return rows


# =====================================================================
# Input / output  (updated to support multi-keyword CSV rows)
# =====================================================================

# Column names that identify the faculty member
FACULTY_ID_COLUMNS = {"name", "faculty", "faculty_name", "id", "faculty_id", "researcher", "instructor"}

# Column names that hold keyword values
KEYWORD_COLUMN_SIGNALS = {"keyword", "keywords", "term", "terms", "topic", "subjects", "research", "interest"}


def _is_keyword_column(col: str) -> bool:
    c = normalize_keyword(col)
    return any(sig in c for sig in KEYWORD_COLUMN_SIGNALS)


def _is_faculty_id_column(col: str) -> bool:
    c = normalize_keyword(col)
    return c in FACULTY_ID_COLUMNS


def read_keywords(path: str, column: Optional[str] = None) -> List[str]:
    """
    Original single-keyword reader. Kept for backwards compatibility.
    Reads one keyword per row from a TXT or a single CSV column.
    """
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
            possible = [c for c in df.columns if normalize_keyword(c) in KEYWORD_COLUMN_SIGNALS]
            series = df[possible[0]] if possible else df.iloc[:, 0]
        return [str(x).strip() for x in series.dropna().tolist() if str(x).strip()]

    raise ValueError("Only .txt and .csv input files are supported")


def read_faculty_rows(
    path: str,
    keyword_columns: Optional[List[str]] = None,
    id_column: Optional[str] = None,
    keyword_delimiter: str = ";",
) -> List[Tuple[Optional[str], List[str]]]:
    """
    Read a CSV where each row represents one faculty member.

    Supports two layouts:

    Layout A – Multiple keyword columns:
        name,          keyword_1,         keyword_2,        keyword_3
        Alice Smith,   machine learning,  data ethics,      NLP

    Layout B – Single delimited cell:
        name,          keywords
        Alice Smith,   machine learning; data ethics; NLP

    Auto-detects which layout is present.

    Returns a list of (faculty_id_or_None, [keyword, ...]) tuples.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if p.suffix.lower() != ".csv":
        raise ValueError("read_faculty_rows only supports CSV files")

    df = pd.read_csv(p)
    cols = list(df.columns)

    # Identify the faculty ID column
    if id_column and id_column in df.columns:
        fac_col = id_column
    else:
        fac_col = next((c for c in cols if _is_faculty_id_column(c)), None)

    # Identify keyword columns
    if keyword_columns:
        kw_cols = [c for c in keyword_columns if c in df.columns]
    else:
        kw_cols = [c for c in cols if _is_keyword_column(c) and c != fac_col]

    if not kw_cols:
        # Fall back: treat all non-id columns as keyword columns
        kw_cols = [c for c in cols if c != fac_col]

    rows: List[Tuple[Optional[str], List[str]]] = []

    for _, row in df.iterrows():
        fac_id = str(row[fac_col]).strip() if fac_col and pd.notna(row.get(fac_col)) else None

        keywords: List[str] = []
        for col in kw_cols:
            cell = str(row[col]).strip() if pd.notna(row.get(col)) else ""
            if not cell or cell.lower() in ("nan", "none", ""):
                continue
            # If the cell contains the delimiter, treat it as multiple keywords
            if keyword_delimiter in cell:
                for part in cell.split(keyword_delimiter):
                    part = part.strip()
                    if part:
                        keywords.append(part)
            else:
                keywords.append(cell)

        if keywords:
            rows.append((fac_id, keywords))

    return rows


def write_csv(results: List[Result], out_path: str) -> None:
    df = pd.DataFrame([asdict(r) for r in results])
    df.to_csv(out_path, index=False)


def write_faculty_csv(profiles: List[DomainProfile], out_path: str) -> None:
    """Write faculty domain profiles to CSV (one row per keyword, domain columns repeated)."""
    all_rows = []
    for profile in profiles:
        all_rows.extend(domain_profile_to_rows(profile))
    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_csv(out_path, index=False)
    else:
        pd.DataFrame().to_csv(out_path, index=False)


# -----------------------------
# CLI
# -----------------------------
def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map research keywords to LCSH headings and recommend books.",
    )
    parser.add_argument("input_path", help="TXT or CSV file containing keywords")
    parser.add_argument("output_csv", help="Output CSV path")
    parser.add_argument("--column", default=None, help="Single keyword column name (legacy mode)")
    parser.add_argument("--book-limit", type=int, default=DEFAULT_BOOK_LIMIT,
                        help="Max books per keyword / per domain profile (default: 5)")
    parser.add_argument(
        "--faculty-mode", action="store_true",
        help=(
            "Treat each CSV row as a faculty member with multiple keywords. "
            "Produces domain profiles with consensus LCC call numbers and "
            "domain-aware book recommendations."
        ),
    )
    parser.add_argument(
        "--id-column", default=None,
        help="Column name that holds the faculty member name/ID (faculty mode only)",
    )
    parser.add_argument(
        "--keyword-columns", default=None,
        help="Comma-separated list of keyword column names (faculty mode only). "
             "If omitted, all non-id columns that look like keyword columns are used.",
    )
    parser.add_argument(
        "--keyword-delimiter", default=";",
        help="Delimiter for multiple keywords in a single cell (default: ';')",
    )
    return parser.parse_args(argv[1:])


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    # Warm semantic index once for batch runs
    try:
        build_semantic_index()
    except Exception as e:
        print(f"[WARN] Semantic index failed to initialize: {e}")

    # ── Faculty mode: one row per person, multiple keywords ──
    if args.faculty_mode:
        kw_columns = (
            [c.strip() for c in args.keyword_columns.split(",")]
            if args.keyword_columns else None
        )
        faculty_rows = read_faculty_rows(
            args.input_path,
            keyword_columns=kw_columns,
            id_column=args.id_column,
            keyword_delimiter=args.keyword_delimiter,
        )
        print(f"Faculty mode: {len(faculty_rows)} rows found.")
        profiles: List[DomainProfile] = []
        for fac_id, keywords in faculty_rows:
            label = fac_id or "(unknown)"
            print(f"  Processing '{label}' ({len(keywords)} keywords)…")
            profile = process_faculty_row(keywords, faculty_id=fac_id, book_limit=args.book_limit)
            profiles.append(profile)
            print(
                f"    → domain='{profile.inferred_domain}'  "
                f"LCC={profile.dominant_lcc_letters[:3]}  "
                f"matched={profile.matched_count}/{profile.keyword_count}"
            )
        write_faculty_csv(profiles, args.output_csv)
        print(f"Done. Wrote {len(profiles)} faculty profiles → {args.output_csv}")
        return 0

    # ── Legacy mode: one keyword per row ──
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

# ─────────────────────────────────────────────────────────────────────────────
# Research-intent-aware recommendation layer
# ─────────────────────────────────────────────────────────────────────────────
# This layer keeps the original general/recent/relevant recommenders, but adds a
# fourth mode: "niche".  It fetches a larger shared candidate pool once, then
# ranks that same pool in multiple ways so the UI can switch modes instantly
# without re-running the full lookup.

STOPWORDS_FOR_RECS = {
    "and", "or", "the", "of", "in", "on", "for", "to", "with", "by", "from",
    "studies", "study", "research", "science", "sciences", "techniques", "applications",
    "general", "introduction", "handbook", "advances", "methods", "method",
}


def _clone_book_for_mode(book: Book) -> Book:
    return Book(
        title=book.title,
        authors=book.authors,
        first_publish_year=book.first_publish_year,
        edition_count=book.edition_count,
        work_key=book.work_key,
        source_method=book.source_method,
        publisher=book.publisher,
        description=book.description,
        isbn=book.isbn,
        source_url=book.source_url,
        score=book.score,
        relevance_reason=book.relevance_reason,
    )


def _term_specificity(term: str) -> int:
    tokens = [t for t in _keyword_tokens(normalize_keyword(term)) if t not in STOPWORDS_FOR_RECS]
    if not tokens:
        return 0
    score = len(tokens)
    score += sum(1 for t in tokens if len(t) >= 9)
    technical_markers = {
        "metabolomics", "proteomics", "spectrometry", "chromatography", "fluorescence",
        "biophysics", "photochemistry", "sulfide", "peroxide", "sulfur", "sensors",
        "computational", "molecular", "imaging", "detection", "nanotechnology",
        "ethics", "cyberlaw", "postcolonial", "sustainability", "migration",
        "environmental", "humanities", "adoption", "innovations",
        "toxicology", "epidemiology", "exposure", "water", "climate", "chromatography",
    }
    score += sum(2 for t in tokens if t in technical_markers)
    return score


def _select_specific_terms(keywords: List[str], lcsh_labels: List[str], max_terms: int = 12) -> List[str]:
    terms = []
    seen = set()
    for term in list(keywords or []) + list(lcsh_labels or []):
        norm = normalize_keyword(term)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        terms.append(term)
    terms.sort(key=lambda t: (_term_specificity(t), len(normalize_keyword(t))), reverse=True)
    return terms[:max_terms]


def _build_niche_queries(keywords: List[str], lcsh_labels: List[str], call_numbers: List[str]) -> List[str]:
    """
    Build intersection-oriented queries instead of broad union queries.
    Example: instead of only "Chemistry Biology Medicine", produce queries like
    "metabolomics mass spectrometry imaging" and "molecular sensors ion detection".
    """
    specific = _select_specific_terms(keywords, lcsh_labels, max_terms=12)
    norm_terms = [normalize_keyword(t) for t in specific]

    queries: List[str] = []

    # Preserve useful long phrases from faculty keywords.
    for term in specific:
        norm = normalize_keyword(term)
        if len(norm.split()) >= 2:
            queries.append(norm)

    # Combine strongest technical terms into 2- and 3-way intersection queries.
    base = [t for t in norm_terms if t and t not in STOPWORDS_FOR_RECS]
    for i in range(min(len(base), 6)):
        for j in range(i + 1, min(len(base), 7)):
            q = f"{base[i]} {base[j]}"
            if len(q.split()) <= 8:
                queries.append(q)

    for i in range(min(len(base), 4)):
        combo = " ".join(base[i:i + 3])
        if len(combo.split()) >= 3:
            queries.append(combo)

    # Add one query that includes the strongest subject plus the strongest call-number family.
    if base and call_numbers:
        cn_roots = []
        for cn in call_numbers[:5]:
            root = re.match(r"^[A-Z]+", cn or "")
            if root and root.group(0) not in cn_roots:
                cn_roots.append(root.group(0))
        if cn_roots:
            queries.append(f"{base[0]} {' '.join(cn_roots[:3])}")

    deduped = []
    seen = set()
    for q in queries:
        qn = normalize_keyword(q)
        if qn and qn not in seen:
            seen.add(qn)
            deduped.append(q)
    return deduped[:10]




def _build_cluster_queries(keywords: List[str]) -> List[str]:
    """
    Builds cluster-level queries for interdisciplinary profiles so the recommender
    can retrieve books for meaningful subthemes instead of over-constraining one
    giant query.
    """
    clusters = {
        "analytical_environmental_chemistry": [],
        "omics_mass_spec": [],
        "public_health_exposure": [],
        "environment_climate_water": [],
    }

    for kw in keywords or []:
        k = normalize_keyword(kw)
        if any(x in k for x in ["analytical chemistry", "environmental chemistry", "chromatography", "mass spectrometry"]):
            clusters["analytical_environmental_chemistry"].append(kw)
        if any(x in k for x in ["metabolomics", "mass spectrometry", "chromatography"]):
            clusters["omics_mass_spec"].append(kw)
        if any(x in k for x in ["public health", "epidemiology", "toxicology", "exposure"]):
            clusters["public_health_exposure"].append(kw)
        if any(x in k for x in ["environmental science", "climate", "water quality", "environmental"]):
            clusters["environment_climate_water"].append(kw)

    queries: List[str] = []
    for terms in clusters.values():
        clean_terms = []
        seen = set()
        for t in terms:
            n = normalize_keyword(t)
            if n and n not in seen:
                seen.add(n)
                clean_terms.append(n)
        if len(clean_terms) >= 2:
            queries.append(" ".join(clean_terms[:4]))
        elif len(clean_terms) == 1:
            queries.append(clean_terms[0])

    # Explicit high-value interdisciplinary queries.
    joined = " ".join(normalize_keyword(k) for k in keywords or [])
    if "toxicology" in joined and "environment" in joined:
        queries.append("environmental toxicology exposure science")
    if "epidemiology" in joined and "environment" in joined:
        queries.append("environmental epidemiology public health")
    if "mass spectrometry" in joined and "metabolomics" in joined:
        queries.append("metabolomics mass spectrometry")
    if "water quality" in joined:
        queries.append("water quality environmental health")

    out = []
    seen = set()
    for q in queries:
        qn = normalize_keyword(q)
        if qn and qn not in seen:
            seen.add(qn)
            out.append(q)
    return out[:8]


def _collect_domain_book_candidates(
    *,
    keywords: List[str],
    lcsh_labels: List[str],
    call_numbers: List[str],
) -> List[Book]:
    keywords = [k for k in keywords if k]
    lcsh_labels = [x for x in lcsh_labels if x]

    query_terms: List[str] = []
    seen_terms = set()
    for term in lcsh_labels[:5] + keywords[:8]:
        norm = normalize_keyword(term)
        if norm and norm not in seen_terms:
            query_terms.append(term)
            seen_terms.add(norm)

    broad_query = " ".join(query_terms[:6]) or " ".join(keywords[:6])
    focused_terms = _select_specific_terms(keywords, lcsh_labels, max_terms=10)
    niche_queries = _build_niche_queries(keywords, lcsh_labels, call_numbers)
    cluster_queries = _build_cluster_queries(keywords)

    collected: List[Book] = []

    def safe_extend(fn, *args, **kwargs):
        try:
            collected.extend(fn(*args, **kwargs))
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
        except Exception:
            pass

    # General pool: good broad coverage.
    if broad_query:
        safe_extend(fetch_google_books_ranked, broad_query, order_by="newest", limit=20)
        safe_extend(fetch_google_books_ranked, broad_query, order_by="relevance", limit=20)

    # Focused pool: strong individual signals.
    for term in focused_terms[:8]:
        safe_extend(fetch_google_books_ranked, term, order_by="relevance", limit=8)
    for term in focused_terms[:5]:
        safe_extend(fetch_google_books_ranked, term, order_by="newest", limit=8)

    # Niche/intersection pool: the new research-intent-aware candidate source.
    for q in cluster_queries + niche_queries:
        safe_extend(fetch_google_books_ranked, q, order_by="relevance", limit=10)
        safe_extend(fetch_google_books_ranked, q, order_by="newest", limit=6)

    # Open Library subject pool: useful library/subject coverage.
    for subject in (lcsh_labels[:6] + focused_terms[:6]):
        safe_extend(fetch_openlibrary_subject_ranked, subject, broad_query or subject, limit=8)

    merged: List[Book] = []
    seen = set()
    for book in collected:
        if not book or not book.title:
            continue
        ident = _book_identity(book)
        if ident and ident not in seen:
            seen.add(ident)
            merged.append(book)
    return merged


def _safe_semantic_similarity(intent_text: str, book_text: str) -> float:
    """Returns 0-1 similarity when SentenceTransformer is available; otherwise 0."""
    if not intent_text or not book_text or not _SEMANTIC_AVAILABLE:
        return 0.0
    try:
        model = get_semantic_model()
        if model is None:
            return 0.0
        emb = model.encode([intent_text, book_text], convert_to_numpy=True, normalize_embeddings=True)
        return float(np.dot(emb[0], emb[1]))
    except Exception:
        return 0.0



GENERIC_PROFILE_BOOK_TITLES = {
    "nicomachean ethics",
    "sustainability",
    "events and sustainability",
    "events society and sustainability",
    "introduction to sustainability",
    "sustainability principles and practice",
    "the three levels of sustainability",
    "sustainability in the hospitality industry",
}

BROAD_SINGLE_TOPIC_TERMS = {
    "ethics", "sustainability", "migration", "learning", "law",
    "social", "sciences", "environmental", "technology", "studies",
}

HIGH_VALUE_PROFILE_PHRASES = {
    "ai ethics",
    "artificial intelligence moral ethical",
    "data ethics",
    "information technology moral ethical",
    "technology adoption",
    "technological innovations",
    "sustainability studies",
    "migration studies",
    "emigration immigration",
    "learning sciences",
    "computational social science",
    "social sciences data processing",
    "postcolonial studies",
    "postcolonialism",
    "environmental humanities",
    "human ecology",
    "cyber law",
    "cyberlaw",
    "computer crimes",
}

def _profile_keyword_hits_for_book(book: Book, keywords: List[str]) -> Tuple[List[str], bool]:
    """
    Returns matched faculty keywords and whether the match contains a high-value
    phrase. Used as a quality gate before ranking books for broad mixed profiles.
    """
    text = " ".join([
        book.title or "",
        book.authors or "",
        book.publisher or "",
        book.description or "",
    ]).lower()
    text_norm = normalize_keyword(text)
    text_tokens = _keyword_tokens(text_norm) - STOPWORDS_FOR_RECS

    hits: List[str] = []
    has_high_value_phrase = False

    for kw in keywords:
        kw_norm = normalize_keyword(kw)
        if not kw_norm:
            continue

        kw_tokens = (_keyword_tokens(kw_norm) - STOPWORDS_FOR_RECS) - BROAD_SINGLE_TOPIC_TERMS
        phrase_hit = kw_norm in text_norm

        high_value = (
            kw_norm in HIGH_VALUE_PROFILE_PHRASES
            or any(p in text_norm for p in HIGH_VALUE_PROFILE_PHRASES)
        )

        if phrase_hit:
            hits.append(kw)
            if high_value:
                has_high_value_phrase = True
            continue

        if kw_tokens and len(kw_tokens & text_tokens) >= max(1, min(2, len(kw_tokens))):
            hits.append(kw)
            if high_value:
                has_high_value_phrase = True

    return hits, has_high_value_phrase


def _passes_profile_book_gate(book: Book, *, keywords: List[str], lcsh_labels: List[str], mode: str) -> bool:
    """
    Prevents broad fallback profiles from being dominated by generic books
    that match only one broad term, such as plain "Ethics" or "Sustainability".
    """
    title_norm = normalize_keyword(book.title or "")

    if title_norm in GENERIC_PROFILE_BOOK_TITLES:
        return False

    # Keep the gate gentle for small/specific profiles.
    if len(keywords or []) < 5:
        return True

    hits, has_high_value_phrase = _profile_keyword_hits_for_book(book, keywords)
    distinct_hits = len({normalize_keyword(h) for h in hits})

    # Large interdisciplinary profiles often contain several clusters
    # (for example: environmental chemistry + public health + epidemiology).
    # Do not require every recommended book to cover the whole profile; allow
    # strong cluster-level matches while still blocking very generic fallback books.
    large_profile = len(keywords or []) >= 8

    if (mode or "").lower() == "niche":
        if distinct_hits >= 2 or has_high_value_phrase:
            return True
        if large_profile and distinct_hits >= 1:
            hit_norm = normalize_keyword(hits[0])
            hit_tokens = _keyword_tokens(hit_norm) - STOPWORDS_FOR_RECS
            # Allow single specific technical/environmental/public-health terms.
            if not (hit_tokens <= BROAD_SINGLE_TOPIC_TERMS or hit_norm in {"ethics", "sustainability", "migration", "learning", "law"}):
                return True
        return False

    # For the other modes, avoid books that only match one broad fallback topic.
    if distinct_hits == 0:
        label_text = " ".join(lcsh_labels or []).lower()
        book_text = " ".join([book.title or "", book.description or ""]).lower()
        return any(normalize_keyword(lbl) in normalize_keyword(book_text) for lbl in lcsh_labels or []) and bool(label_text)

    if distinct_hits == 1:
        hit_norm = normalize_keyword(hits[0])
        hit_tokens = _keyword_tokens(hit_norm) - STOPWORDS_FOR_RECS
        if has_high_value_phrase:
            return True
        # For large interdisciplinary profiles, one specific cluster match is useful.
        if large_profile and not (hit_tokens <= BROAD_SINGLE_TOPIC_TERMS or hit_norm in {"ethics", "sustainability", "migration", "learning", "law"}):
            return True
        if hit_tokens <= BROAD_SINGLE_TOPIC_TERMS or hit_norm in {"ethics", "sustainability", "migration", "learning", "law"}:
            return False

    return True


def _score_domain_book_v2(
    book: Book,
    *,
    keywords: List[str],
    lcsh_labels: List[str],
    call_numbers: List[str],
    mode: str = "balanced",
) -> Tuple[float, str]:
    mode = (mode or "balanced").lower()
    now_year = datetime.now().year

    book_text = " ".join([
        book.title or "",
        book.authors or "",
        book.publisher or "",
        book.description or "",
    ]).lower()
    book_tokens = _keyword_tokens(book_text)

    keyword_hits = []
    weighted_keyword_score = 0.0
    for kw in keywords:
        kw_norm = normalize_keyword(kw)
        if not kw_norm:
            continue
        kw_tokens = _keyword_tokens(kw_norm) - STOPWORDS_FOR_RECS
        if not kw_tokens:
            continue
        overlap = len(kw_tokens & book_tokens)
        phrase_hit = kw_norm in book_text
        # Weight specific terms more than generic ones.
        specificity = max(1, _term_specificity(kw_norm))
        if phrase_hit or overlap >= max(1, min(2, len(kw_tokens))):
            keyword_hits.append(kw)
            weighted_keyword_score += min(10, 3 + specificity + overlap * 2 + (3 if phrase_hit else 0))

    lcsh_hits = []
    for label in lcsh_labels:
        label_norm = normalize_keyword(label)
        label_tokens = _keyword_tokens(label_norm) - STOPWORDS_FOR_RECS
        if not label_tokens:
            continue
        if label_norm in book_text or len(label_tokens & book_tokens) >= max(1, min(2, len(label_tokens))):
            lcsh_hits.append(label)

    # Intersection score: rewards books that cover multiple distinct faculty interests.
    distinct_hit_count = len({normalize_keyword(x) for x in keyword_hits})
    intersection_score = min(30, max(0, distinct_hit_count - 1) * 8)

    # Specificity score: rewards hits on niche/technical keywords.
    specificity_score = min(25, sum(_term_specificity(x) for x in keyword_hits))

    year = book.first_publish_year
    if year:
        age = max(0, now_year - year)
        if age <= 3:
            recent_score = 20
        elif age <= 7:
            recent_score = 16
        elif age <= 15:
            recent_score = 11
        elif age <= 25:
            recent_score = 6
        else:
            recent_score = 2
    else:
        recent_score = 0

    keyword_score = min(45, weighted_keyword_score)
    lcsh_score = min(25, len(lcsh_hits) * 8)
    metadata_score = (5 if book.description else 0) + (5 if book.isbn else 0)

    source_bonus = 0
    if book.source_method == "google_books_relevance":
        source_bonus = 5
    elif book.source_method == "google_books_newest":
        source_bonus = 4
    elif book.source_method == "openlibrary_subject":
        source_bonus = 4

    semantic_score = 0.0
    if mode == "niche":
        intent_terms = _select_specific_terms(keywords, lcsh_labels, max_terms=14)
        intent_text = " ".join(intent_terms + (call_numbers or [])[:5])
        semantic_score = _safe_semantic_similarity(intent_text, book_text) * 30

    if mode == "recent":
        score = keyword_score * 0.45 + lcsh_score * 0.20 + recent_score * 1.60 + metadata_score + source_bonus
    elif mode == "relevant":
        score = keyword_score * 1.25 + lcsh_score * 1.15 + recent_score * 0.45 + metadata_score + source_bonus
    elif mode == "niche":
        score = (
            keyword_score * 0.85
            + lcsh_score * 0.55
            + intersection_score * 1.25
            + specificity_score * 1.15
            + semantic_score
            + recent_score * 0.35
            + metadata_score * 0.6
            + source_bonus
        )
    else:
        score = keyword_score * 1.00 + lcsh_score * 0.85 + recent_score * 0.90 + metadata_score + source_bonus

    reasons = []
    if mode == "niche":
        if keyword_hits:
            reasons.append("research-intent match: " + ", ".join(keyword_hits[:4]))
        if distinct_hit_count >= 2:
            reasons.append(f"connects {distinct_hit_count} faculty keywords")
        if semantic_score:
            reasons.append("semantic fit with combined keyword profile")
    else:
        if keyword_hits:
            reasons.append("matches " + ", ".join(keyword_hits[:3]))
    if lcsh_hits:
        reasons.append("aligns with LCSH " + ", ".join(lcsh_hits[:2]))
    if year and now_year - year <= 15:
        reasons.append(f"recent edition/year ({year})")
    elif year:
        reasons.append(f"published {year}")
    if book.isbn:
        reasons.append("has ISBN metadata")
    if not reasons:
        reasons.append("retrieved from subject/relevance search")

    return round(float(score), 2), "; ".join(reasons)


# Override the scoring function used by existing code.
_score_domain_book = _score_domain_book_v2


def recommend_domain_book_sets(
    *,
    keywords: List[str],
    lcsh_labels: List[str],
    call_numbers: List[str],
    limit: int = 10,
) -> Dict[str, List[Book]]:
    """
    Fetch candidates once, then return all recommendation modes so the frontend
    can switch modes without re-running the whole lookup.
    """
    keywords = [k for k in keywords if k]
    lcsh_labels = [x for x in lcsh_labels if x]
    call_numbers = [x for x in call_numbers if x]
    candidates = _collect_domain_book_candidates(
        keywords=keywords,
        lcsh_labels=lcsh_labels,
        call_numbers=call_numbers,
    )

    modes = ["balanced", "recent", "relevant", "niche"]
    output: Dict[str, List[Book]] = {}
    for mode in modes:
        scored: List[Book] = []
        fallback_scored: List[Book] = []

        for original in candidates:
            book = _clone_book_for_mode(original)
            score, reason = _score_domain_book_v2(
                book,
                keywords=keywords,
                lcsh_labels=lcsh_labels,
                call_numbers=call_numbers,
                mode=mode,
            )
            book.score = score
            book.relevance_reason = reason

            if _passes_profile_book_gate(book, keywords=keywords, lcsh_labels=lcsh_labels, mode=mode):
                scored.append(book)
            else:
                # Keep weak books only as an emergency fallback if the gate is too strict.
                book.score = round(score * 0.45, 2)
                book.relevance_reason = "low-confidence fallback; " + reason
                fallback_scored.append(book)

        scored.sort(key=lambda b: (b.score, b.first_publish_year or 0), reverse=True)
        fallback_scored.sort(key=lambda b: (b.score, b.first_publish_year or 0), reverse=True)

        if len(scored) < limit:
            scored.extend(fallback_scored[: max(0, limit - len(scored))])

        output[mode] = scored[:limit]
    return output


# Keep backward compatibility for any older API call path.
def recommend_domain_books_ranked(
    *,
    keywords: List[str],
    lcsh_labels: List[str],
    call_numbers: List[str],
    mode: str = "balanced",
    limit: int = 10,
) -> List[Book]:
    sets = recommend_domain_book_sets(
        keywords=keywords,
        lcsh_labels=lcsh_labels,
        call_numbers=call_numbers,
        limit=limit,
    )
    return sets.get((mode or "balanced").lower(), sets["balanced"])

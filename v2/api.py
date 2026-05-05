"""
FastAPI backend for the LCSH Explorer.

Version 0.5 — adds faculty domain profiling:

  POST /lookup           — single or multi-keyword lookup (existing behaviour)
  POST /lookup/faculty   — multi-keyword domain profiling for one or more faculty members

Install:
    pip install fastapi uvicorn requests rapidfuzz pandas sentence-transformers numpy

Run (dev):
    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

from typing import Dict, List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
import asyncio
import concurrent.futures
import io
import pandas as pd
import time
import re

from lcsh_mapper_backend import (
    process_keyword,
    process_faculty_row,
    synthesize_call_numbers,
    map_lcsh_to_call_numbers,
    LCC_SUBCLASS_LABELS,
    DEFAULT_BOOK_LIMIT,
    DomainProfile,
    recommend_domain_books_ranked,
    recommend_domain_book_sets,
    book_to_dict,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="LCSH Explorer API",
    description=(
        "Maps keywords to LCSH headings and recommends books. "
        "v0.5 adds multi-keyword faculty domain profiling."
    ),
    version="0.5",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread pool: the mapper makes blocking HTTP calls to id.loc.gov / Open Library
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)



def _expand_keyword_list(raw_keywords: List[str]) -> List[str]:
    """
    Accepts frontend/API keywords split by comma, semicolon, or newline.
    This prevents a semicolon-separated faculty profile from being treated as one giant keyword.
    """
    expanded: List[str] = []
    seen = set()

    for item in raw_keywords or []:
        if item is None:
            continue
        for part in re.split(r"[,;\n]+", str(item)):
            kw = part.strip()
            if not kw:
                continue
            key = kw.lower()
            if key not in seen:
                seen.add(key)
                expanded.append(kw)

    return expanded


# ---------------------------------------------------------------------------
# Shared schemas
# ---------------------------------------------------------------------------
class BookResult(BaseModel):
    title: str
    authors: str
    year: Optional[int] = None


class KeywordResult(BaseModel):
    keyword_raw: str
    keyword_norm: str
    keyword_type: str

    lcsh_label: Optional[str] = None
    lcsh_uri: Optional[str] = None
    lcsh_score: Optional[int] = None
    lcsh_matched_via: Optional[str] = None

    related_lcsh: List[str] = []

    lcc_letters: List[str] = []
    lcc_labels: Dict[str, str] = {}
    specific_call_numbers: List[str] = []
    books: List[BookResult] = []
    book_source: Optional[str] = None
    fallback_level: str
    reason: str


# ---------------------------------------------------------------------------
# /lookup  — existing per-keyword endpoint (unchanged behaviour)
# ---------------------------------------------------------------------------
class LookupRequest(BaseModel):
    keywords: List[str] = Field(..., min_items=1, max_items=50)
    book_limit: int = Field(DEFAULT_BOOK_LIMIT, ge=1, le=10)
    recommendation_mode: str = Field("balanced", pattern="^(balanced|recent|relevant|niche)$")
    domain_book_limit: int = Field(10, ge=1, le=20)


class LookupResponse(BaseModel):
    results: List[KeywordResult]
    summary: dict
    domain: dict = {}


def _result_to_keyword_result(result) -> KeywordResult:
    related = [
        x for x in [result.related_lcsh_1, result.related_lcsh_2, result.related_lcsh_3]
        if x
    ]
    lcc = result.lcc_letters.split(";") if result.lcc_letters else []
    lcc_labels = {code: LCC_SUBCLASS_LABELS.get(code, code) for code in lcc}
    # Get specific numeric call numbers for each matched term
    specific_cns = []
    seen_cns = set()
    for term in ([result.lcsh_label] if result.lcsh_label else []) + [result.keyword_raw]:
        for cn in map_lcsh_to_call_numbers(term or ""):
            if cn not in seen_cns and len(cn) > 2:
                specific_cns.append(cn)
                seen_cns.add(cn)
    books = [
        BookResult(title=raw, authors="", year=None)
        for raw in [
            result.recommended_book_1,
            result.recommended_book_2,
            result.recommended_book_3,
            result.recommended_book_4,
            result.recommended_book_5,
        ]
        if raw
    ]
    return KeywordResult(
        keyword_raw=result.keyword_raw,
        keyword_norm=result.keyword_norm,
        keyword_type=result.keyword_type,
        lcsh_label=result.lcsh_label,
        lcsh_uri=result.lcsh_uri,
        lcsh_score=result.lcsh_score,
        lcsh_matched_via=result.lcsh_matched_via,
        related_lcsh=related,
        lcc_letters=lcc,
        lcc_labels=lcc_labels,
        specific_call_numbers=specific_cns,
        books=books,
        book_source=result.recommendation_source,
        fallback_level=result.fallback_level,
        reason=result.reason,
    )


def _process_one(keyword_raw: str, book_limit: int) -> KeywordResult:
    result = process_keyword(keyword_raw, book_limit=book_limit)
    return _result_to_keyword_result(result)


@app.post("/lookup", response_model=LookupResponse)
async def lookup(req: LookupRequest):
    """
    Map one or more keywords through the A→SEM→B→C→D LCSH fallback chain
    and return subject headings + book recommendations.
    Keywords are processed independently — for cross-keyword domain analysis
    use POST /lookup/faculty instead.
    """
    keywords = _expand_keyword_list(req.keywords)
    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(_executor, _process_one, kw, req.book_limit)
        for kw in keywords
    ]
    results: List[KeywordResult] = await asyncio.gather(*tasks)

    summary = {
        "total": len(results),
        "matched": sum(1 for r in results if r.reason.startswith("OK")),
        "skipped": sum(1 for r in results if r.fallback_level == "skipped"),
        "no_match": sum(1 for r in results if r.fallback_level == "none"),
        "by_fallback_level": {
            lvl: sum(1 for r in results if r.fallback_level == lvl)
            for lvl in ("A", "LOCAL", "SEM", "B", "C", "D")
        },
    }
    # Synthesize domain call numbers across all keywords
    lcsh_labels_list = [r.lcsh_label for r in results]
    cn = synthesize_call_numbers(keywords=keywords, lcsh_labels=lcsh_labels_list)
    recommendation_sets_raw = recommend_domain_book_sets(
        keywords=keywords,
        lcsh_labels=[label for label in lcsh_labels_list if label],
        call_numbers=cn.specific_call_numbers,
        limit=req.domain_book_limit,
    )

    recommendation_sets = {
        mode: [
            {
                **book_to_dict(b),
                "call_numbers": cn.specific_call_numbers[:8],
                "primary_range": cn.primary_range,
                "recommendation_mode": mode,
            }
            for b in books
        ]
        for mode, books in recommendation_sets_raw.items()
    }

    selected_mode = req.recommendation_mode if req.recommendation_mode in recommendation_sets else "balanced"

    domain = {
        "primary_range": cn.primary_range,
        "ranked_lcc": cn.ranked_lcc,
        "lcc_labels": cn.lcc_labels,
        "specific_call_numbers": cn.specific_call_numbers,
        "vote_counts": cn.vote_counts,
        "coverage": round(cn.coverage, 3),
        "recommendation_mode": selected_mode,
        "recommendation_sets": recommendation_sets,
        "recommended_books": recommendation_sets.get(selected_mode, []),
    }
    return LookupResponse(results=results, summary=summary, domain=domain)


# ---------------------------------------------------------------------------
# /lookup/faculty  — NEW: multi-keyword domain profiling per faculty member
# ---------------------------------------------------------------------------

class FacultyRow(BaseModel):
    """
    A single faculty member with one or more research keywords.
    `faculty_id` is any identifier you want echoed back (name, ID, email…).
    """
    faculty_id: Optional[str] = None
    keywords: List[str] = Field(..., min_items=1, max_items=100)
    book_limit: int = Field(10, ge=1, le=20)


class FacultyLookupRequest(BaseModel):
    """
    Send one or more faculty rows in a single request.
    Each row is processed independently; keywords *within* a row are
    aggregated to build a domain profile for that person.
    """
    rows: List[FacultyRow] = Field(..., min_items=1, max_items=200)


class DomainProfileResponse(BaseModel):
    """
    Domain profile for one faculty member.

    top_lcsh_headings   — most frequent LCSH headings across all keywords
                          (primary + related), ranked by occurrence count
    dominant_lcc_letters — LCC call-letter codes ranked by how many
                           keywords map to them (use these for shelf browsing)
    inferred_domain     — human-readable discipline label, e.g.
                          "Computer Science / Engineering"
    domain_books        — up to 10 books that span the breadth of the
                          faculty member's domain (not tied to any single keyword)
    keyword_results     — individual per-keyword breakdowns (same schema as /lookup)
    stats               — matched / skipped / no_match counts
    """
    faculty_id: Optional[str] = None
    inferred_domain: str
    dominant_lcc_letters: List[str]
    top_lcsh_headings: List[str]
    domain_books: List[str]
    keyword_results: List[KeywordResult]
    stats: dict


class FacultyLookupResponse(BaseModel):
    profiles: List[DomainProfileResponse]
    summary: dict


def _profile_to_response(profile: DomainProfile) -> DomainProfileResponse:
    kw_results = [_result_to_keyword_result(r) for r in profile.keyword_results]
    return DomainProfileResponse(
        faculty_id=profile.faculty_id,
        inferred_domain=profile.inferred_domain,
        dominant_lcc_letters=profile.dominant_lcc_letters,
        top_lcsh_headings=profile.top_lcsh_headings,
        domain_books=profile.domain_books,
        keyword_results=kw_results,
        stats={
            "keyword_count": profile.keyword_count,
            "matched": profile.matched_count,
            "skipped": profile.skipped_count,
            "no_match": profile.no_match_count,
        },
    )


def _process_faculty_row(row: FacultyRow) -> DomainProfileResponse:
    profile = process_faculty_row(
        keywords=row.keywords,
        faculty_id=row.faculty_id,
        book_limit=row.book_limit,
    )
    return _profile_to_response(profile)


@app.post("/lookup/faculty", response_model=FacultyLookupResponse)
async def lookup_faculty(req: FacultyLookupRequest):
    """
    Multi-keyword domain profiling for one or more faculty members.

    For each row:
    - Runs the full LCSH/LCC pipeline on every keyword individually.
    - Aggregates LCSH headings and LCC call-number codes across all keywords
      to infer the faculty member's primary research domain.
    - Fetches domain-aware book recommendations that cover the *breadth* of
      their work rather than any single keyword.

    Typical CSV workflow:
      Send one FacultyRow per CSV row, with all keyword columns merged into
      the `keywords` list. Get back `dominant_lcc_letters` to drive call-number
      shelf recommendations and `domain_books` for collection development.
    """
    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(_executor, _process_faculty_row, row)
        for row in req.rows
    ]
    profiles: List[DomainProfileResponse] = await asyncio.gather(*tasks)

    summary = {
        "total_faculty": len(profiles),
        "total_keywords": sum(p.stats["keyword_count"] for p in profiles),
        "total_matched": sum(p.stats["matched"] for p in profiles),
        "domains_found": list({p.inferred_domain for p in profiles if p.inferred_domain}),
        "lcc_coverage": sorted(
            {lcc for p in profiles for lcc in p.dominant_lcc_letters}
        ),
    }
    return FacultyLookupResponse(profiles=profiles, summary=summary)




# ---------------------------------------------------------------------------
# /csv/faculty-recommendations  — Batch CSV workflow
# ---------------------------------------------------------------------------
def _split_keywords_from_row(row) -> List[str]:
    """
    Supports either:
      1. A single `keywords` column with comma-separated keywords.
      2. Multiple keyword columns such as keyword_1, keyword_2, research_area_1, etc.
    """
    if "keywords" in row and pd.notna(row.get("keywords")):
        raw = str(row.get("keywords", ""))
        return [k.strip() for k in re.split(r"[,;\n]+", raw) if k.strip()]

    keyword_values = []
    ignored = {
        "faculty_name", "faculty_id", "name", "email", "department",
        "test_case_id", "test_case_name", "description"
    }

    for col, value in row.items():
        if col in ignored:
            continue
        if pd.isna(value):
            continue
        text = str(value).strip()
        if not text:
            continue

        # Allow cells to contain either one keyword or comma-separated keywords.
        keyword_values.extend([k.strip() for k in re.split(r"[,;\n]+", text) if k.strip()])

    return keyword_values


def _format_book_list(books) -> str:
    """
    Turns ranked Book objects into a compact CSV-safe string.
    """
    formatted = []
    for b in books:
        item = b.title or ""
        if b.authors:
            item += f" by {b.authors}"
        if b.first_publish_year:
            item += f" ({b.first_publish_year})"
        if getattr(b, "score", None) is not None:
            item += f" [score: {b.score}]"
        if getattr(b, "relevance_reason", ""):
            item += f" — {b.relevance_reason}"
        formatted.append(item)
    return " | ".join(formatted)


@app.post("/csv/faculty-recommendations")
async def csv_faculty_recommendations(
    file: UploadFile = File(...),
    book_limit: int = 10,
):
    start_time = time.time()
    print("\n[CSV] Received CSV recommendation request")
    print(f"[CSV] File: {file.filename}")
    print(f"[CSV] Book limit per category: {book_limit}")

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    try:
        df = pd.read_csv(file.file)
        print(f"[CSV] Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
        print(f"[CSV] Columns: {list(df.columns)}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV is empty.")

    output_rows = []

    for idx, row in df.iterrows():
        row_start = time.time()
        row_dict = row.to_dict()

        faculty_name = str(
            row_dict.get("faculty_name")
            or row_dict.get("faculty_id")
            or row_dict.get("name")
            or row_dict.get("test_case_name")
            or f"row_{idx + 1}"
        ).strip()

        print(f"\n[CSV] Processing row {idx + 1}/{len(df)}: {faculty_name}")

        keywords = _split_keywords_from_row(row_dict)
        print(f"[CSV] Keywords found: {len(keywords)}")

        if keywords:
            print(f"[CSV] First few keywords: {keywords[:5]}")

        if not keywords:
            print(f"[CSV] Skipping row {idx + 1}: no keywords found")
            output_rows.append({
                "test_case_id": str(row_dict.get("test_case_id", "") or "").strip(),
                "faculty_name": faculty_name,
                "department": str(row_dict.get("department", "") or "").strip(),
                "keywords": "",
                "matched_lcsh": "",
                "primary_domain": "",
                "ranked_lcc": "",
                "call_numbers": "",
                "coverage": 0,
                "balanced_books": "",
                "recent_books": "",
                "relevant_books": "",
                "niche_books": "",
                "status": "skipped_no_keywords",
            })
            continue

        try:
            print("[CSV] Running LCSH/LCC keyword mapping...")
            results = [_process_one(kw, DEFAULT_BOOK_LIMIT) for kw in keywords]

            lcsh_labels = [r.lcsh_label for r in results if r.lcsh_label]
            print(f"[CSV] Matched LCSH headings: {len(lcsh_labels)}/{len(keywords)}")

            print("[CSV] Synthesizing call numbers...")
            cn = synthesize_call_numbers(
                keywords=keywords,
                lcsh_labels=lcsh_labels,
            )

            print(f"[CSV] Primary domain: {cn.primary_range}")
            print(f"[CSV] Specific call numbers: {cn.specific_call_numbers[:8]}")

            print("[CSV] Generating recommendation sets: balanced, recent, relevant, niche...")
            recommendation_sets_raw = recommend_domain_book_sets(
                keywords=keywords,
                lcsh_labels=lcsh_labels,
                call_numbers=cn.specific_call_numbers,
                limit=max(1, min(book_limit, 20)),
            )

            for mode, books in recommendation_sets_raw.items():
                print(f"[CSV] {mode}: {len(books)} books")

            output_rows.append({
                "test_case_id": str(row_dict.get("test_case_id", "") or "").strip(),
                "faculty_name": faculty_name,
                "department": str(row_dict.get("department", "") or "").strip(),
                "keywords": "; ".join(keywords),
                "matched_lcsh": "; ".join(lcsh_labels),
                "primary_domain": cn.primary_range,
                "ranked_lcc": "; ".join(cn.ranked_lcc),
                "call_numbers": "; ".join(cn.specific_call_numbers),
                "coverage": round(cn.coverage, 3),
                "balanced_books": _format_book_list(recommendation_sets_raw.get("balanced", [])),
                "recent_books": _format_book_list(recommendation_sets_raw.get("recent", [])),
                "relevant_books": _format_book_list(recommendation_sets_raw.get("relevant", [])),
                "niche_books": _format_book_list(recommendation_sets_raw.get("niche", [])),
                "status": "ok",
            })

            print(f"[CSV] Finished row {idx + 1} in {time.time() - row_start:.2f}s")

        except Exception as exc:
            print(f"[CSV][ERROR] Row {idx + 1} failed: {type(exc).__name__}: {exc}")

            output_rows.append({
                "test_case_id": str(row_dict.get("test_case_id", "") or "").strip(),
                "faculty_name": faculty_name,
                "department": str(row_dict.get("department", "") or "").strip(),
                "keywords": "; ".join(keywords),
                "matched_lcsh": "",
                "primary_domain": "",
                "ranked_lcc": "",
                "call_numbers": "",
                "coverage": 0,
                "balanced_books": "",
                "recent_books": "",
                "relevant_books": "",
                "niche_books": "",
                "status": f"error: {type(exc).__name__}: {exc}",
            })

    print(f"\n[CSV] Completed all rows in {time.time() - start_time:.2f}s")
    print(f"[CSV] Output rows: {len(output_rows)}")

    out_df = pd.DataFrame(output_rows)

    stream = io.StringIO()
    out_df.to_csv(stream, index=False)
    stream.seek(0)

    return StreamingResponse(
        iter([stream.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=faculty_book_recommendations.csv"
        },
    )

# ---------------------------------------------------------------------------
# Health + frontend
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": "0.5.1-keyword-split"}


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse("lcsh_explorer.html")
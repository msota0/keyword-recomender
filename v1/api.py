# """
# FastAPI backend for the LCSH Explorer frontend.

# Wraps lcsh_book_mapper.py so the browser calls this instead of
# re-implementing the logic in JavaScript.

# Install:
#     pip install fastapi uvicorn requests rapidfuzz pandas

# Run (dev):
#     uvicorn api:app --reload --port 8000

# The frontend must be served from the same origin, or you can open it
# directly as a file — CORS is open for local development by default.
# """

# from __future__ import annotations

# from typing import List, Optional
# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.staticfiles import StaticFiles
# from fastapi.responses import FileResponse
# from pydantic import BaseModel, Field
# import asyncio
# import concurrent.futures

# # Import everything from the mapper so we don't duplicate logic
# from mapper_version import (
#     normalize_keyword,
#     classify_keyword,
#     build_search_variants,
#     run_fallback_chain,
#     recommend_books,
#     map_lcsh_to_lcc_letters,
#     format_book,
#     DEFAULT_BOOK_LIMIT,
# )

# # ---------------------------------------------------------------------------
# # App setup
# # ---------------------------------------------------------------------------
# app = FastAPI(
#     title="LCSH Explorer API",
#     description="Maps keywords to LCSH headings and recommends books via Open Library.",
#     version="0.3",
# )

# # Open CORS for local dev — tighten this for production
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Serve the frontend HTML at / if lcsh_explorer.html exists alongside api.py
# try:
#     @app.get("/", include_in_schema=False)
#     def serve_frontend():
#         return FileResponse("lcsh_explorer.html")
# except Exception:
#     pass

# # Thread pool for the blocking HTTP calls inside the mapper
# _executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

# # ---------------------------------------------------------------------------
# # Schemas
# # ---------------------------------------------------------------------------
# class LookupRequest(BaseModel):
#     keywords: List[str] = Field(..., min_items=1, max_items=50)
#     book_limit: int = Field(DEFAULT_BOOK_LIMIT, ge=1, le=10)


# class BookResult(BaseModel):
#     title: str
#     authors: str
#     year: Optional[int]


# class KeywordResult(BaseModel):
#     keyword_raw: str
#     keyword_norm: str
#     keyword_type: str
#     lcsh_label: Optional[str]
#     lcsh_uri: Optional[str]
#     lcsh_score: Optional[int]
#     lcsh_matched_via: Optional[str]
#     lcc_letters: List[str]
#     books: List[BookResult]
#     book_source: Optional[str]
#     fallback_level: str          # A / B / C / D / none / skipped
#     reason: str


# class LookupResponse(BaseModel):
#     results: List[KeywordResult]
#     summary: dict


# # ---------------------------------------------------------------------------
# # Core processing (runs in thread pool to avoid blocking the event loop)
# # ---------------------------------------------------------------------------
# def _process_one(keyword_raw: str, book_limit: int) -> KeywordResult:
#     k_norm = normalize_keyword(keyword_raw)
#     k_type = classify_keyword(k_norm)

#     if k_type in {"ADMIN", "NOISE"}:
#         return KeywordResult(
#             keyword_raw=keyword_raw,
#             keyword_norm=k_norm,
#             keyword_type=k_type,
#             lcsh_label=None,
#             lcsh_uri=None,
#             lcsh_score=None,
#             lcsh_matched_via=None,
#             lcc_letters=[],
#             books=[],
#             book_source=None,
#             fallback_level="skipped",
#             reason="Skipped (admin/noise keyword)",
#         )

#     best, fallback_level = run_fallback_chain(k_norm)

#     if not best:
#         book_objs, source = recommend_books(k_norm, None, limit=book_limit)
#         return KeywordResult(
#             keyword_raw=keyword_raw,
#             keyword_norm=k_norm,
#             keyword_type=k_type,
#             lcsh_label=None,
#             lcsh_uri=None,
#             lcsh_score=None,
#             lcsh_matched_via=None,
#             lcc_letters=[],
#             books=[_to_book_result(b) for b in book_objs],
#             book_source=source,
#             fallback_level="none",
#             reason="No LCSH match after full fallback chain",
#         )

#     lcc = map_lcsh_to_lcc_letters(best.label)

#     # For A-level matches the LCSH heading is precise, so use it as primary.
#     # For B/C/D fallbacks the heading is broader (e.g. "Ethics" for "AI ethics"),
#     # so use the original keyword as primary and the LCSH heading as fallback.
#     if fallback_level == "A":
#         book_objs, source = recommend_books(best.label, k_norm, limit=book_limit)
#     else:
#         book_objs, source = recommend_books(k_norm, best.label, limit=book_limit)

#     return KeywordResult(
#         keyword_raw=keyword_raw,
#         keyword_norm=k_norm,
#         keyword_type=k_type,
#         lcsh_label=best.label,
#         lcsh_uri=best.uri,
#         lcsh_score=best.score,
#         lcsh_matched_via=best.matched_via,
#         lcc_letters=lcc,
#         books=[_to_book_result(b) for b in book_objs],
#         book_source=source,
#         fallback_level=fallback_level,
#         reason="OK" if book_objs else "OK (no books found)",
#     )


# def _to_book_result(book) -> BookResult:
#     return BookResult(
#         title=book.title,
#         authors=book.authors,
#         year=book.first_publish_year,
#     )


# # ---------------------------------------------------------------------------
# # Endpoints
# # ---------------------------------------------------------------------------
# @app.post("/lookup", response_model=LookupResponse)
# async def lookup(req: LookupRequest):
#     """
#     Map one or more keywords through the A->B->C->D LCSH fallback chain
#     and return subject headings + book recommendations.
#     """
#     loop = asyncio.get_event_loop()

#     # Run each keyword in the thread pool (they're blocking HTTP calls)
#     tasks = [
#         loop.run_in_executor(_executor, _process_one, kw, req.book_limit)
#         for kw in req.keywords
#     ]
#     results: List[KeywordResult] = await asyncio.gather(*tasks)

#     summary = {
#         "total": len(results),
#         "matched": sum(1 for r in results if r.reason.startswith("OK")),
#         "skipped": sum(1 for r in results if r.fallback_level == "skipped"),
#         "no_match": sum(1 for r in results if r.fallback_level == "none"),
#         "by_fallback_level": {
#             lvl: sum(1 for r in results if r.fallback_level == lvl)
#             for lvl in ("A", "B", "C", "D")
#         },
#     }

#     return LookupResponse(results=results, summary=summary)


# @app.get("/health")
# def health():
#     return {"status": "ok", "version": "0.3"}

# @app.get("/")
# def serve_frontend():
#     return FileResponse("lcsh_explorer.html")

from __future__ import annotations

from typing import List, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import asyncio
import concurrent.futures

# from lcsh_mapper_backend import (
#     normalize_keyword,
#     classify_keyword,
#     run_fallback_chain,
#     recommend_books,
#     map_lcsh_to_lcc_letters,
#     DEFAULT_BOOK_LIMIT,
# )

from lcsh_mapper_backend import (
    process_keyword,
    DEFAULT_BOOK_LIMIT,
)

app = FastAPI(
    title="LCSH Explorer API",
    description="Maps keywords to LCSH headings and recommends books via a library subject intelligence workflow.",
    version="0.4",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)


class LookupRequest(BaseModel):
    keywords: List[str] = Field(..., min_items=1, max_items=50)
    book_limit: int = Field(DEFAULT_BOOK_LIMIT, ge=1, le=10)


class BookResult(BaseModel):
    title: str
    authors: str
    year: Optional[int]


class KeywordResult(BaseModel):
    keyword_raw: str
    keyword_norm: str
    keyword_type: str

    lcsh_label: Optional[str]
    lcsh_uri: Optional[str]
    lcsh_score: Optional[int]
    lcsh_matched_via: Optional[str]

    related_lcsh: List[str]

    lcc_letters: List[str]
    books: List[BookResult]
    book_source: Optional[str]
    fallback_level: str
    reason: str


class LookupResponse(BaseModel):
    results: List[KeywordResult]
    summary: dict


def _to_book_result(book) -> BookResult:
    return BookResult(
        title=book.title,
        authors=book.authors,
        year=book.first_publish_year,
    )

def _trace(keyword_raw: str, keyword_norm: str, lcsh_label, lcc_letters, books, fallback_level):
    print(
        f"[TRACE] keyword='{keyword_raw}' "
        f"norm='{keyword_norm}' "
        f"-> lcsh='{lcsh_label or 'None'}' "
        f"-> lcc={lcc_letters or []} "
        f"-> books={len(books) if books else 0} "
        f"-> fallback='{fallback_level}'"
    )

def _process_one(keyword_raw: str, book_limit: int) -> KeywordResult:
    result = process_keyword(keyword_raw, book_limit=book_limit)

    related = [
        x for x in [
            result.related_lcsh_1,
            result.related_lcsh_2,
            result.related_lcsh_3,
        ] if x
    ]

    lcc = result.lcc_letters.split(";") if result.lcc_letters else []

    books = []
    for raw_book in [
        result.recommended_book_1,
        result.recommended_book_2,
        result.recommended_book_3,
        result.recommended_book_4,
        result.recommended_book_5,
    ]:
        if raw_book:
            books.append(BookResult(
                title=raw_book,
                authors="",
                year=None,
            ))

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
        books=books,
        book_source=result.recommendation_source,
        fallback_level=result.fallback_level,
        reason=result.reason,
    )

@app.post("/lookup", response_model=LookupResponse)
async def lookup(req: LookupRequest):
    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(_executor, _process_one, kw, req.book_limit)
        for kw in req.keywords
    ]
    results: List[KeywordResult] = await asyncio.gather(*tasks)

    summary = {
        "total": len(results),
        "matched": sum(1 for r in results if r.reason.startswith("OK")),
        "skipped": sum(1 for r in results if r.fallback_level == "skipped"),
        "no_match": sum(1 for r in results if r.fallback_level == "none"),
        "by_fallback_level": {
            lvl: sum(1 for r in results if r.fallback_level == lvl)
            for lvl in ("A", "SEM", "B", "C", "D")
        },
    }

    return LookupResponse(results=results, summary=summary)


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.4"}


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse("lcsh_explorer.html")
# LCSH Book Mapper - Backend Documentation

## Overview

**mapper_version.py** is the backend service for a fullstack application that maps user-provided keywords to Library of Congress Subject Headings (LCSH) and recommends relevant academic books. It serves dual purposes:
1. **CLI Tool**: Accepts CSV or TXT files containing keywords and outputs enriched CSV with LCSH mappings and book recommendations
2. **Backend API**: Powers the UI application (accessible via HTTP endpoints defined in api.py)

---

## Core Functionality

### Main Workflow: Keyword → LCSH → Book Recommendations

1. **Input**: Keywords from CSV/TXT files
2. **Normalization**: Standardize keyword format (lowercase, remove special chars, apply expansions)
3. **LCSH Mapping**: Match keywords to Library of Congress Subject Headings using fallback chain (A→B→C→D)
4. **LCC Classification**: Map LCSH to Library of Congress Classification letters
5. **Book Recommendation**: Fetch books from Open Library and Google Books APIs
6. **Output**: Enriched CSV with LCSH labels, URIs, classification codes, and recommended books

---

## Architecture & Key Components

### 1. **Keyword Normalization & Classification**

#### `normalize_keyword(s: str) -> str`
- Converts to lowercase
- Removes parentheses, brackets, special characters
- Expands abbreviations (e.g., "ai" → "artificial intelligence")
- Applies canonical expansion rules from `EXPANSIONS` dictionary

#### `classify_keyword(norm: str) -> str`
- Categorizes keywords as:
  - `NOISE`: Very short strings, common noise terms
  - `ADMIN`: Administrative metadata (vendor, resource, institution, etc.)
  - `TOPIC`: Valid subject terms
- Skips ADMIN/NOISE keywords entirely

#### `build_search_variants(keyword_norm: str) -> List[str]`
- Creates multiple search variants for fuzzy matching
- Includes direct keyword + all aliases from `ALIASES` dict
- Enables richer fuzzy matching against LCSH candidates

---

### 2. **LCSH Mapping (Library of Congress Subject Headings)**

The system uses a **4-stage fallback chain (A→B→C→D)** to handle keywords that don't match directly:

#### **Stage A: Direct LCSH Suggest + Aliases**
- Calls Library of Congress LCSH suggest API: `https://id.loc.gov/authorities/subjects/suggest/`
- Uses all search variants (keyword + aliases) for fuzzy matching
- Returns candidates ranked by fuzzy match score

#### **Stage B: Suffix Stripping**
Example: "migration studies" → "migration"
- Strips common trailing suffixes: `studies`, `science`, `research`, `theory`, `analysis`, `methodology`, `methods`, `education`, `management`, `policy`, `law`
- Retries LCSH lookup on simplified term
- Most effective for academic discipline keywords

#### **Stage C: Prefix Stripping / Head-Word Extraction**
Example: "behavioral economics" → "economics"
- Removes adjective prefixes: `modern`, `behavioral`, `computational`, `digital`, `global`, `quantitative`, etc.
- Falls back to taking the last/most significant word
- Recovers core discipline noun hidden behind modifiers

#### **Stage D: Curated Parent Term Map**
Example: "ai ethics" → "ethics"
- Uses `PARENT_TERMS` dictionary with hand-curated broader concepts
- For keywords that resist automatic suffix/prefix stripping
- Provides human-vetted fallback to known LCSH-friendly terms

#### **Ranking & Scoring**
- Combines multiple fuzzy matching strategies:
  - **Exact match**: 100 pts
  - **Substring match**: 92 pts
  - **Fuzzy token/partial match**: RapidFuzz scoring
- Bonus for label brevity (2 pts if heading is concise)
- **Threshold**: Only accepts candidates scoring ≥72

---

### 3. **LCC Classification Mapping**

#### `map_lcsh_to_lcc_letters(lcsh_label: str) -> List[str]`
Maps LCSH headings to Library of Congress Classification codes:
- **Z**: Libraries, Library Science, Bibliometrics
- **LB**: Education, Pedagogy, Curriculum
- **QA, TK**: Computer Science, Networks, Cybersecurity
- **K**: Law, Copyright, Intellectual Property
- **HB**: Economics, Finance
- **J**: Political Science, Government
- **BF**: Psychology
- **HM**: Sociology
- **B**: Philosophy, Ethics
- **D**: History
- **P**: Literature, Linguistics
- **N**: Art, Visual Culture, Design
- **M**: Music
- **BL**: Religion, Theology
- **GN**: Anthropology, Ethnology

Uses both:
- **Pre-computed `KNOWN_LCSH_TO_LCC` dictionary** for common mappings
- **Pattern matching** against keywords in LCSH heading for flexible classification

---

### 4. **Book Recommendation Engine**

Three-tiered approach with fallback:

#### **Tier 0: Google Books API** (Primary)
- `GOOGLE_BOOKS_VOLUMES` endpoint: `https://www.googleapis.com/books/v1/volumes`
- Fetches 4× requested limit to allow aggressive filtering
- Fast alternative when Open Library is slow

#### **Tier 1: Open Library Subject API**
- `OPENLIB_SUBJECTS`: `https://openlibrary.org/subjects/{slug}.json`
- Canonical subject lookup using LCSH heading as slug
- Best for high-precision results with formal subjects

#### **Tier 2: Open Library Keyword Search**
- `OPENLIB_SEARCH`: `https://openlibrary.org/search.json`
- Plain keyword search for broader coverage
- Good for compound terms without direct subject slug

#### **Tier 3: Fallback to Broader Terms**
- If primary keyword returns no results, retry with LCSH heading
- Uses both Google Books and Open Library APIs

#### **Fiction Detection & Filtering**
To prevent recommending novels for academic keywords:
- Detects fiction by: subject tags (`fiction`, `science fiction`, `thriller`, etc.)
- Known fiction authors: Science fiction authors (Asimov, Gibson, Heinlein, etc.), novelists (King, Rowling, Tolkien, etc.)
- **Result**: Non-fiction books prioritized, fiction dropped unless necessary

#### **Result Ranking & Deduplication**
- Scores documents by: title keyword overlap (6×), subject overlap (4×), publication year (2.5×), edition count (0.8×)
- Prefers recent publications (2022+) and widely-published editions
- Deduplicates by title + author pairs
- Returns top 5 (configurable) results

---

### 5. **Data Models**

```python
@dataclass Candidate
  - label: LCSH heading text
  - uri: LC Authority URI
  - score: Fuzzy match score (0-100)
  - matched_via: "exact" | "substring" | "fuzzy"

@dataclass Book
  - title, authors, first_publish_year, edition_count
  - work_key: OpenLibrary internal key
  - source_method: "google_books" | "subjects_api" | "keyword_search" | {fallback variants}

@dataclass Result
  - keyword_raw, keyword_norm, keyword_type
  - search_variants: "|"-joined list of all variants tried
  - lcsh_label, lcsh_uri, lcsh_score: LCSH heading + metadata
  - lcc_letters: ";"-joined classification codes
  - recommended_book_1 through recommended_book_5: Formatted book strings
  - recommendation_source: API that provided books
  - fallback_level: "A" | "B" | "C" | "D" | "none" | "skipped"
  - reason: Human-readable status message
```

---

## External Resources & APIs

### **Library of Congress (LC) Authorities**
- **LCSH Suggest API**: `https://id.loc.gov/authorities/subjects/suggest/?q={query}`
- Returns ranked list of official LCSH headings + URIs
- Rate limit: ~0.15s between calls to be respectful

### **Open Library**
- **Subject API**: `https://openlibrary.org/subjects/{slug}.json`
- **Search API**: `https://openlibrary.org/search.json`
- Large catalog of books with subject tags and edition metadata
- Good for academic, public domain, and self-published content

### **Google Books API**
- **Volumes Endpoint**: `https://www.googleapis.com/books/v1/volumes`
- Uses `printType=books` + English language filter
- Extracts categories, author info, publication dates
- Fallback when Open Library is unavailable

---

## Key Configuration & Dictionaries

### **Abbreviation Expansions (`EXPANSIONS`)**
```
oer → open educational resources
ai → artificial intelligence
ml → machine learning
hci → human computer interaction
cs → computer science
soc sci → social sciences
... (21 total)
```
Applied during normalization for better LCSH matching.

### **Manual Aliases (`ALIASES`)**
Maps 50+ keywords to related search terms for fuzzy matching:
```
heart failure → [cardiology, ventricular dysfunction, cardiac failure]
artificial intelligence → [machine learning, intelligent systems]
education → [teaching, learning, pedagogy]
... (50+ entries)
```
Enables synonym-based matching.

### **Admin/Noise Terms (`ADMIN_OR_NOISE`)**
Common metadata that are skipped: vendor, resource, resources, institution, free, priorities, etc.

### **Fiction Signals (`FICTION_SUBJECT_SIGNALS`)**
Keywords indicating fiction: "novel", "fantasy", "science fiction", "thriller", "romance", etc.

### **Fallback Suffix/Prefix Lists**
- **Suffixes to Strip** (7): studies, science, research, theory, analysis, methodology, education, management, policy, law
- **Prefixes to Strip** (16): ancient, modern, behavioral, computational, digital, global, historical, quantitative, social, urban, etc.

---

## Input/Output

### **Input Formats**
- **TXT Files**: Plain text, one keyword per line
- **CSV Files**: Automatically detects keyword column by name matching:
  - Priority: "keyword", "keywords", "term", "terms", "topic", "subjects"
  - Fallback: First column
  - Custom: `--column` CLI flag

### **Output Format (CSV)**
| Column | Description |
|--------|-------------|
| keyword_raw | Original input keyword |
| keyword_norm | Normalized form (lowercase, no special chars) |
| keyword_type | Classified as: TOPIC, ADMIN, NOISE |
| search_variants | All fuzzy match variants tried |
| lcsh_label | Matched LCSH heading |
| lcsh_uri | LC Authority URI |
| lcsh_score | Fuzzy match score (0-100) |
| lcc_letters | Classification codes; separated |
| recommended_book_1 through 5 | "Title by Authors (Year)" format |
| recommendation_source | Which API provided books |
| fallback_level | A (direct), B (suffix), C (prefix), D (curated), none (no match), skipped (noise) |
| reason | Status message |

---

## Performance & Tuning

### **Rate Limiting**
- `SLEEP_BETWEEN_CALLS_SEC = 0.15`: Respectful delay between LC Authority calls
- Prevents IP blocking from external APIs

### **Defaults**
- `REQUEST_TIMEOUT = 20` seconds
- `TOP_N_CANDIDATES = 10` LCSH candidates to rank
- `MIN_SCORE_THRESHOLD = 72` for accepting LCSH match
- `DEFAULT_BOOK_LIMIT = 5` books per keyword

### **Scalability Considerations**
- Processes keywords sequentially (one per loop)
- Could be parallelized with thread pool for large batches
- Caches none; fresh API calls for each run (intentional for live data)

---

## CLI Usage

```bash
# From TXT file
python mapper_version.py keywords.txt output.csv

# From CSV with auto-detected keyword column
python mapper_version.py keywords.csv mapped_output.csv

# From CSV with explicit column
python mapper_version.py data.csv output.csv --column "Subject Term"

# Custom book limit
python mapper_version.py keywords.txt output.csv --book-limit 10
```

### **Output Statistics**
```
Done. Total=150, OK=142, Skipped=5, NoMatch=3
Fallback breakdown — A:95  B:32  C:8  D:7
Wrote: output.csv
```
- **A-level matches** (direct LCSH): Most reliable
- **B-level matches** (suffix stripping): Common for "-studies" and "-science" keywords
- **C-level matches** (prefix removal): Effective for adjective-modified disciplines
- **D-level matches** (curated parent): Fallback for edge cases
- **None matches**: Keywords resistant to all strategies; still attempts keyword-based book search

---

## Dependencies

- **requests**: HTTP library for API calls
- **pandas**: CSV reading/writing
- **rapidfuzz**: Fuzzy string matching (token_set_ratio, partial_ratio)

Install:
```bash
pip install requests rapidfuzz pandas

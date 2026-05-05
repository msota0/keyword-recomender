# LCSH Explorer

## 1. High-Level Project Idea

LCSH Explorer is a faculty keyword analysis and book recommendation system.

It takes unstructured teaching or research keywords such as:

```text
Environmental chemistry, Mass spectrometry, Public health, Epidemiology
```

and converts them into a structured library-oriented profile:

```text
Keywords
→ Library of Congress Subject Headings (LCSH)
→ Library of Congress Classification (LCC) call numbers
→ Inferred research domain
→ Ranked academic book recommendations
```

The project is designed for library collection development, faculty research profiling, subject-area discovery, and exploratory book recommendation workflows.

The core problem it solves is:

> Faculty keywords are messy, inconsistent, and interdisciplinary. Library systems need structured headings, classifications, and call numbers to support discovery and recommendation.

LCSH Explorer acts as a bridge between free-form research language and structured library knowledge systems.

---

## 2. Main Features

### 2.1 Keyword Input

The system accepts multiple research or teaching keywords through the web UI or CSV workflow.

Supported separators:

```text
Comma
Semicolon
New line
```

Example:

```text
Environmental chemistry; Analytical chemistry; Mass spectrometry; Public health
```

The separator support is important because real faculty data often comes from spreadsheets, copy-pasted bios, survey forms, or mixed sources.

---

### 2.2 Keyword Normalization

Before lookup, each keyword is normalized.

The normalization logic:

- Lowercases text
- Removes unnecessary punctuation
- Converts symbols such as `&` into `and`
- Expands abbreviations
- Removes extra whitespace
- Standardizes spelling and formatting

Examples:

```text
AI  → artificial intelligence
ML  → machine learning
HCI → human computer interaction
OER → open educational resources
CS  → computer science
```

This step makes matching more consistent and prevents simple formatting differences from causing missed results.

---

### 2.3 Keyword Classification

Each normalized keyword is classified as either useful topic input or noise.

Examples of skipped/noise keywords:

```text
Free
Offered
Purchased
Resource
Methods
Research
Institution
Need to know
```

This prevents administrative or vague survey terms from polluting the LCSH and LCC inference.

---

### 2.4 LCSH Matching

The system maps each keyword to a Library of Congress Subject Heading.

It uses a multi-step fallback chain:

```text
A     Exact / strong LCSH match
LOCAL Local curated fallback
SEM   Semantic embedding match
B     Simplified suffix fallback
C     Prefix fallback
D     Parent concept fallback
none  No usable match
```

The goal is not only to find a match, but to find a match that is useful for classification and recommendation.

---

### 2.5 Local Fallbacks

Some research terms are common in faculty profiles but may not return clean results from the Library of Congress suggestion API.

For these, the backend uses curated local fallbacks.

Example:

```text
AI ethics                 → Artificial intelligence--Moral and ethical aspects
Data ethics               → Information technology--Moral and ethical aspects
Technology adoption       → Technological innovations
Sustainability studies    → Sustainability
Migration studies         → Emigration and immigration
Learning sciences         → Learning
Computational social science → Social sciences--Data processing
Environmental humanities  → Human ecology
Cyber law                 → Cyberlaw / Computer crimes
```

This improves stability for real-world interdisciplinary and emerging research areas.

---

### 2.6 Bad Match Filtering

Some API results look syntactically valid but are semantically wrong.

Example bad matches:

```text
Environmental humanities → Environmental Studies Building
Cyber law → CYBER 172 (Computer)
```

The backend rejects known noisy patterns such as:

```text
building
CYBER 172
computer-only artifact records
overly generic or irrelevant heading matches
```

This prevents incorrect headings from entering the downstream LCC and book recommendation logic.

---

### 2.7 LCC Call Number Mapping

After LCSH matching, the system maps headings and keywords to Library of Congress Classification areas.

It produces two levels of classification:

#### Subclass-level codes

Examples:

```text
QD  Chemistry
QP  Physiology / Biochemistry
QH  Biology / Cell Biology
QR  Microbiology / Bacteriology
RA  Public Health / Epidemiology
K   Law
LB  Education / Pedagogy
```

#### Specific call numbers

Examples:

```text
QD96.M3   Mass spectrometry
QP171     Metabolism / Metabolomics
QP501     Biochemistry
QH573     Cell biology
RA650     Epidemiology
TD193     Environmental chemistry
K564.C6   Cyber law / computer crimes
```

The specific call numbers are used to suggest shelf-browsing areas and improve recommendation reasoning.

---

### 2.8 Research Domain Inference

The system aggregates all keyword-level LCC mappings into a single research profile.

For each input set, it computes:

- Ranked LCC classes
- Vote counts per class
- Primary research domain
- Suggested shelf range
- Specific call numbers inferred from the keyword set
- Coverage score

Example:

```text
Input:
Biochemistry, Metabolomics, Proteomics, Molecular biology

Inferred domain:
QP / QH / QD

Meaning:
Physiology/Biochemistry + Biology/Cell Biology + Chemistry
```

This is the main “together all keywords” view shown in the UI.

---

### 2.9 Book Recommendation System

The system recommends books for the full keyword profile, not only for individual keywords.

It supports four recommendation modes:

```text
Balanced
Recent editions
Most relevant
Niche / research-intent-aware
```

All modes are computed in one backend call and returned to the frontend together. The UI can switch modes instantly without recomputing the whole pipeline.

---

## 3. Recommendation Logic

### 3.1 Book Sources

The system retrieves candidate books from:

### Google Books API

Used for:

- Recent editions
- Publication year
- Publisher metadata
- ISBN metadata
- Description metadata
- Modern academic titles

### OpenLibrary API

Used for:

- Subject-based discovery
- Broader coverage
- Works grouped by subject
- Supplementary book candidates

---

### 3.2 Candidate Retrieval Strategy

The backend does not rely on a single query.

It generates multiple query types:

```text
Broad profile query
Focused keyword queries
LCSH-based queries
Subject-based OpenLibrary queries
Recent Google Books queries
Relevance Google Books queries
```

Example:

```text
Input keywords:
Environmental chemistry, Mass spectrometry, Toxicology, Public health

Generated searches may include:
"Environmental chemistry Mass spectrometry Toxicology"
"Environmental chemistry"
"Mass spectrometry"
"Toxicology"
"Public health"
subject: Environmental chemistry
```

This increases recall and prevents the system from missing books just because one broad query was too restrictive.

---

### 3.3 General Ranking

For balanced, recent, and relevant modes, books are scored using signals such as:

```text
keyword_match
LCSH_match
recency_score
metadata_quality
source_bonus
```

Conceptually:

```text
score =
  keyword_match
+ LCSH_alignment
+ recency
+ metadata_quality
+ source_bonus
```

Where:

- Keyword match checks whether the title, description, publisher, or metadata contains important keyword terms.
- LCSH alignment checks whether the book aligns with matched subject headings.
- Recency rewards newer books, especially in “recent editions” mode.
- Metadata quality rewards books with descriptions and ISBNs.
- Source bonus rewards strong Google Books relevance results and OpenLibrary subject matches.

---

### 3.4 Recommendation Modes

### Balanced

Balanced mode attempts to combine relevance and recency.

Use this when:

- You want generally strong recommendations
- The faculty profile has multiple domains
- You do not want only the newest books
- You want a stable default

---

### Recent Editions

Recent mode emphasizes newer publication years.

Use this when:

- You want current books
- The field changes quickly
- You are evaluating acquisition opportunities
- You care about newer editions

---

### Most Relevant

Relevant mode emphasizes keyword and LCSH alignment more heavily than recency.

Use this when:

- A classic or older book may still be useful
- The faculty topic is stable
- Subject match matters more than publication year

---

### Niche / Research-Intent-Aware

Niche mode tries to recommend books that match the intersection of the keyword set.

Instead of recommending a general book on “Chemistry,” it tries to find books that connect multiple research signals.

Example:

```text
Metabolomics + Mass spectrometry + Molecular sensors
```

A niche recommendation should ideally match the combined research intent rather than only one broad term.

Niche mode uses:

- Combined keyword profile
- Semantic similarity
- Keyword overlap
- LCSH alignment
- Call number alignment
- Recency
- Generic-book filtering

---

## 4. Handling Interdisciplinary Profiles

Interdisciplinary keyword sets are difficult because they often contain several valid clusters.

Example:

```text
Environmental chemistry
Analytical chemistry
Mass spectrometry
Metabolomics
Public health
Epidemiology
Toxicology
Water quality
Climate change
Environmental science
```

This profile spans:

```text
Chemistry
Biochemistry
Public health
Environmental science
Environmental engineering
Physics/instrumentation
```

A strict recommender may fail if it tries to find books matching every keyword at once.

To handle this, the backend uses adaptive logic:

- It avoids over-filtering large interdisciplinary keyword sets.
- It allows books that strongly match one meaningful cluster.
- It still blocks clearly generic or irrelevant books.
- It keeps specific call number and keyword overlap signals in ranking.

This prevents the system from returning no books for legitimate interdisciplinary faculty profiles.

---

## 5. Generic Book Filtering

Some books are technically related but not useful recommendations.

Examples:

```text
Nicomachean Ethics
Generic Sustainability books
Events and Sustainability
Hospitality sustainability books
```

These may appear because broad fallback terms such as “Ethics” or “Sustainability” match too easily.

The backend filters these when they do not match enough meaningful research concepts.

The filtering logic considers:

- Title
- Description
- Publisher
- Keyword overlap
- Number of distinct meaningful topic hits
- Whether the profile is broad/interdisciplinary
- Whether the mode is niche

This keeps the recommendations closer to research intent.

---

## 6. API Design

The project uses FastAPI as the backend service.

### Main endpoints

```text
GET  /health
POST /lookup
POST /lookup/faculty
POST /csv/faculty-recommendations
GET  /
```

---

### GET /health

Checks that the API is online.

Example response:

```json
{
  "status": "ok",
  "version": "0.5"
}
```

---

### POST /lookup

Used by the frontend.

Input:

```json
{
  "keywords": [
    "Environmental chemistry",
    "Mass spectrometry",
    "Public health"
  ],
  "book_limit": 5,
  "recommendation_mode": "balanced",
  "domain_book_limit": 10
}
```

Output includes:

- Individual keyword results
- Summary counts
- Inferred domain
- LCC ranking
- Specific call numbers
- Recommendation sets for all modes

---

### POST /lookup/faculty

Used for batch-style faculty profile analysis through JSON.

Input:

```json
{
  "rows": [
    {
      "faculty_id": "Faculty A",
      "keywords": [
        "Biochemistry",
        "Metabolomics",
        "Proteomics"
      ],
      "book_limit": 10
    }
  ]
}
```

---

### POST /csv/faculty-recommendations

Used for CSV upload workflows.

Input CSV format:

```csv
faculty_name,keywords
Faculty A,"Biochemistry, Metabolomics, Proteomics"
Faculty B,"Machine learning, Bioinformatics, Computational biology"
```

The endpoint returns an output CSV with:

```text
faculty_name
keywords
matched_lcsh
primary_domain
ranked_lcc
call_numbers
coverage
balanced_books
recent_books
relevant_books
niche_books
status
```

This makes the system usable for spreadsheet-based faculty analysis.

---

## 7. Frontend Logic

The frontend is a single HTML/CSS/JavaScript interface.

It provides:

- Keyword text area
- API URL field
- API health check
- Recommendation mode selector
- Lookup button
- Domain visualization
- Recommended books section
- Per-keyword details tab

The frontend sends the complete keyword set to `/lookup`.

The backend returns all recommendation modes at once:

```json
{
  "domain": {
    "recommendation_sets": {
      "balanced": [],
      "recent": [],
      "relevant": [],
      "niche": []
    }
  }
}
```

The frontend stores the response and switches recommendation modes locally.

This means:

```text
Changing the dropdown does not rerun the backend.
```

---

## 8. CSV Workflow

The CSV workflow is useful for running the system over many faculty profiles or test cases.

### Step 1: Start the API

```bash
uvicorn api:app --reload --port 8000
```

### Step 2: Run the client script

```bash
python run_faculty_csv_recommendations.py   --input test_faculty_keywords.csv   --output faculty_book_recommendations.csv   --api http://127.0.0.1:8000
```

On Windows PowerShell:

```powershell
python run_faculty_csv_recommendations.py `
  --input test_faculty_keywords.csv `
  --output faculty_book_recommendations.csv `
  --api http://127.0.0.1:8000
```

The client uploads the CSV to the FastAPI endpoint and saves the returned CSV locally.

---

## 9. Terminal Logging

The CSV endpoint logs progress in the backend terminal.

Example logs:

```text
[CSV] Received CSV recommendation request
[CSV] Loaded CSV with 12 rows and 4 columns
[CSV] Processing row 1/12: Hard sciences / chemistry-heavy
[CSV] Keywords found: 16
[CSV] Running LCSH/LCC keyword mapping...
[CSV] Matched LCSH headings: 16/16
[CSV] Synthesizing call numbers...
[CSV] Primary domain: QD / QC / QP
[CSV] Generating recommendation sets: balanced, recent, relevant, niche...
[CSV] balanced: 10 books
[CSV] recent: 10 books
[CSV] relevant: 10 books
[CSV] niche: 10 books
[CSV] Finished row 1
```

The client script also logs:

```text
[CLIENT] Starting CSV recommendation request
[CLIENT] Uploading CSV and waiting for backend processing...
[CLIENT] Response status: 200
[CLIENT] Saved recommendations to: faculty_book_recommendations.csv
```

---

## 10. Project Structure

Recommended local structure:

```text
v2/
├── api.py
├── lcsh_mapper_backend.py
├── lcsh_explorer.html
├── run_faculty_csv_recommendations.py
├── test_faculty_keywords.csv
├── faculty_book_recommendations.csv
└── README.md
```

---

## 11. Setup

Install dependencies:

```bash
pip install fastapi uvicorn requests rapidfuzz pandas sentence-transformers numpy python-multipart
```

Run backend:

```bash
uvicorn api:app --reload --port 8000
```

Open frontend:

```text
http://127.0.0.1:8000
```

Or open the HTML file directly and set the API URL to:

```text
http://127.0.0.1:8000
```

---

## 12. Test Cases

### Test Case 1: Hard Sciences / Chemistry-Heavy

```text
Chemistry, Organic chemistry, Analytical chemistry, Physical chemistry, Environmental chemistry, Photochemistry, Fluorescence, Spectroscopy, Mass spectrometry, Chromatography, Hydrogen peroxide, Hydrogen sulfide, Sulfur, Sulfur compounds, Molecular sensors, Ion detection
```

Expected behavior:

```text
Dominant LCC areas: QD, QC, QP
Strong call numbers: QD96.M3, QD79.C4, QD96.F56
Recommendation focus: chemistry, analytical chemistry, instrumentation, spectroscopy
```

---

### Test Case 2: Biology / Biomedical

```text
Biology, Cell biology, Molecular biology, Biochemistry, Metabolomics, Proteomics, Genetics, Ecology, Bacteria, Microbiology, Biophysics, Medicine, Pharmacology, Drug delivery, Cancer, Immunology
```

Expected behavior:

```text
Dominant LCC areas: QH, QP, QR, RC, RS
Recommendation focus: molecular biology, biochemistry, biomedical sciences, immunology
```

---

### Test Case 3: Computational / Interdisciplinary

```text
Computer science, Computational biology, Bioinformatics, Artificial intelligence, Machine learning, Data science, Algorithms, Natural language processing, Computer vision, Human computer interaction, Information retrieval, Digital humanities
```

Expected behavior:

```text
Dominant LCC areas: QA, QH, T/TK depending on matches
Recommendation focus: AI, computational biology, bioinformatics, data science
```

---

### Test Case 4: Engineering / Materials / Nanotech

```text
Nanotechnology, Materials science, Engineering materials, Electrical engineering, Electronics, Robotics, Semiconductor materials, Polymer chemistry, Chemical sensors, Molecular sensors, Photonics, Optics
```

Expected behavior:

```text
Dominant LCC areas: QC, TK, TA, QD, TJ
Recommendation focus: nanotechnology, materials, sensors, photonics, engineering
```

---

### Test Case 5: Social Sciences / Policy

```text
Political science, Public policy, International relations, Economics, Behavioral economics, Sociology, Anthropology, Communication, Media studies, Human rights, Law, Environmental policy
```

Expected behavior:

```text
Dominant LCC areas: J, HB, HM, GN, P, K
Recommendation focus: policy, economics, sociology, communication, law
```

---

### Test Case 6: Humanities / Broader Fallback Test

```text
History, Modern history, Ancient history, Philosophy, Ethics, Epistemology, Literature, Narrative studies, Art history, Religious studies, Linguistics, Cultural studies, Gender studies
```

Expected behavior:

```text
Dominant LCC areas: D, B, BJ, PN, N, BL, P
Recommendation focus: humanities, philosophy, literature, cultural studies
```

---

### Test Case 7: Messy Faculty Keywords

```text
Metabolomics and Mass Spectrometry Studies, Molecular Sensors and Ion Detection, Mass Spectrometry Techniques and Applications, Sulfur Compounds in Biology, Environmental Exposure Analysis, Chemical Biology of Reactive Sulfur Species, Fluorescent Probe Development, Biomedical Imaging Applications
```

Expected behavior:

```text
Dominant LCC areas: QD, QP, QH, RC
Recommendation focus: metabolomics, mass spectrometry, sensors, sulfur biology, imaging
```

---

### Test Case 8: Abbreviations / Normalization

```text
AI, ML, HCI, UX, IR, OER, CS, Bioinformatics, NLP, CV, Data mining, Deep learning, Neural networks
```

Expected behavior:

```text
Abbreviations expand before matching.
Dominant LCC areas: QA, QH, ZA/LB depending on OER and IR matches
Recommendation focus: AI, ML, HCI, bioinformatics, information retrieval
```

---

### Test Case 9: Weak / Ambiguous Terms

```text
Methods, Research, General, Traditional, Offered, Purchased, Resource, Work, Comparison, Priorities, Free, Need to know, Institution
```

Expected behavior:

```text
Most or all terms should be skipped as noise/admin.
The system should avoid creating a misleading research domain.
```

---

### Test Case 10: Mixed Realistic Faculty Profile

```text
Environmental chemistry, Analytical chemistry, Mass spectrometry, Chromatography, Metabolomics, Public health, Epidemiology, Toxicology, Exposure science, Water quality, Climate change, Environmental science
```

Expected behavior:

```text
Dominant LCC areas: QD, TD/GE, RA, QP
Recommendation focus: environmental chemistry, analytical chemistry, toxicology, exposure science, environmental health
```

---

### Test Case 11: Library / Information Science

```text
Library science, Information literacy, Bibliometrics, Scientometrics, Information retrieval, Scholarly communication, Open educational resources, Digital libraries, Metadata, Cataloging, Research data management
```

Expected behavior:

```text
Dominant LCC areas: Z, ZA, LB, QA
Recommendation focus: library science, information retrieval, scholarly communication, metadata, research data
```

---

### Test Case 12: Fallback Behavior

```text
AI ethics, Data ethics, Technology adoption, Sustainability studies, Migration studies, Learning sciences, Computational social science, Postcolonial studies, Environmental humanities, Cyber law
```

Expected behavior:

```text
Tests local fallbacks and bad-match filtering.
Should avoid noisy matches such as Environmental Studies Building or CYBER 172.
Should avoid overly generic recommendations such as Nicomachean Ethics unless explicitly relevant.
Recommendation focus: AI ethics, data ethics, technology and society, computational social science, environmental humanities, cyber law
```

---

## 13. Known Limitations

- The Library of Congress suggestion API can return unexpected or overly specific records.
- Google Books can return broad or commercial titles.
- OpenLibrary subject coverage varies by topic.
- LCC mappings are partly curated and should be expanded over time.
- Recommendations depend on public metadata quality.
- The system is not a replacement for librarian review.
- Highly interdisciplinary profiles require adaptive ranking and may still need manual evaluation.

---

## 14. Future Improvements

Potential next steps:

- Add librarian feedback loop
- Track clicked/saved recommendations
- Add collection availability from local catalog
- Add MARC/catalog integration
- Add department-level aggregation
- Add export to Excel with multiple sheets
- Add book-level explanations in separate CSV columns
- Improve semantic clustering for interdisciplinary keyword sets
- Add caching for LCSH and book API calls
- Add persistent database for processed faculty profiles
- Add admin dashboard for collection development
- Add confidence scores for LCSH and LCC mappings

---

## 15. Summary

LCSH Explorer turns messy faculty research keywords into structured, explainable library intelligence.

It combines:

```text
LCSH mapping
LCC call number inference
Research domain synthesis
Multi-source book retrieval
Recommendation ranking
CSV batch processing
Interactive frontend visualization
```

The system is especially useful for library collection development, research support, subject discovery, and faculty profile analysis.


#### Test Case 1: Hard sciences / chemistry-heavy
Chemistry, Organic chemistry, Analytical chemistry, Physical chemistry, Environmental chemistry, Photochemistry, Fluorescence, Spectroscopy, Mass spectrometry, Chromatography, Hydrogen peroxide, Hydrogen sulfide, Sulfur, Sulfur compounds, Molecular sensors, Ion detection

#### Test Case 2: Biology / biomedical
Biology, Cell biology, Molecular biology, Biochemistry, Metabolomics, Proteomics, Genetics, Ecology, Bacteria, Microbiology, Biophysics, Medicine, Pharmacology, Drug delivery, Cancer, Immunology

####  Test Case 3: Computational / interdisciplinary
Computer science, Computational biology, Bioinformatics, Artificial intelligence, Machine learning, Data science, Algorithms, Natural language processing, Computer vision, Human computer interaction, Information retrieval, Digital humanities

#### Test Case 4: Engineering / materials / nanotech
Nanotechnology, Materials science, Engineering materials, Electrical engineering, Electronics, Robotics, Semiconductor materials, Polymer chemistry, Chemical sensors, Molecular sensors, Photonics, Optics

####  Test Case 5: Social sciences / policy
Political science, Public policy, International relations, Economics, Behavioral economics, Sociology, Anthropology, Communication, Media studies, Human rights, Law, Environmental policy

#### Test Case 6: Humanities / broader fallback test
History, Modern history, Ancient history, Philosophy, Ethics, Epistemology, Literature, Narrative studies, Art history, Religious studies, Linguistics, Cultural studies, Gender studies

#### Test Case 7: Messy faculty keywords
Metabolomics and Mass Spectrometry Studies, Molecular Sensors and Ion Detection, Mass Spectrometry Techniques and Applications, Sulfur Compounds in Biology, Environmental Exposure Analysis, Chemical Biology of Reactive Sulfur Species, Fluorescent Probe Development, Biomedical Imaging Applications

#### Test Case 8: Abbreviations / normalization test
AI, ML, HCI, UX, IR, OER, CS, Bioinformatics, NLP, CV, Data mining, Deep learning, Neural networks

#### Test Case 9: Weak/ambiguous terms
Methods, Research, General, Traditional, Offered, Purchased, Resource, Work, Comparison, Priorities, Free, Need to know, Institution

#### Test Case 10: Mixed realistic faculty profile
Environmental chemistry, Analytical chemistry, Mass spectrometry, Chromatography, Metabolomics, Public health, Epidemiology, Toxicology, Exposure science, Water quality, Climate change, Environmental science

#### Test Case 11: Library/information science
Library science, Information literacy, Bibliometrics, Scientometrics, Information retrieval, Scholarly communication, Open educational resources, Digital libraries, Metadata, Cataloging, Research data management

#### Test Case 12: Should test fallback behavior
AI ethics, Data ethics, Technology adoption, Sustainability studies, Migration studies, Learning sciences, Computation
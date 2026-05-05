from __future__ import annotations

import argparse
import time
from pathlib import Path
import requests


def call_csv_endpoint(api_base: str, input_csv: Path, output_csv: Path, book_limit: int = 10) -> None:
    start = time.time()
    api_base = api_base.rstrip("/")
    endpoint = f"{api_base}/csv/faculty-recommendations"

    print("[CLIENT] Starting CSV recommendation request")
    print(f"[CLIENT] API endpoint: {endpoint}")
    print(f"[CLIENT] Input CSV: {input_csv}")
    print(f"[CLIENT] Output CSV: {output_csv}")
    print(f"[CLIENT] Book limit: {book_limit}")

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    print(f"[CLIENT] Input file size: {input_csv.stat().st_size / 1024:.2f} KB")
    print("[CLIENT] Uploading CSV and waiting for backend processing...")

    with input_csv.open("rb") as f:
        files = {
            "file": (input_csv.name, f, "text/csv"),
        }
        params = {
            "book_limit": book_limit,
        }

        response = requests.post(endpoint, files=files, params=params, timeout=1200)

    print(f"[CLIENT] Response status: {response.status_code}")

    if not response.ok:
        print("[CLIENT][ERROR] API request failed")
        print(response.text)
        raise RuntimeError(
            f"API request failed with status {response.status_code}:\n{response.text}"
        )

    output_csv.write_bytes(response.content)

    print(f"[CLIENT] Saved recommendations to: {output_csv}")
    print(f"[CLIENT] Output file size: {output_csv.stat().st_size / 1024:.2f} KB")
    print(f"[CLIENT] Total time: {time.time() - start:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Call LCSH Explorer CSV recommendation endpoint.")
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument("--output", default="faculty_book_recommendations.csv", help="Path to output CSV.")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="FastAPI base URL.")
    parser.add_argument("--book-limit", type=int, default=10, help="Books per recommendation category. Max 20.")
    args = parser.parse_args()

    call_csv_endpoint(
        api_base=args.api,
        input_csv=Path(args.input),
        output_csv=Path(args.output),
        book_limit=args.book_limit,
    )


if __name__ == "__main__":
    main()
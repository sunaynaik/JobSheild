"""Download the Employment Scam Aegean Dataset (EMSCAD / fake_job_postings.csv).

Tries multiple public mirrors and validates the CSV schema and size before saving.
"""

from __future__ import annotations

import pathlib
import sys
import urllib.error
import urllib.request

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TARGET_PATH = DATA_DIR / "fake_job_postings.csv"

EXPECTED_COLUMNS = {
    "job_id",
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "fraudulent",
}

MIRROR_URLS = [
    "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv",
    "https://raw.githubusercontent.com/FelixLuciano/Fake-JobPosting-Prediction/main/fake_job_postings.csv",
    "https://raw.githubusercontent.com/FelixLuciano/Fake-JobPosting-Prediction/master/fake_job_postings.csv",
    "https://raw.githubusercontent.com/Erfaniaa/fake-job-posting-detection/master/fake_job_postings.csv",
    "https://raw.githubusercontent.com/Eric-Miao/INFO251-Job_Scam_Detection/main/fake_job_postings.csv",
    "https://raw.githubusercontent.com/Eric-Miao/INFO251-Job_Scam_Detection/master/fake_job_postings.csv",
]


def validate_csv(path: pathlib.Path) -> tuple[bool, str]:
    """Validate that the CSV looks like the full EMSCAD dataset."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            header_line = f.readline().strip()
        header_cols = {col.strip().strip('"') for col in header_line.split(",")}
        missing = EXPECTED_COLUMNS - header_cols
        if missing:
            return False, f"Missing expected columns: {sorted(missing)}"

        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb < 10.0:
            return False, f"File too small ({size_mb:.2f} MB); expected ~45-55 MB"

        return True, f"Valid CSV ({size_mb:.2f} MB, {len(header_cols)} columns)"
    except OSError as exc:
        return False, f"Failed to read file: {exc}"


def download_dataset(force: bool = False) -> pathlib.Path:
    """Download fake_job_postings.csv to data/fake_job_postings.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if TARGET_PATH.exists() and not force:
        ok, msg = validate_csv(TARGET_PATH)
        if ok:
            print(f"Dataset already present at {TARGET_PATH}: {msg}")
            return TARGET_PATH
        print(f"Existing file invalid ({msg}); re-downloading...")

    tmp_path = TARGET_PATH.with_suffix(".csv.part")
    errors: list[str] = []

    for url in MIRROR_URLS:
        print(f"Trying mirror: {url}")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ML_CCA/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 200:
                    errors.append(f"{url} -> HTTP {resp.status}")
                    continue
                total = 0
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out.write(chunk)
                        total += len(chunk)
            ok, msg = validate_csv(tmp_path)
            if ok:
                tmp_path.replace(TARGET_PATH)
                print(f"Downloaded successfully to {TARGET_PATH}: {msg}")
                return TARGET_PATH
            errors.append(f"{url} -> validation failed: {msg}")
            tmp_path.unlink(missing_ok=True)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url} -> {exc}")
            tmp_path.unlink(missing_ok=True)

    summary = "\n  - ".join(errors)
    raise RuntimeError(
        "Could not download fake_job_postings.csv from any public mirror:\n"
        f"  - {summary}\n"
        "You can manually download fake_job_postings.csv from Kaggle "
        "(shivamb/real-or-fake-fake-jobposting-prediction) and place it at "
        f"{TARGET_PATH}."
    )


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    try:
        download_dataset(force=force_flag)
    except RuntimeError as err:
        print(err, file=sys.stderr)
        sys.exit(1)

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuda_linear_algebra_lab.linear_algebra import covariance_matrix, gauss_jordan_inverse, max_identity_error


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
DATA_PATH = ROOT / "data" / "raw" / "winequality-red.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "report_metrics.json"
DOCS_PATH = ROOT / "docs" / "index.html"


def download_dataset() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        try:
            urlretrieve(DATA_URL, DATA_PATH)
        except URLError:
            subprocess.run(["curl", "-L", "--fail", DATA_URL, "-o", str(DATA_PATH)], check=True)


def load_rows() -> list[list[float]]:
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        return [[float(value) for key, value in row.items() if key != "quality"] for row in reader]


def benchmark(rows: list[list[float]]) -> list[dict[str, float]]:
    results = []
    for size in [3, 5, 8, 11]:
        matrix = covariance_matrix(rows, size)
        start = time.perf_counter()
        inverse = gauss_jordan_inverse(matrix)
        elapsed_ms = (time.perf_counter() - start) * 1000
        results.append(
            {
                "matrix_size": size,
                "elapsed_ms": round(elapsed_ms, 4),
                "max_identity_error": f"{max_identity_error(matrix, inverse):.2e}",
            }
        )
    return results


def html_table(records: list[dict[str, object]]) -> str:
    keys = list(records[0])
    header = "".join(f"<th>{escape(key)}</th>" for key in keys)
    body = []
    for record in records:
        body.append("<tr>" + "".join(f"<td>{escape(str(record[key]))}</td>" for key in keys) + "</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(rows: list[list[float]]) -> None:
    results = benchmark(rows)
    metrics = {
        "dataset_url": DATA_URL,
        "rows": len(rows),
        "feature_count": len(rows[0]),
        "benchmarks": results,
        "cuda_status": "CPU report generated; CUDA benchmarking requires a CUDA-capable host.",
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CUDA Linear Algebra Lab</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; margin: 0; background: #f7f9fc; color: #172033; }}
    main {{ max-width: 960px; margin: 0 auto; padding: 48px 20px; }}
    h1 {{ font-size: 42px; margin-bottom: 8px; }}
    .lede {{ color: #405066; font-size: 18px; line-height: 1.55; }}
    table {{ width: 100%; border-collapse: collapse; background: white; margin-top: 22px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e6ebf2; text-align: left; }}
    th {{ background: #ecfeff; }}
    .note {{ background: white; border: 1px solid #dfe6ef; border-radius: 8px; padding: 18px; margin-top: 24px; }}
  </style>
</head>
<body>
<main>
  <h1>CUDA Linear Algebra Lab</h1>
  <p class="lede">A numerical-methods benchmark on UCI Wine Quality feature matrices. The CPU path is intentionally dependency-free so the math can be verified on any machine before moving to CUDA.</p>
  <h2>Gauss-Jordan Inversion Benchmarks</h2>
  {html_table(results)}
  <div class="note"><strong>CUDA extension path:</strong> port the pivoting and row-elimination loops in <code>kernels/gauss_jordan_notes.cu</code>, then compare GPU speedups against these CPU baselines.</div>
</main>
</body>
</html>
""",
        encoding="utf-8",
    )


def main() -> None:
    download_dataset()
    write_report(load_rows())
    print(f"Wrote {DOCS_PATH}")


if __name__ == "__main__":
    main()

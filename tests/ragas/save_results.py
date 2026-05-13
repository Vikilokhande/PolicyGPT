"""
save_results.py — Evaluation result persistence and terminal reporting.

After a Ragas evaluation run this module can:
    * Save metric results to a timestamped CSV file.
    * Save a self-contained HTML report.
    * Print a colour-coded summary table in the terminal where passing
      metrics are green and failing ones are red.

Usage from test code::

    from tests.ragas.save_results import save_eval_results, print_summary

    save_eval_results(result_dict, output_dir="tests/ragas/results")
    print_summary(result_dict, thresholds)
"""

from __future__ import annotations

import csv
import html as html_mod
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ANSI colour helpers
# ---------------------------------------------------------------------------
_GREEN = "\033[92m"
_RED = "\033[91m"
_YELLOW = "\033[93m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _color(text: str, code: str) -> str:
    """Wrap *text* in an ANSI escape sequence; degrades gracefully in CI."""
    # Honour NO_COLOR convention (https://no-color.org/)
    if os.getenv("NO_COLOR"):
        return text
    return f"{code}{text}{_RESET}"


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------

def _flatten(data: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Recursively flatten a nested dict into dot-separated keys."""
    items: list[tuple[str, Any]] = []
    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            items.extend(_flatten(value, new_key, sep).items())
        elif isinstance(value, list):
            items.append((new_key, "; ".join(str(v) for v in value)))
        else:
            items.append((new_key, value))
    return dict(items)


def save_to_csv(
    results: dict[str, Any] | list[dict[str, Any]],
    output_dir: str | Path = "tests/ragas/results",
) -> Path:
    """
    Persist *results* as a timestamped CSV file.

    Parameters
    ----------
    results : dict or list[dict]
        If a single dict, it is written as one row.  If a list, each element
        becomes one row.
    output_dir : str | Path
        Directory to write the CSV into (created if missing).

    Returns
    -------
    Path
        Absolute path to the written CSV file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out / f"ragas_eval_{timestamp}.csv"

    if isinstance(results, dict):
        rows = [_flatten(results)]
    else:
        rows = [_flatten(r) for r in results]

    if not rows:
        logger.warning("No results to save.")
        return csv_path

    fieldnames = list(rows[0].keys())
    # Merge fieldnames across all rows in case of heterogeneous keys.
    for row in rows[1:]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    logger.info("CSV saved to %s", csv_path)
    return csv_path


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def save_to_html(
    results: dict[str, Any] | list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
    output_dir: str | Path = "tests/ragas/results",
) -> Path:
    """
    Generate a self-contained HTML report with colour-coded metrics.

    Parameters
    ----------
    results : dict or list[dict]
        Evaluation results.
    thresholds : dict, optional
        Metric-name → minimum-pass-value.  Metrics below threshold are
        highlighted red; above are green.
    output_dir : str | Path
        Directory to write the HTML into.

    Returns
    -------
    Path
        Absolute path to the written HTML file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = out / f"ragas_eval_{timestamp}.html"
    thresholds = thresholds or {}

    flat = _flatten(results) if isinstance(results, dict) else {}

    rows_html = ""
    for key, value in (flat or {}).items():
        threshold = thresholds.get(key)
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = None

        if numeric is not None and threshold is not None:
            if numeric >= threshold:
                cell_style = "background:#1b4332;color:#95d5b2;"
                badge = "✓ PASS"
            else:
                cell_style = "background:#5c1010;color:#f4a0a0;"
                badge = "✗ FAIL"
        else:
            cell_style = ""
            badge = ""

        display_value = f"{numeric:.4f}" if numeric is not None else html_mod.escape(str(value))
        rows_html += (
            f"<tr>"
            f"<td>{html_mod.escape(key)}</td>"
            f'<td style="{cell_style}">{display_value}</td>'
            f"<td>{badge}</td>"
            f"</tr>\n"
        )

    html_content = f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>PolicyGPT Ragas Evaluation — {timestamp}</title>
<style>
    :root {{ --bg: #0d1117; --fg: #c9d1d9; --accent: #58a6ff; }}
    body {{ font-family: 'Inter', system-ui, sans-serif; background: var(--bg); color: var(--fg); padding: 2rem; }}
    h1 {{ color: var(--accent); }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 1.5rem; }}
    th, td {{ text-align: left; padding: .6rem 1rem; border-bottom: 1px solid #21262d; }}
    th {{ background: #161b22; color: #8b949e; text-transform: uppercase; font-size: .75rem; letter-spacing: .06em; }}
    tr:hover {{ background: #161b22; }}
    .meta {{ color: #8b949e; font-size: .85rem; margin-bottom: 1rem; }}
</style>
</head>
<body>
<h1>PolicyGPT — Ragas Evaluation Report</h1>
<p class="meta">Generated: {datetime.now().isoformat()}</p>
<table>
<thead><tr><th>Metric</th><th>Value</th><th>Status</th></tr></thead>
<tbody>
{rows_html}
</tbody>
</table>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")
    logger.info("HTML report saved to %s", html_path)
    return html_path


# ---------------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------------

def print_summary(
    results: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> None:
    """
    Print a colour-coded table of evaluation metrics to stdout.

    * **Green** → metric meets or exceeds its threshold.
    * **Red** → metric is below its threshold.
    * **Yellow** → no threshold defined for this metric.
    """
    thresholds = thresholds or {}
    flat = _flatten(results)

    print()
    print(_color("=" * 76, _BOLD))
    print(_color("  PolicyGPT — Ragas Evaluation Summary", _BOLD))
    print(_color("=" * 76, _BOLD))
    print(f"  {'Metric':<40} {'Value':>10}  {'Threshold':>10}  {'Status':<6}")
    print("-" * 76)

    for key, value in flat.items():
        try:
            numeric = float(value)
            display = f"{numeric:.4f}"
        except (TypeError, ValueError):
            display = str(value)[:10]
            numeric = None

        threshold = thresholds.get(key)

        if numeric is not None and threshold is not None:
            threshold_display = f"{threshold:.2f}"
            if numeric >= threshold:
                status = _color("PASS", _GREEN)
            else:
                status = _color("FAIL", _RED)
        else:
            threshold_display = "—"
            status = _color("—", _YELLOW)

        print(f"  {key:<40} {display:>10}  {threshold_display:>10}  {status}")

    print(_color("=" * 76, _BOLD))
    print()


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def save_eval_results(
    results: dict[str, Any] | list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
    output_dir: str | Path = "tests/ragas/results",
) -> tuple[Path, Path]:
    """
    Save results to both CSV and HTML, then print the terminal summary.

    Returns
    -------
    tuple[Path, Path]
        ``(csv_path, html_path)``
    """
    csv_path = save_to_csv(results, output_dir=output_dir)
    html_path = save_to_html(results, thresholds=thresholds, output_dir=output_dir)

    single = results if isinstance(results, dict) else (results[0] if results else {})
    print_summary(single, thresholds=thresholds)

    return csv_path, html_path

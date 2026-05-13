"""
Leave-Policy Pipeline Diagnostic  (v2 — SSE-aware)
=====================================================
Runs all 8 leave-policy Q&A pairs through:
  1. /ask   — consumes SSE stream, extracts final JSON payload
  2. /evaluate — full metric scoring (precision, recall, F1, faithfulness, …)

Findings (issues only, no fixes).
"""

import json
import os
import re
import sys
import time
import textwrap
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("POLICYGPT_API_URL", "http://localhost:8000")
USERNAME = os.getenv("RAGAS_EMPLOYEE_USERNAME", "test_employee")
PASSWORD = os.getenv("RAGAS_EMPLOYEE_PASSWORD", "employeepassword")

QA_PAIRS = [
    {
        "id": "Q1",
        "question": "What is the entitlement for casual and sick leave per year?",
        "ground_truth": "Employees are entitled to 12 days of casual and sick leave per year.",
        "key_facts": ["12", "casual", "sick"],
    },
    {
        "id": "Q2",
        "question": "How many privilege leave days are allowed per year?",
        "ground_truth": "Employees are entitled to 22 days of privilege leave per year.",
        "key_facts": ["22", "privilege"],
    },
    {
        "id": "Q3",
        "question": "What happens to unused casual or sick leave?",
        "ground_truth": "Unused casual or sick leave lapses at the end of the year.",
        "key_facts": ["lapses", "year", "unused"],
    },
    {
        "id": "Q4",
        "question": "What is the maximum number of privilege leave days that can be carried forward?",
        "ground_truth": "A maximum of 90 days of privilege leave can be carried forward.",
        "key_facts": ["90", "carried forward", "privilege"],
    },
    {
        "id": "Q5",
        "question": "What must employees do before taking leave?",
        "ground_truth": "Employees must obtain prior approval through the leave application system.",
        "key_facts": ["prior approval", "application"],
    },
    {
        "id": "Q6",
        "question": "What happens when all leave balances are exhausted?",
        "ground_truth": "Employees can apply for leave without pay with prior consent from HR.",
        "key_facts": ["without pay", "HR", "consent"],
    },
    {
        "id": "Q7",
        "question": "What type of leave is used when an employee is unwell?",
        "ground_truth": "Sick leave is used when an employee is unwell.",
        "key_facts": ["sick leave", "unwell"],
    },
    {
        "id": "Q8",
        "question": "What type of leave is used for unplanned personal commitments?",
        "ground_truth": "Casual leave is used for unplanned personal commitments.",
        "key_facts": ["casual leave", "unplanned"],
    },
]

SEP  = "=" * 80
SEP2 = "-" * 80

RED    = "\033[91m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def tag(c, l, t): return f"{c}{BOLD}[{l}]{RESET} {t}"
def ok(t):   return tag(GREEN,  "OK",   t)
def warn(t): return tag(YELLOW, "WARN", t)
def err(t):  return tag(RED,    "FAIL", t)
def info(t): return tag(CYAN,   "INFO", t)


# ── Auth ──────────────────────────────────────────────────────────────────────
def get_token():
    print(info(f"Logging in as '{USERNAME}' -> {BASE_URL}/auth/login"))
    r = requests.post(
        f"{BASE_URL}/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
        timeout=20,
    )
    if r.status_code != 200:
        print(err(f"Login failed [{r.status_code}]: {r.text[:300]}"))
        sys.exit(1)
    token = r.json().get("token")
    if not token:
        print(err("Login response missing 'token'."))
        sys.exit(1)
    print(ok("Authenticated.\n"))
    return token


# ── SSE /ask consumer ─────────────────────────────────────────────────────────
def call_ask_sse(token: str, question: str) -> dict:
    """
    Streams the /ask SSE endpoint.
    Returns a dict with keys:
        answer      – extracted answer text
        chunks      – list[str] (may be empty; /ask doesn't return chunks directly)
        sources     – list
        http_status – int
        error       – str | None
        elapsed_s   – float
        raw_events  – list[dict]  (all parsed SSE events)
    """
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    result = {
        "answer": "",
        "chunks": [],
        "sources": [],
        "http_status": 0,
        "error": None,
        "elapsed_s": 0.0,
        "raw_events": [],
    }
    try:
        with requests.post(
            f"{BASE_URL}/ask",
            json={"question": question, "scope": "all"},
            headers=headers,
            stream=True,
            timeout=90,
        ) as resp:
            result["http_status"] = resp.status_code
            if resp.status_code != 200:
                result["error"] = f"HTTP {resp.status_code}: {resp.text[:300]}"
                result["elapsed_s"] = round(time.perf_counter() - t0, 3)
                return result

            event_type = ""
            data_lines = []
            for raw_line in resp.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if line.startswith("event:"):
                    event_type = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:"):].strip())
                elif line == "":
                    # dispatch event
                    raw_data = " ".join(data_lines).strip()
                    data_lines = []
                    if not raw_data:
                        event_type = ""
                        continue
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        parsed = {"_raw": raw_data}
                    parsed["_event_type"] = event_type
                    result["raw_events"].append(parsed)
                    event_type = ""

                    # Extract answer from "complete" event
                    if parsed.get("_event_type") == "complete" or parsed.get("type") == "complete":
                        payload = parsed.get("payload") or parsed
                        answer_candidate = (
                            payload.get("answer")
                            or payload.get("text")
                            or ""
                        )
                        if answer_candidate:
                            result["answer"] = str(answer_candidate).strip()
                        result["sources"] = list(payload.get("sources") or [])

                    # Accumulate token events
                    elif parsed.get("_event_type") == "token" or parsed.get("type") == "token":
                        result["answer"] += str(parsed.get("token") or parsed.get("text") or "")

    except requests.exceptions.ReadTimeout:
        result["error"] = "/ask read timeout (>90s)"
    except Exception as exc:
        result["error"] = f"/ask exception: {exc}"

    result["elapsed_s"] = round(time.perf_counter() - t0, 3)

    # Clean up accumulated answer
    result["answer"] = result["answer"].strip()
    return result


# ── /evaluate ─────────────────────────────────────────────────────────────────
def call_evaluate(token: str, question: str, ground_truth: str) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "question": question,
        "ground_truth": ground_truth,
        "scope": "all",
        "retrieved_chunks": [],
        "generated_answer": "",
    }
    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{BASE_URL}/evaluate",
            json=payload,
            headers=headers,
            timeout=120,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        return {"response": r, "elapsed_s": elapsed, "error": None}
    except requests.exceptions.ReadTimeout:
        return {"response": None, "elapsed_s": round(time.perf_counter() - t0, 3), "error": "/evaluate timeout"}
    except Exception as exc:
        return {"response": None, "elapsed_s": round(time.perf_counter() - t0, 3), "error": str(exc)}


# ── Key-fact consistency check ────────────────────────────────────────────────
def check_key_facts(answer: str, key_facts: list[str]) -> list[str]:
    """Return which key facts are MISSING from the answer."""
    al = answer.lower()
    missing = [fact for fact in key_facts if fact.lower() not in al]
    return missing


# ── Metric validation ─────────────────────────────────────────────────────────
EXPECTED_METRICS = {"precision", "recall", "f1", "faithfulness", "answer_relevance", "context_recall"}

def validate_metrics(metrics: dict) -> list[str]:
    issues = []
    for key in EXPECTED_METRICS:
        if key not in metrics:
            issues.append(f"Metric '{key}' MISSING from evaluate response")
            continue
        val = metrics[key]
        if val is None:
            issues.append(f"Metric '{key}' is None")
        elif not isinstance(val, (int, float)):
            issues.append(f"Metric '{key}' non-numeric: {val!r}")
        elif not (0.0 <= float(val) <= 1.0):
            issues.append(f"Metric '{key}' out-of-range [{val}]")
    return issues


def metric_bar(val):
    if not isinstance(val, float): return "  N/A  "
    filled = int(val * 20)
    return "[" + "█" * filled + "░" * (20 - filled) + f"] {val:.3f}"


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(SEP)
    print(f"{BOLD}  PolicyGPT Leave-Policy Pipeline Diagnostic (v2){RESET}")
    print(f"  Target : {BASE_URL}")
    print(f"  Questions: {len(QA_PAIRS)}")
    print(SEP + "\n")

    token = get_token()
    all_issues = []
    summary_rows = []

    for qa in QA_PAIRS:
        qid, question, gt, key_facts = qa["id"], qa["question"], qa["ground_truth"], qa["key_facts"]
        print(f"\n{SEP}")
        print(f"{BOLD}{CYAN}  {qid}: {question}{RESET}")
        print(f"  GT : {gt}")
        print(SEP)

        q_issues = []

        # ── Step 1: /ask (SSE) ────────────────────────────────────────────────
        print(f"\n{BOLD}Step 1 — /ask (SSE streaming){RESET}")
        ask = call_ask_sse(token, question)

        if ask["error"]:
            print(err(f"/ask error: {ask['error']}"))
            q_issues.append(f"/ask FAILED: {ask['error']}")
            ask_answer = ""
            ask_chunks = 0
        elif ask["http_status"] != 200:
            print(err(f"/ask HTTP {ask['http_status']}"))
            q_issues.append(f"/ask HTTP {ask['http_status']}")
            ask_answer = ""
            ask_chunks = 0
        else:
            ask_answer = ask["answer"]
            ask_chunks = len(ask["chunks"])
            ev_count   = len(ask["raw_events"])
            print(f"  elapsed    : {ask['elapsed_s']}s")
            print(f"  SSE events : {ev_count}")
            print(f"  Answer     : {textwrap.shorten(ask_answer or '(empty)', 220)}")

            if not ask_answer:
                q_issues.append("/ask: empty answer (no 'complete' event or empty token stream)")
            else:
                missing = check_key_facts(ask_answer, key_facts)
                if missing:
                    q_issues.append(f"/ask: answer missing key facts {missing} — possible retrieval miss or hallucination")

            if ev_count == 0:
                q_issues.append("/ask: zero SSE events received — stream may have silently failed")

        # ── Step 2: /evaluate (metrics) ───────────────────────────────────────
        print(f"\n{BOLD}Step 2 — /evaluate (metric scoring){RESET}")
        ev_call = call_evaluate(token, question, gt)

        metrics = {}
        ev_answer = ""
        ev_chunks = 0

        if ev_call["error"]:
            print(err(f"/evaluate error: {ev_call['error']}"))
            q_issues.append(f"/evaluate FAILED: {ev_call['error']}")

        elif ev_call["response"] is None:
            q_issues.append("/evaluate: no response object")

        elif ev_call["response"].status_code == 422:
            detail = ""
            try: detail = ev_call["response"].json().get("detail", "")
            except: pass
            print(err(f"/evaluate 422 — retrieval returned 0 chunks: {detail}"))
            q_issues.append(f"/evaluate 422 (0 chunks retrieved): {detail}")

        elif ev_call["response"].status_code != 200:
            sc = ev_call["response"].status_code
            print(err(f"/evaluate HTTP {sc}: {ev_call['response'].text[:300]}"))
            q_issues.append(f"/evaluate HTTP {sc}")

        else:
            ev_data    = ev_call["response"].json()
            ev_answer  = str(ev_data.get("generated_answer") or "").strip()
            ev_chunks  = len(ev_data.get("retrieved_chunks") or [])
            metrics    = {k: v for k, v in ev_data.items()
                          if k not in ("generated_answer", "retrieved_chunks", "sources")}

            print(f"  elapsed        : {ev_call['elapsed_s']}s")
            print(f"  Generated Ans  : {textwrap.shorten(ev_answer or '(empty)', 220)}")
            print(f"  Retrieved chunks: {ev_chunks}")
            print(f"  Metrics:")
            for k, v in metrics.items():
                print(f"    {k:30s}: {metric_bar(v) if isinstance(v, float) else v}")

            # ── Metric validation
            metric_issues = validate_metrics(metrics)
            q_issues.extend(metric_issues)

            # ── Answer consistency
            if not ev_answer:
                q_issues.append("/evaluate: empty generated_answer")
            else:
                missing = check_key_facts(ev_answer, key_facts)
                if missing:
                    q_issues.append(f"/evaluate: answer missing key facts {missing}")

            if ev_chunks == 0:
                q_issues.append("/evaluate: 0 retrieved_chunks — retrieval may have failed silently")

            # ── Metric thresholds
            f1 = metrics.get("f1")
            if isinstance(f1, float) and f1 < 0.3:
                q_issues.append(f"F1={f1:.3f} critically low — answer content mismatch with ground-truth")

            faith = metrics.get("faithfulness")
            if isinstance(faith, float) and faith < 0.5:
                q_issues.append(f"faithfulness={faith:.3f} low — potential hallucination")

            ctx_recall = metrics.get("context_recall")
            if isinstance(ctx_recall, float) and ctx_recall < 0.5:
                q_issues.append(f"context_recall={ctx_recall:.3f} low — retrieval not finding relevant chunks")

            ans_rel = metrics.get("answer_relevance")
            if isinstance(ans_rel, float) and ans_rel < 0.5:
                q_issues.append(f"answer_relevance={ans_rel:.3f} low — answer may be off-topic")

            precision = metrics.get("precision")
            recall    = metrics.get("recall")
            if isinstance(precision, float) and isinstance(recall, float):
                if precision < 0.3 and recall < 0.3:
                    q_issues.append(f"Both precision={precision:.3f} and recall={recall:.3f} low — severe retrieval/generation failure")

            # ── Metric consistency check: F1 vs precision/recall
            if isinstance(f1, float) and isinstance(precision, float) and isinstance(recall, float):
                denom = precision + recall
                if denom > 0:
                    expected_f1 = 2 * precision * recall / denom
                    if abs(expected_f1 - f1) > 0.05:
                        q_issues.append(
                            f"METRIC INCONSISTENCY: F1={f1:.3f} ≠ computed 2·P·R/(P+R)={expected_f1:.3f} "
                            f"(P={precision:.3f}, R={recall:.3f}) — scoring formula bug"
                        )

        # ── Print issues for this Q ───────────────────────────────────────────
        if q_issues:
            print(f"\n  {BOLD}Issues detected:{RESET}")
            for i, iss in enumerate(q_issues, 1):
                print(f"  {i:2}. {warn(iss)}")
        else:
            print(f"\n  {ok('No issues detected')}")

        all_issues.append({"id": qid, "question": question, "issues": q_issues})
        summary_rows.append({
            "id": qid,
            "pass": len(q_issues) == 0,
            "issues": len(q_issues),
            "ask_ok": not bool(ask.get("error")) and ask.get("http_status") == 200,
            "ev_chunks": ev_chunks,
            "f1":    metrics.get("f1"),
            "faith": metrics.get("faithfulness"),
            "ctx":   metrics.get("context_recall"),
            "ans_r": metrics.get("answer_relevance"),
        })

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n\n{SEP}")
    print(f"{BOLD}  SUMMARY TABLE{RESET}")
    print(SEP)
    hdr = f"{'ID':<6} {'ASK':>5} {'Chunks':>6}  {'F1':>6}  {'Faith':>6}  {'CtxRcl':>7}  {'AnsRel':>7}  {'Issues':>7}"
    print(hdr)
    print(SEP2)
    for row in summary_rows:
        ask_s  = ok("OK") if row["ask_ok"] else err("FAIL")
        f1s    = f"{row['f1']:.3f}"    if isinstance(row["f1"],    float) else "  N/A"
        faiths = f"{row['faith']:.3f}" if isinstance(row["faith"], float) else "  N/A"
        ctxs   = f"{row['ctx']:.3f}"   if isinstance(row["ctx"],   float) else "  N/A"
        ansrs  = f"{row['ans_r']:.3f}" if isinstance(row["ans_r"], float) else "  N/A"
        iss    = str(row["issues"])
        pass_s = ok("PASS") if row["pass"] else err(f"{iss} issue(s)")
        print(f"{row['id']:<6} {ask_s:<20} {row['ev_chunks']:>6}  {f1s:>6}  {faiths:>6}  {ctxs:>7}  {ansrs:>7}  {pass_s}")

    # ── Issue catalogue ───────────────────────────────────────────────────────
    print(f"\n\n{SEP}")
    print(f"{BOLD}  ISSUE CATALOGUE (find-only, no fixes){RESET}")
    print(SEP)
    total_issues = 0
    for entry in all_issues:
        if not entry["issues"]:
            continue
        print(f"\n{BOLD}{entry['id']}: {entry['question']}{RESET}")
        for i, iss in enumerate(entry["issues"], 1):
            print(f"  {i:2}. {warn(iss)}")
            total_issues += 1

    if total_issues == 0:
        print(ok("No issues detected across all 8 questions."))
    else:
        print(f"\n  {BOLD}Total issues found: {total_issues}{RESET}")

    # ── JSON output ───────────────────────────────────────────────────────────
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leave_diagnosis_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_rows, "issues": all_issues}, f, indent=2, default=str)
    print(f"\n{info(f'Report saved: {out_path}')}")
    print(SEP + "\n")


if __name__ == "__main__":
    main()

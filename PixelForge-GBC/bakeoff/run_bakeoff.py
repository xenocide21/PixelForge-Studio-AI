"""Stage 0 bake-off: ask local models to solve the eval tasks through LM Studio.

Each task gets one first attempt plus up to N-1 repair attempts, where the model sees the
build log or failed checks. Results go to <out>/<model>/results.jsonl and a summary table.

    python -m bakeoff.run_bakeoff --model qwen3.5-9b --tasks tasks
    python -m bakeoff.run_bakeoff --model qwen3.5-9b qwen3.5-4b --context bakeoff/reference_card.md
    python -m bakeoff.run_bakeoff --mock --tasks tasks        # pipeline self-test, no model needed

Settings used for the 2026-12-11 baseline: load at 16K context, --max-tokens 4000,
--reasoning-effort none for "thinking off", --resume to survive interruptions.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness import knowledge  # noqa: E402
from harness.autofix import fix_files  # noqa: E402
from harness.evaluate import Task, evaluate_files, load_tasks, read_solution_dir  # noqa: E402

TEMPLATES = ROOT / "templates"

SYSTEM_PROMPT = """You are an expert Game Boy Color developer. You write code for GBDK-2020 (C) \
and RGBDS (SM83 assembly) that runs correctly on real CGB hardware, not only in emulators.
Respect hardware limits: VRAM is only safe to access outside LCD mode 3, there are 40 sprites \
with at most 10 per scanline, CGB has 8 background and 8 sprite palettes of 4 RGB555 colours.

Answer with every requested file in full. For each file, write its file name on its own line \
as `File: <name>`, followed by one fenced code block with the complete contents. \
Do not omit code or use placeholders."""

FILE_LINE = re.compile(r"(?:^|\n)\s*(?:#+\s*)?(?:\*\*)?(?:File|FILE|file)\s*:\s*`?([\w./-]+)`?(?:\*\*)?\s*\n+```[^\n]*\n(.*?)```", re.S)
FENCE = re.compile(r"```([^\n]*)\n(.*?)```", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)
HARNESS_ERRORS = ("WinError", "is not recognized", "Permission denied", "TimeoutExpired", "Traceback")


def extract_files(text: str, wanted: list[str]) -> dict[str, str]:
    text = THINK.sub("", text)
    files = {Path(n).name: body for n, body in FILE_LINE.findall(text)}
    if not files:  # fall back to filenames in the fence info string, then to position
        blocks = FENCE.findall(text)
        for info, body in blocks:
            for w in wanted:
                if w in info:
                    files[w] = body
        if not files and len(wanted) == len(blocks):
            files = {w: body for w, (_info, body) in zip(wanted, blocks)}
    return {k: v for k, v in files.items() if k in wanted}


def chat(base_url: str, model: str, messages: list[dict], temperature: float, max_tokens: int, timeout: int,
         reasoning_effort: str | None = None) -> dict:
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": False}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    data["_seconds"] = time.time() - t0
    return data


def task_prompt(task: Task, context: str, args=None) -> str:
    parts = []
    if context:
        parts.append("Reference notes:\n" + context.strip())
    if args is not None and args.retrieve:
        parts.append("Reference from the installed toolchain:\n" + knowledge.context_for(task.prompt, task.language, args.retrieve))
    parts.append(task.prompt)
    if args is not None and args.template:
        ext = "c" if task.language == "c" else "asm"
        tpl = (TEMPLATES / ext / f"main.{ext}").read_text(encoding="utf-8")
        parts.append(f"Start from this template, which already builds. Keep its includes and structure:\n```{ext}\n{tpl}```")
    for name, body in task.starter.items():
        parts.append(f"Existing file {name}:\n```\n{body}\n```")
    parts.append("Files to write: " + ", ".join(task.files))
    return "\n\n".join(parts)


def failure_class(passed: bool, missing: list[str], result, finish_reason: str | None,
                  completion_tokens: int | None, max_tokens: int) -> str | None:
    """format, build, checks, truncated or harness; None when the attempt passed."""
    if passed:
        return None
    if finish_reason == "length" or (completion_tokens or 0) >= max_tokens - 20:
        return "truncated"
    if missing:
        return "format"
    if not result.built:
        return "harness" if any(k in result.feedback() for k in HARNESS_ERRORS) else "build"
    return "checks"


def run_task(task: Task, args, model: str, context: str) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task_prompt(task, context, args)}]
    attempts = []
    for attempt in range(1, args.attempts + 1):
        if args.mock:
            reply, usage, secs, finish = "", {}, 0.0, None
            files = read_solution_dir(task.reference_dir)
        else:
            try:
                data = chat(args.base_url, model, messages, args.temperature, args.max_tokens, args.timeout,
                            args.reasoning_effort)
            except Exception as e:
                attempts.append({"attempt": attempt, "error": f"request failed: {e}", "failure_class": "harness"})
                break
            reply = data["choices"][0]["message"].get("content") or ""
            finish = data["choices"][0].get("finish_reason")
            usage, secs = data.get("usage", {}), data["_seconds"]
            files = extract_files(reply, task.files)
        missing = [f for f in task.files if f not in files]
        fixes: list[str] = []
        if args.autofix and not missing:
            files, fixes = fix_files(files)
        if missing:
            feedback = f"Your answer did not contain these files in the required format: {', '.join(missing)}."
            result = None
        else:
            result = evaluate_files(task, files)
            feedback = result.feedback()
            if args.hints and not result.built:
                hints = knowledge.repair_hints(result.build_log, task.language, files)
                if hints:
                    feedback += "\n\nHints:\n" + hints
        passed = bool(result and result.passed)
        attempts.append({
            "attempt": attempt, "passed": passed,
            "checks": f"{result.checks_passed}/{result.checks_total}" if result else "0/0",
            "built": bool(result and result.built), "seconds": round(secs, 2),
            "completion_tokens": usage.get("completion_tokens"),
            "tok_per_s": round(usage["completion_tokens"] / secs, 1) if usage.get("completion_tokens") and secs else None,
            "finish_reason": finish, "autofixes": fixes,
            "failure_class": failure_class(passed, missing, result, finish, usage.get("completion_tokens"), args.max_tokens),
            "feedback": feedback, "reply": reply if args.save_replies else None,
        })
        if passed:
            break
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "The harness reported:\n" + feedback +
                      "\n\nFix the problem and answer again with every file in full."}]
    first = attempts[0] if attempts else {}
    return {
        "task": task.id, "category": task.category, "language": task.language, "difficulty": task.difficulty,
        "pass_first": bool(first.get("passed")), "pass_any": any(a.get("passed") for a in attempts),
        "built_first": bool(first.get("built")), "attempts_used": len(attempts), "attempts": attempts,
    }


def summarize(model: str, rows: list[dict], settings: dict | None = None) -> str:
    n = len(rows)
    tps = [a["tok_per_s"] for r in rows for a in r["attempts"] if a.get("tok_per_s")]
    classes: dict[str, int] = {}
    for r in rows:
        for a in r["attempts"]:
            if a.get("failure_class"):
                classes[a["failure_class"]] = classes.get(a["failure_class"], 0) + 1
    lines = [f"## {model}", ""]
    lines += [f"- {k}: {v}" for k, v in (settings or {}).items()]
    lines += [f"- Tasks: {n}",
              f"- Built on first try: {sum(r['built_first'] for r in rows)}/{n}",
              f"- Passed on first try (pass@1): {sum(r['pass_first'] for r in rows)}/{n}",
              f"- Passed within repair budget: {sum(r['pass_any'] for r in rows)}/{n}",
              f"- Median generation speed: {sorted(tps)[len(tps) // 2] if tps else 'n/a'} tok/s",
              f"- Attempts changed by autofix: {sum(1 for r in rows for a in r['attempts'] if a.get('autofixes'))}",
              "- Failed attempts by class: " + (", ".join(f"{k} {v}" for k, v in sorted(classes.items())) or "none"), "",
              "| Task | Category | Lang | First try | Within budget | Attempts |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['category']} | {r['language']} | {'pass' if r['pass_first'] else 'fail'} "
                     f"| {'pass' if r['pass_any'] else 'fail'} | {r['attempts_used']} |")
    return "\n".join(lines) + "\n"


def load_existing(results_path: Path) -> list[dict]:
    """Keep complete rows from an interrupted run; drop a truncated last line."""
    rows = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    results_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="*", default=[], help="LM Studio model identifiers, run one after another")
    ap.add_argument("--tasks", type=Path, default=ROOT / "tasks")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--attempts", type=int, default=3, help="first try plus repairs")
    ap.add_argument("--context", type=Path, help="reference notes prepended to each task (a stand-in for RAG)")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--save-replies", action="store_true")
    ap.add_argument("--context-length", type=int,
                    help="context length the model was loaded with in LM Studio; recorded in summary.md only")
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already in results.jsonl, run only the missing tasks, then rebuild summary.md")
    ap.add_argument("--reasoning-effort", help='sent as reasoning_effort; "none" turns Qwen3.5 thinking off in LM Studio')
    ap.add_argument("--template", action="store_true", help="give the model a starter template that builds")
    ap.add_argument("--retrieve", type=int, default=0, metavar="K",
                    help="add K relevant declarations retrieved from the installed GBDK headers / hardware.inc")
    ap.add_argument("--hints", action="store_true", help="add repair hints with real names after a failed build")
    ap.add_argument("--autofix", action="store_true", help="correct known header and type slips before building")
    ap.add_argument("--stage1", action="store_true", help="shorthand for --template --retrieve 30 --hints --autofix")
    ap.add_argument("--mock", action="store_true", help="answer with reference solutions to test the pipeline")
    args = ap.parse_args(argv)

    if args.stage1:
        args.template, args.hints, args.autofix = True, True, True
        args.retrieve = args.retrieve or 30
    models = ["mock-reference"] if args.mock else args.model
    if not models:
        ap.error("give --model or --mock")
    context = args.context.read_text(encoding="utf-8") if args.context else ""
    tasks = load_tasks(args.tasks, args.only)
    tag = "rag" if context else "plain"
    if args.reasoning_effort:
        tag += f"_reason-{args.reasoning_effort}"
    if args.stage1:
        tag += "_stage1"
    else:
        tag += "".join(s for s, on in (("_tpl", args.template), (f"_ret{args.retrieve}", args.retrieve),
                                        ("_hints", args.hints), ("_fix", args.autofix)) if on)
    for model in models:
        out = args.out / f"{model.replace('/', '_')}__{tag}"
        out.mkdir(parents=True, exist_ok=True)
        results_path = out / "results.jsonl"
        rows = load_existing(results_path) if args.resume and results_path.exists() else []
        done = {r["task"] for r in rows}
        if done:
            print(f"{model}: resuming, {len(done)} task(s) already recorded", flush=True)
        with results_path.open("a" if args.resume else "w", encoding="utf-8") as f:
            for t in tasks:
                if t.id in done:
                    continue
                row = run_task(t, args, model, context)
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{model:<24} {t.id:<24} first={'pass' if row['pass_first'] else 'fail'} "
                      f"budget={'pass' if row['pass_any'] else 'fail'} attempts={row['attempts_used']}", flush=True)
        order = {t.id: i for i, t in enumerate(tasks)}
        rows = sorted((r for r in rows if r["task"] in order), key=lambda r: order[r["task"]])
        settings = {"Context length (as loaded)": args.context_length or "not given",
                    "Max tokens per reply": args.max_tokens,
                    "Reasoning effort": args.reasoning_effort or "model default",
                    "Attempts": args.attempts, "Temperature": args.temperature,
                    "Template / retrieve / hints / autofix": f"{args.template} / {args.retrieve} / {args.hints} / {args.autofix}"}
        summary = summarize(f"{model} ({tag})", rows, settings)
        (out / "summary.md").write_text(summary, encoding="utf-8")
        print("\n" + summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())

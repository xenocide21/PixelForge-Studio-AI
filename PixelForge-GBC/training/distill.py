"""Verified distillation: a local teacher model solves generated tasks, the harness keeps only what passes.

    python -m training.distill --teacher qwen3.8-27b --tasks training/work/generated \\
        --base-url http://localhost:1234/v1 --samples 2 --attempts 3

The teacher runs on any OpenAI-compatible server (LM Studio, llama-server) on the training box.
For every task we keep:
  * "solve"  examples: prompt -> the teacher's passing answer
  * "repair" examples: prompt + a failed answer + harness feedback -> the passing fix
Failed tasks are recorded too (passed=false) so you can see which families the teacher can't do.
Output: one JSON line per (task, sample) in <out>/<teacher>.jsonl. Re-running skips finished rows.

Eval tasks (tasks/, heldout/) are refused as input; see guard.py.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

from bakeoff.run_bakeoff import SYSTEM_PROMPT, THINK, chat, extract_files
from harness import knowledge
from harness.evaluate import Task, evaluate_files, load_tasks

from .guard import refuse_eval_dir

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATES = ROOT / "templates"
REASONING = re.compile(r"<think>.*", re.S)  # an unterminated think block (truncated reply)


def clean_reply(text: str) -> str:
    """Drop the teacher's reasoning; the student learns the answer only."""
    return REASONING.sub("", THINK.sub("", text)).strip()


def build_prompt(task: Task, rng: random.Random, retrieve_frac: float, template_frac: float) -> str:
    """Same shape as bakeoff.task_prompt, with the Stage 1 aids switched on at random,
    so the student sees both bare prompts and prompts with retrieved references."""
    parts = []
    if rng.random() < retrieve_frac:
        parts.append("Reference from the installed toolchain:\n" + knowledge.context_for(task.prompt, task.language, 30))
    parts.append(task.prompt)
    if rng.random() < template_frac:
        ext = "c" if task.language == "c" else "asm"
        tpl = (TEMPLATES / ext / f"main.{ext}").read_text(encoding="utf-8")
        parts.append(f"Start from this template, which already builds. Keep its includes and structure:\n```{ext}\n{tpl}```")
    for name, body in task.starter.items():
        parts.append(f"Existing file {name}:\n```\n{body}\n```")
    parts.append("Files to write: " + ", ".join(task.files))
    return "\n\n".join(parts)


def format_answer(files: dict[str, str], language: str) -> str:
    fence = "c" if language == "c" else "asm"
    return "\n\n".join(f"File: {name}\n```{fence}\n{body.rstrip()}\n```" for name, body in files.items())


def solve(task: Task, args, rng: random.Random) -> dict:
    user = build_prompt(task, rng, args.retrieve_frac, args.template_frac)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    attempts, failed_turn = [], None
    for attempt in range(1, args.attempts + 1):
        try:
            data = chat(args.base_url, args.teacher, messages, args.temperature, args.max_tokens, args.timeout,
                        args.reasoning_effort)
        except Exception as e:
            return {"error": f"request failed: {e}", "attempts": attempts}
        raw = data["choices"][0]["message"].get("content") or ""
        reply = clean_reply(raw)
        files = extract_files(reply, task.files)
        missing = [f for f in task.files if f not in files]
        if missing:
            feedback, result = f"Your answer did not contain these files in the required format: {', '.join(missing)}.", None
        else:
            result = evaluate_files(task, files)
            feedback = result.feedback()
            if not result.built:
                hints = knowledge.repair_hints(result.build_log, task.language, files)
                if hints:
                    feedback += "\n\nHints:\n" + hints
        passed = bool(result and result.passed)
        attempts.append({"attempt": attempt, "passed": passed, "built": bool(result and result.built),
                         "checks": f"{result.checks_passed}/{result.checks_total}" if result else "0/0",
                         "seconds": round(data["_seconds"], 1),
                         "completion_tokens": data.get("usage", {}).get("completion_tokens")})
        if passed:
            # Normalise the answer to exactly the files, in the house format.
            answer = format_answer({f: files[f] for f in task.files}, task.language)
            out = {"passed": True, "attempts": attempts, "solve": [*messages[:2], {"role": "assistant", "content": answer}]}
            if failed_turn:
                out["repair"] = [*messages[:2], *failed_turn, {"role": "assistant", "content": answer}]
            return out
        repair_msg = {"role": "user", "content": "The harness reported:\n" + feedback +
                      "\n\nFix the problem and answer again with every file in full."}
        if reply and failed_turn is None and not missing:  # keep the first real failed attempt for a repair example
            failed_turn = [{"role": "assistant", "content": reply}, repair_msg]
        messages += [{"role": "assistant", "content": reply}, repair_msg]
    return {"passed": False, "attempts": attempts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="model identifier on the teacher server")
    ap.add_argument("--tasks", type=Path, default=HERE / "work" / "generated")
    ap.add_argument("--out", type=Path, default=HERE / "work" / "distill")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--samples", type=int, default=1, help="independent solutions per task (diversity)")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--reasoning-effort", help='e.g. "none" to turn Qwen thinking off on the teacher')
    ap.add_argument("--retrieve-frac", type=float, default=0.5, help="share of prompts with retrieved headers")
    ap.add_argument("--template-frac", type=float, default=0.25, help="share of prompts with the starter template")
    ap.add_argument("--only-family", nargs="*")
    ap.add_argument("--limit", type=int, help="stop after N tasks (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    refuse_eval_dir(args.tasks)
    tasks = load_tasks(args.tasks)
    if args.only_family:
        tasks = [t for t in tasks if any(t.id.startswith(f"gen_{f}_") for f in args.only_family)]
    if args.limit:
        tasks = tasks[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.teacher)}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a crash or restart
            if "error" not in row:
                done.add((row["task"], row["sample"]))

    todo = [(t, s) for t in tasks for s in range(args.samples) if (t.id, s) not in done]
    print(f"{len(tasks)} tasks x {args.samples} samples, {len(done)} done, {len(todo)} to go -> {out_path}")
    passed = 0
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for n, (task, sample) in enumerate(todo, 1):
            rng = random.Random(f"{args.seed}:{task.id}:{sample}")
            row = {"task": task.id, "sample": sample, "teacher": args.teacher, "language": task.language,
                   "category": task.category, **solve(task, args, rng)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            passed += bool(row.get("passed"))
            if "error" in row:
                print(f"  {task.id}: {row['error']}", file=sys.stderr)
            rate = (time.time() - t0) / n
            print(f"[{n}/{len(todo)}] {task.id} s{sample}: {'PASS' if row.get('passed') else 'fail'}  "
                  f"({passed}/{n} passed, ~{rate * (len(todo) - n) / 60:.0f} min left)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

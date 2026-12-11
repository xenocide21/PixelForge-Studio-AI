"""Turn distillation output (and optionally the generator's reference solutions) into train/val JSONL.

    python -m training.build_dataset --distill training/work/distill/*.jsonl \\
        --gold training/work/generated --out training/work/dataset

Every example is a chat: {"messages": [system, user, (assistant, user)*, assistant], "meta": {...}}.
Only the final assistant turn is trained on (train_qlora.py masks the rest).

Safety rails, in order:
  1. Any example whose task id is an eval task id (tasks/ or heldout/) is dropped.
  2. Any example whose prompt or final code is too close to an eval task is dropped (guard.py).
  3. Exact duplicates are dropped.
Validation is split by task, so a task's samples never straddle train and val.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from bakeoff.run_bakeoff import SYSTEM_PROMPT
from harness.evaluate import load_tasks

from .distill import build_prompt, format_answer
from .guard import Decontaminator, refuse_eval_dir

HERE = Path(__file__).resolve().parent


def family_of(task_id: str) -> str:
    return task_id.removeprefix("gen_").rsplit("_", 1)[0]


def last_user(messages: list[dict]) -> str:
    return next(m["content"] for m in messages if m["role"] == "user")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distill", type=Path, nargs="*", default=[])
    ap.add_argument("--gold", type=Path, help="generated task folder: also train on its reference solutions")
    ap.add_argument("--gold-max", type=int, default=0, help="cap gold examples per family (0 = no cap)")
    ap.add_argument("--repair", action="store_true", default=True)
    ap.add_argument("--no-repair", dest="repair", action="store_false")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=HERE / "work" / "dataset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    guard = Decontaminator()
    eval_ids = guard.ids
    examples: list[dict] = []
    for path in args.distill:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not row.get("passed"):
                continue
            meta = {"task": row["task"], "family": family_of(row["task"]), "source": f"teacher:{row['teacher']}",
                    "language": row.get("language")}
            examples.append({"messages": row["solve"], "meta": {**meta, "kind": "solve"}})
            if args.repair and row.get("repair"):
                examples.append({"messages": row["repair"], "meta": {**meta, "kind": "repair"}})

    if args.gold:
        refuse_eval_dir(args.gold)
        per_family = collections.Counter()
        for task in load_tasks(args.gold):
            fam = family_of(task.id)
            if args.gold_max and per_family[fam] >= args.gold_max:
                continue
            files = {f: (task.reference_dir / f).read_text(encoding="utf-8") for f in task.files}
            rng = random.Random(f"gold:{args.seed}:{task.id}")
            user = build_prompt(task, rng, retrieve_frac=0.5, template_frac=0.25)
            examples.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                          {"role": "user", "content": user},
                                          {"role": "assistant", "content": format_answer(files, task.language)}],
                             "meta": {"task": task.id, "family": fam, "source": "gold", "kind": "solve",
                                      "language": task.language}})
            per_family[fam] += 1

    kept, dropped, seen = [], collections.Counter(), set()
    for ex in examples:
        msgs = ex["messages"]
        if ex["meta"]["task"] in eval_ids:
            dropped["eval task id"] += 1
            continue
        reason = guard.check(last_user(msgs), msgs[-1]["content"])
        if reason:
            dropped["too close to eval: " + reason.split(" similar to ")[1]] += 1
            continue
        key = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(ex)

    task_ids = sorted({ex["meta"]["task"] for ex in kept})
    rng = random.Random(args.seed)
    val_ids = set(rng.sample(task_ids, max(1, int(len(task_ids) * args.val_frac)))) if len(task_ids) > 1 else set()
    train = [ex for ex in kept if ex["meta"]["task"] not in val_ids]
    val = [ex for ex in kept if ex["meta"]["task"] in val_ids]
    rng.shuffle(train)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for ex in rows:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    by = collections.Counter((ex["meta"]["family"], ex["meta"]["kind"], ex["meta"]["source"].split(":")[0]) for ex in kept)
    report = ["# Dataset report", "", f"train {len(train)}, val {len(val)} ({len(val_ids)} val tasks)", "",
              "| family | kind | source | examples |", "|---|---|---|---|"]
    report += [f"| {f} | {k} | {s} | {n} |" for (f, k, s), n in sorted(by.items())]
    report += ["", "Dropped:"] + [f"- {r}: {n}" for r, n in dropped.most_common()] if dropped else ["", "Dropped: none"]
    (args.out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

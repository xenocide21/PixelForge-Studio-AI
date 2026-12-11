"""Evaluate a solution for one task: build -> run headless -> check.

    python -m harness.evaluate tasks                    # validate every reference solution
    python -m harness.evaluate tasks --only cgb_sprite_move
    python -m harness.evaluate tasks --only cgb_sprite_move --solution path/to/dir
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .emu import run_steps
from .toolchain import build


@dataclass
class Task:
    id: str
    path: Path
    title: str
    language: str
    category: str
    difficulty: int
    prompt: str
    files: list[str]
    steps: list[dict]
    build_flags: list[str] | None = None
    tags: list[str] = field(default_factory=list)
    starter: dict[str, str] = field(default_factory=dict)

    @property
    def reference_dir(self) -> Path:
        return self.path / "reference"


def load_task(path: Path) -> Task:
    data = tomllib.loads((path / "task.toml").read_text(encoding="utf-8"))
    starter = {}
    starter_dir = path / "starter"
    if starter_dir.is_dir():
        starter = {p.name: p.read_text(encoding="utf-8") for p in sorted(starter_dir.iterdir()) if p.is_file()}
    return Task(
        id=data["id"], path=path, title=data["title"], language=data["language"],
        category=data["category"], difficulty=int(data.get("difficulty", 1)),
        prompt=data["prompt"].strip(), files=list(data["files"]), steps=list(data["steps"]),
        build_flags=data.get("build_flags"), tags=list(data.get("tags", [])), starter=starter,
    )


def load_tasks(root: Path, only: list[str] | None = None) -> list[Task]:
    tasks = [load_task(p.parent) for p in sorted(root.glob("*/task.toml"))]
    if only:
        tasks = [t for t in tasks if t.id in only]
    return tasks


@dataclass
class EvalResult:
    task: str
    built: bool
    ran: bool
    passed: bool
    checks_passed: int
    checks_total: int
    build_log: str = ""
    error: str = ""
    checks: list[dict] = field(default_factory=list)

    def feedback(self) -> str:
        """Plain-text report suitable for feeding back to a model in a repair loop."""
        if not self.built:
            return "BUILD FAILED.\n" + self.build_log[-4000:]
        lines = []
        if not self.ran:
            lines.append(f"EMULATOR ERROR: {self.error}")
        lines.append(f"Checks passed: {self.checks_passed}/{self.checks_total}")
        for c in self.checks:
            lines.append(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}")
        return "\n".join(lines)


def evaluate_files(task: Task, files: dict[str, str], keep_dir: Path | None = None) -> EvalResult:
    work = Path(tempfile.mkdtemp(prefix=f"pf_{task.id}_"))
    try:
        for name, text in {**task.starter, **files}.items():
            (work / Path(name).name).write_text(text, encoding="utf-8")
        b = build(work, task.language, task.build_flags)
        if not b.ok:
            return EvalResult(task.id, False, False, False, 0, len([s for s in task.steps if s["op"] == "check"]), b.log)
        r = run_steps(b.rom, b.sym, task.steps)
        checks = [asdict(c) for c in r.checks]
        total = len([s for s in task.steps if s["op"] == "check"])
        passed = r.ok and r.passed == total
        return EvalResult(task.id, True, r.ok, passed, r.passed, total, b.log, r.error, checks)
    finally:
        if keep_dir:
            shutil.copytree(work, keep_dir, dirs_exist_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def read_solution_dir(d: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(d.iterdir()) if p.is_file()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--solution", type=Path, help="directory of solution files (default: each task's reference/)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    tasks = load_tasks(args.tasks, args.only)
    if not tasks:
        print("no tasks found", file=sys.stderr)
        return 2
    results = []
    for t in tasks:
        sol = read_solution_dir(args.solution or t.reference_dir)
        res = evaluate_files(t, sol)
        results.append(res)
        if not args.json:
            mark = "PASS" if res.passed else "FAIL"
            print(f"{mark}  {t.id:<28} {res.checks_passed}/{res.checks_total} checks  ({t.language}, {t.category})")
            if not res.passed:
                print("      " + res.feedback().replace("\n", "\n      "))
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(f"\n{sum(r.passed for r in results)}/{len(results)} tasks passed")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

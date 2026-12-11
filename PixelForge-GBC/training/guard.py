"""Keep evaluation tasks out of training data.

Eval tasks live in tasks/ (public dev set) and heldout/ (private, git-ignored). Training code
must never read their solutions, and any training example whose prompt or code is close to an
eval task is dropped. heldout/ is read only to compare prompts and code, never copied.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIRS = (ROOT / "tasks", ROOT / "heldout")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
# Lines every task shares; they would make every pair of prompts look alike.
BOILERPLATE = re.compile(r"^.*(Write a GBDK-2020 program|Write an RGBDS assembly program|The harness assembles every|"
                         r"A CC0 copy of gbdev|Provide the cartridge entry point|leave room for the header).*$", re.M)


def refuse_eval_dir(path: Path) -> None:
    """Raise if `path` is, or is inside, an eval task folder."""
    p = path.resolve()
    for d in EVAL_DIRS:
        d = d.resolve()
        if p == d or d in p.parents:
            raise SystemExit(f"refusing to use {path}: it is an evaluation folder ({d.name}/). "
                             "Eval tasks must never become training data.")


def shingles(text: str, n: int) -> set[tuple[str, ...]]:
    text = BOILERPLATE.sub("", text)
    words = [w.lower() for w in WORD.findall(text)]
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


@dataclass
class EvalItem:
    id: str
    source: str  # "tasks" or "heldout"
    prompt_sh: set
    code_sh: list[set]


class Decontaminator:
    """Flags text that is too close to any eval task prompt or eval solution."""

    def __init__(self, prompt_threshold: float = 0.3, code_threshold: float = 0.5, n: int = 5):
        self.prompt_threshold, self.code_threshold, self.n = prompt_threshold, code_threshold, n
        self.items: list[EvalItem] = []
        for d in EVAL_DIRS:
            for toml in sorted(d.glob("*/task.toml")):
                data = tomllib.loads(toml.read_text(encoding="utf-8"))
                code = [p.read_text(encoding="utf-8", errors="replace")
                        for sub in ("reference", "starter") if (toml.parent / sub).is_dir()
                        for p in sorted((toml.parent / sub).iterdir()) if p.is_file()]
                self.items.append(EvalItem(data["id"], d.name, shingles(data["prompt"], n),
                                           [shingles(c, 8) for c in code]))

    @property
    def ids(self) -> set[str]:
        return {i.id for i in self.items}

    def check(self, prompt: str, code: str = "") -> str | None:
        """Return a reason string if the example must be dropped, else None."""
        p, c = shingles(prompt, self.n), shingles(code, 8) if code else set()
        for item in self.items:
            s = jaccard(p, item.prompt_sh)
            if s >= self.prompt_threshold:
                return f"prompt {s:.2f} similar to {item.source}/{item.id}"
            for ref in item.code_sh:
                s = jaccard(c, ref)
                if s >= self.code_threshold:
                    return f"code {s:.2f} similar to {item.source}/{item.id} solution"
        return None

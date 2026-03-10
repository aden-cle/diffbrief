#!/usr/bin/env python3
"""
diffbrief — summarize git diffs with AI, with lightweight repo context.

Basic entrypoint:
- Finds git root
- Loads global + repo config (optional)
- Builds: diff text + repo overview + optional context files
- Sends to a model adapter and prints markdown
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

# Python 3.11+ has tomllib in stdlib.
try:
    import tomllib  # type: ignore
except Exception:  # pragma: no cover
    tomllib = None  # type: ignore


# ----------------------------
# Config
# ----------------------------

DEFAULT_IGNORE_GLOBS = [
    ".git/**",
    "node_modules/**",
    ".next/**",
    "dist/**",
    "build/**",
    ".venv/**",
    "venv/**",
    "__pycache__/**",
    ".pytest_cache/**",
    ".mypy_cache/**",
    ".ruff_cache/**",
    ".DS_Store",
]

DEFAULT_CONTEXT_FILES = [
    "README.md",
]

DEFAULT_IMPORTANT_PATHS = [
    "src/",
]


@dataclass
class RepoConfig:
    important_paths: List[str] = field(default_factory=lambda: DEFAULT_IMPORTANT_PATHS.copy())
    context_files: List[str] = field(default_factory=lambda: DEFAULT_CONTEXT_FILES.copy())
    ignore_globs: List[str] = field(default_factory=lambda: DEFAULT_IGNORE_GLOBS.copy())
    diff_default: str = "main...HEAD"
    tree_depth: int = 3
    max_context_file_bytes: int = 120_000  # safety
    max_diff_bytes: int = 400_000          # safety

    # prompt files (optional overrides)
    system_prompt_path: Optional[str] = None
    summary_prompt_path: Optional[str] = None


def load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    if tomllib is None:
        raise RuntimeError("tomllib not available. Use Python 3.11+ or add a TOML parser.")
    with path.open("rb") as f:
        return tomllib.load(f)


def merge_config(base: RepoConfig, override: dict) -> RepoConfig:
    # Expect override keys at top-level or under [diffbrief]
    o = override.get("diffbrief", override)

    def get_list(key: str, default: List[str]) -> List[str]:
        v = o.get(key)
        if v is None:
            return default
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ValueError(f"Config '{key}' must be a list of strings")
        return v

    cfg = RepoConfig(
        important_paths=get_list("important_paths", base.important_paths),
        context_files=get_list("context_files", base.context_files),
        ignore_globs=get_list("ignore_globs", base.ignore_globs),
        diff_default=str(o.get("diff_default", base.diff_default)),
        tree_depth=int(o.get("tree_depth", base.tree_depth)),
        max_context_file_bytes=int(o.get("max_context_file_bytes", base.max_context_file_bytes)),
        max_diff_bytes=int(o.get("max_diff_bytes", base.max_diff_bytes)),
        system_prompt_path=o.get("system_prompt_path", base.system_prompt_path),
        summary_prompt_path=o.get("summary_prompt_path", base.summary_prompt_path),
    )
    return cfg


def default_global_config_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "diffbrief" / "config.toml"


def default_global_prompts_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "diffbrief" / "prompts"


def find_repo_config_path(repo_root: Path) -> Optional[Path]:
    candidates = [
        repo_root / "diffbrief.toml",
        repo_root / ".repo" / "diffbrief.toml",
        repo_root / ".diffbrief.toml",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


# ----------------------------
# Git / filesystem helpers
# ----------------------------

def run(cmd: List[str], cwd: Optional[Path] = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def git_root(start: Path) -> Path:
    cp = run(["git", "rev-parse", "--show-toplevel"], cwd=start)
    return Path(cp.stdout.strip())


def is_ignored(rel_posix: str, ignore_globs: List[str]) -> bool:
    # naive glob matching; good enough for an MVP
    for g in ignore_globs:
        if fnmatch.fnmatch(rel_posix, g) or fnmatch.fnmatch(rel_posix + "/", g):
            return True
    return False


def build_tree(repo_root: Path, ignore_globs: List[str], depth: int) -> str:
    lines: List[str] = []
    base = repo_root

    def walk(dirpath: Path, level: int) -> None:
        if level > depth:
            return
        entries = sorted(dirpath.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        for p in entries:
            rel = p.relative_to(base).as_posix()
            if is_ignored(rel, ignore_globs):
                continue
            indent = "  " * level
            if p.is_dir():
                lines.append(f"{indent}- {p.name}/")
                walk(p, level + 1)
            else:
                lines.append(f"{indent}- {p.name}")

    lines.append(f"{repo_root.name}/")
    walk(repo_root, 1)
    return "\n".join(lines)


def read_text_file(path: Path, max_bytes: int) -> str:
    if not path.exists() or not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[:max_bytes]
    try:
        return data.decode("utf-8", errors="replace")
    except Exception:
        return data.decode(errors="replace")


def collect_context_files(repo_root: Path, paths: Iterable[str], max_bytes: int) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for p in paths:
        fp = (repo_root / p).resolve()
        # Keep it inside repo root
        try:
            fp.relative_to(repo_root.resolve())
        except Exception:
            continue
        content = read_text_file(fp, max_bytes)
        if content.strip():
            out.append((p, content))
    return out


def git_diff_text(
    repo_root: Path,
    *,
    staged: bool = False,
    range_expr: Optional[str] = None,
    max_bytes: int = 400_000,
    paths: Optional[List[str]] = None,
) -> str:
    if staged:
        cmd = ["git", "diff", "--cached"]
    else:
        if range_expr is None:
            range_expr = "main...HEAD"
        cmd = ["git", "diff", range_expr]

    # Limit noise. You can tweak these later.
    cmd += ["--", *(paths or [])]

    cp = run(cmd, cwd=repo_root, check=False)
    diff = cp.stdout
    if len(diff.encode("utf-8", errors="ignore")) > max_bytes:
        diff = diff.encode("utf-8", errors="ignore")[:max_bytes].decode("utf-8", errors="replace")
        diff += "\n\n[diffbrief truncated diff due to size limit]\n"
    return diff


# ----------------------------
# Prompts + Model adapter (stub)
# ----------------------------

def load_prompt_file(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def default_system_prompt() -> str:
    return (
        "You are an expert software engineer. Summarize the changes in a git diff using the repo overview.\n"
        "Focus on what changed, why it likely changed, risks, and a practical test plan.\n"
        "Be concrete and concise. Output markdown.\n"
    )


def default_summary_prompt() -> str:
    return (
        "Given the REPO OVERVIEW, CONTEXT FILES, and GIT DIFF, produce:\n"
        "1) High-level summary (5-10 bullets)\n"
        "2) Changes by area (group related files)\n"
        "3) Risk & gotchas\n"
        "4) Suggested test plan (commands + manual checks)\n"
        "5) Reviewer focus checklist\n"
    )


def call_model(system_prompt: str, user_prompt: str, model: str = "gpt-4.1-mini") -> str:
    """
    Minimal OpenAI Responses API call.
    Requires OPENAI_API_KEY env var and `openai` package installed.
    """
    from openai import OpenAI  # type: ignore

    client = OpenAI()

    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    # The Python SDK provides `output_text` as a convenience in Responses API. :contentReference[oaicite:2]{index=2}
    return getattr(resp, "output_text", "") or ""



def assemble_user_prompt(
    repo_overview: str,
    context_files: List[Tuple[str, str]],
    diff_text: str,
) -> str:
    parts: List[str] = []
    parts.append("### REPO OVERVIEW\n")
    parts.append(repo_overview)
    parts.append("\n\n### CONTEXT FILES\n")
    if not context_files:
        parts.append("(none)\n")
    else:
        for rel, content in context_files:
            parts.append(f"\n#### {rel}\n")
            parts.append(content)
            parts.append("\n")
    parts.append("\n\n### GIT DIFF\n")
    parts.append(diff_text if diff_text.strip() else "(diff is empty)")
    return "\n".join(parts)


# ----------------------------
# CLI
# ----------------------------

def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="diffbrief", description="Summarize git diffs with AI + repo context.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="Use staged diff (git diff --cached).")
    mode.add_argument("--range", dest="range_expr", help="Git diff range, e.g. main...HEAD or HEAD~1..HEAD.")

    p.add_argument("--paths", nargs="*", default=None, help="Limit diff to specific paths.")
    p.add_argument("--tree-depth", type=int, default=None, help="Override tree depth for repo overview.")
    p.add_argument("--no-context", action="store_true", help="Do not include context files.")
    p.add_argument("--print-prompt", action="store_true", help="Print assembled prompts and exit (no model call).")

    p.add_argument("--config", type=str, default=None, help="Path to a repo config TOML (overrides auto-detect).")

    return p.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> int:
    return _main(sys.argv[1:] if argv is None else argv)

def _main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    args = parse_args(argv)

    # Determine repo root
    try:
        root = git_root(Path.cwd())
    except subprocess.CalledProcessError:
        print("diffbrief: not inside a git repo", file=sys.stderr)
        return 2

    # Load configs: global -> repo -> explicit override path
    cfg = RepoConfig()
    global_cfg_path = default_global_config_path()
    if global_cfg_path.exists():
        cfg = merge_config(cfg, load_toml(global_cfg_path))

    repo_cfg_path = Path(args.config).expanduser().resolve() if args.config else find_repo_config_path(root)
    if repo_cfg_path and repo_cfg_path.exists():
        cfg = merge_config(cfg, load_toml(repo_cfg_path))

    if args.tree_depth is not None:
        cfg.tree_depth = args.tree_depth

    # Prompts
    prompts_dir = default_global_prompts_dir()
    system_prompt = default_system_prompt()
    summary_prompt = default_summary_prompt()

    # Allow prompt overrides
    # (1) explicit paths in config, else (2) ~/.config/diffbrief/prompts/{system,summary}.md if present
    if cfg.system_prompt_path:
        system_prompt = load_prompt_file(Path(cfg.system_prompt_path).expanduser())
    else:
        p = prompts_dir / "system.md"
        if p.exists():
            system_prompt = load_prompt_file(p)

    if cfg.summary_prompt_path:
        summary_prompt = load_prompt_file(Path(cfg.summary_prompt_path).expanduser())
    else:
        p = prompts_dir / "summary.md"
        if p.exists():
            summary_prompt = load_prompt_file(p)

    # Build overview
    overview = build_tree(root, cfg.ignore_globs, cfg.tree_depth)

    # Collect context files
    context_files: List[Tuple[str, str]] = []
    if not args.no_context:
        context_files = collect_context_files(root, cfg.context_files, cfg.max_context_file_bytes)

    # Diff
    range_expr = args.range_expr
    if not args.staged and range_expr is None:
        range_expr = cfg.diff_default

    diff = git_diff_text(
        root,
        staged=bool(args.staged),
        range_expr=range_expr,
        max_bytes=cfg.max_diff_bytes,
        paths=args.paths,
    )

    # Assemble final user prompt
    user_prompt = summary_prompt.strip() + "\n\n" + assemble_user_prompt(overview, context_files, diff)

    if args.print_prompt:
        print("=== SYSTEM PROMPT ===\n")
        print(system_prompt)
        print("\n=== USER PROMPT ===\n")
        print(user_prompt)
        return 0

    # Model call
    output = call_model(system_prompt, user_prompt)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


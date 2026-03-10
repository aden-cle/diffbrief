# diffbrief

Summarize git diffs with AI. Provides repo context for smarter summaries.

## Install

```bash
uv pip install -e .
```

Requires `OPENAI_API_KEY` environment variable.

## Usage

```bash
# Summarize diff between main and HEAD
diffbrief

# Summarize staged changes
diffbrief --staged

# Custom range
diffbrief --range HEAD~3..HEAD

# Limit to specific paths
diffbrief --paths src/

# Preview prompt without calling API
diffbrief --print-prompt
```

## Configuration

Create `diffbrief.toml` in your repo root (or `~/.config/diffbrief/config.toml` for global):

```toml
[diffbrief]
diff_default = "main...HEAD"
tree_depth = 3
context_files = ["README.md"]
important_paths = ["src/"]
```

Custom prompts can be placed in `~/.config/diffbrief/prompts/system.md` and `summary.md`.

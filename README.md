# Poker Agent Project

This repository hosts the development of a superhuman 6-max No-Limit Hold'em agent. High-level design
principles, milestone gates, and workflows are captured in `docs/` and the pinned `AGENTS.md`.

## Getting Started
1. Install [uv](https://github.com/astral-sh/uv) (e.g., `curl -LsSf https://astral.sh/uv/install.sh | sh`) and ensure `~/.local/bin` is on your `PATH`.
2. Install dependencies (including dev tooling):
   ```bash
   uv sync --group dev
   ```
3. Install the `just` command runner (`cargo install just`) and ensure `~/.cargo/bin` is on your `PATH`.
4. Run the composite check pipeline:
   ```bash
   just ci
   ```
5. Inspect bankroll and evaluation logs (written under `logs/<run>` with `bankroll.json` accumulating per-seat totals).
6. Summarize bankroll deltas:
   ```bash
   uv run python -m tools.reporting.bankroll_report logs/<run>/bankroll.json --out logs/<run>/bankroll.md
   ```
7. (Optional) Validate the OpenSpiel CFR harness (`just eval-holdem`, `just eval-kuhn`, `just eval-leduc`, `just eval-universal-dev`). These targets run the wrapper that publishes logs and enforces bucket-utilisation checks.

See `docs/roadmap.md` for phase objectives and `docs/project_structure.md` for directory guidance.

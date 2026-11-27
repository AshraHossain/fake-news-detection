# CLAUDE.md — Fake News Detection (`fnd`)

Read [AGENTS.md](AGENTS.md) for project overview, verified commands, module layout, and layering invariants, and [PLANNING.md](PLANNING.md) for scope, milestones, and definition of done.

- **Path-Scoped Rules**: `.claude/rules/` (symlinked from `.agents/rules/`)
- **Repo Skills**: `.claude/skills/` (symlinked from `.agents/skills/`)
- **Verification Gate**: Run `make check` (`ruff` + `mypy` + `pytest --cov` + `python -m fnd.eval`) before completing any task.

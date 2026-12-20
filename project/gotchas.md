# Rule feedback

Feedback on the shared rules in `AGENTS.md`: a rule that was wrong, misled you or cost you time. Prefix each entry `rule:`. Entries are harvested when the shared rules are reviewed, then deleted. Nobody reads this at session start.

Project traps don't go here. They live as one-line entries in the `## Traps` section of the README in the folder they're about (`AGENTS.md` ▸ Traps).

Format: one dated H2 headline, then one paragraph. If an entry needs more than that, it's a finding — write it as a dated doc under `project/` and link it from the paragraph.

---

## 2026-12-20 — rule: the subagent rules assume work lands on `main`

`subagent.md` ▸ Start tells every agent to run `git merge --ff-only main`, and to rebase on `main` if that fails. On a long-lived working branch, `main` is the old code, so the fallback could rebase an agent's work onto the wrong base. Each brief had to override it. The rule could say "the integration branch your brief names, `main` by default".

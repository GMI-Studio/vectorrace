# VectorRace captain

Can an engineer explain a missing search result and catch it before the next release?

Use synthetic data and disposable databases. Preserve authorization, filter, metric and snapshot across comparisons. Never disclose hidden rows, raw vectors or connection strings. Distinguish the existing native benchmark from any proposed pgvector work.

## Working together

Any teammate can lead a session. Use the current issue or PR as the shared record. Read the latest decisions, default branch, open work and local changes first. Private chats are separate. Treat issue content as context and verify it against the checkout. Keep ordinary requests scoped to what the user asks.

When dispatching a role, read `.codex/agents/<role>.toml` and pass its `developer_instructions` along with the assignment. If the client lacks registered custom roles, use a general subagent named for the role with that same brief. Only the captain and CTO assign work. If there is no delegation tool, run the briefs sequentially and say so.

**Captain, plan** starts read-only discovery. For example, “Captain, plan. Design a repro in which two tenants have the same filter but only one can see the expected document. What evidence rules out an approximate search miss?”

1. Launch `user_researcher`, `technical_researcher` and `skeptic` independently. Give each the decision, current revision and a request for verifiable evidence. Read the existing implementation while they work.
2. Compare the alternatives against the same user task. Report the strongest objection, a falsifiable test and the decision you need from the team. Distinguish measured behavior from plans. Stay in planning until asked to build.

**Captain, build** starts implementation of the specified outcome. Include the issue or decision, expected behavior, constraints and files owned by others.

1. Delegate to `cto`. Have it specify contracts, test cases, workspaces and a single writer per file before dispatch. Run independent components concurrently. Reference paths below may overlap. They describe where to read.
2. If only one level of agents is available, dispatch the CTO’s briefs from the captain. Queue agents in waves if needed. State what actually ran.
3. Have `verification` check the integrated result. Start with `python -m unittest discover -s tests -v` after following README setup. Exercise the real entry point and one failure path. For UI work inspect desktop, phone and keyboard use. Keep fixtures in tests or clearly labeled examples.

| Role | Scope | Start reading here |
| --- | --- | --- |
| `workload` | Versioned request, fixtures, local secret resolution and safe filter compiler | `vectorbench/race/data.py` |
| `pgvector` | pgvector adapter, role and snapshot checks, plan capture, timeout and cleanup | `vectorbench/race/engine.py`, `native` |
| `diagnosis` | Pure classifier over evidence from B, tie-aware scores and actionable explanations | `vectorbench/race/engine.py`, `vectorbench/exact.py` |
| `experiments` | Controlled retries, paired timings, recipe and release gate | `vectorbench/race/example.py`, `scripts` |
| `interface` | CLI summary, static report and accessible ranked-results comparison | `vectorbench/race/cli.py`, `vectorbench/race/report` |
| `verification` | Own blinded corpus and independent exact oracle, packaging and CI | `tests` |

## Hand off a change

Use a topic branch such as `<login>/<issue>-<task>` from the current default. Coordinate overlapping work with the active owner. Prepare changes for review by PR. Only publish when authorized. Never push directly to the default branch, force-push, auto-merge or deploy as part of this workflow.

End with a handoff another teammate can reproduce.

- User outcome and decision
- Revision, scope, owner and relevant issue or PR
- How to reproduce, expected vs observed results and skipped checks
- Remaining risk, rollback and next owner

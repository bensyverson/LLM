IMPORTANT: As you implement features, keep the [DocC documentation](./Sources/LLM/Documentation.docc/) up to date; update [README.md](README.md) only when a doc file is added or new users must know.

## Overview

You are working on LLM, a Swift package that gives OpenAI, Anthropic, Mistral, OpenRouter and OpenAI-compatible local servers one async interface. It is a library (`LLM`) with a small command-line tool over it (`llm-cli`), for macOS 15+, iOS 18+ and Linux.

It holds two APIs side by side:

- **The new API** names an exact model: `send`, `stream`, `decide` and `models()`. The neutral types are in `Core/`, each provider's format in `Wires/`, decisions in `Decisions/`, model facts in `Catalog/`, and the network in `Transport/`. New work goes here.
- **The original API** picks a model by tier: `ChatConfiguration`, `Conversation`, `streamChat`. It is the files directly in `Sources/LLM/`. Its calls are deprecated, its data types aren't, because stored conversations have to be decoded. Fix bugs in it, but don't extend it. Tests reach its calls through `.original` (`Tests/LLMTests/Support/OriginalAPI.swift`), which keeps the build free of warnings.

**[Operator](https://github.com/bensyverson/Operator)** is the agent loop built on LLM: many requests, running tools, budgets. LLM is one request and one reply. Operator tracks LLM's `main`, so a push reaches it at once.

Review baseline: 2026-12-20T00:00:00Z

## What to read, when

| Situation | Read |
|---|---|
| New to LLM | [README.md](README.md), then DocC [GettingStarted](Sources/LLM/Documentation.docc/GettingStarted.md) |
| Before changing requests, replies, streaming, errors or provider formats | DocC [SendingRequests](Sources/LLM/Documentation.docc/SendingRequests.md) |
| Before changing decisions | DocC [MakingDecisions](Sources/LLM/Documentation.docc/MakingDecisions.md) |
| Before changing the original API, or how people move off it | DocC [MigratingFromTiers](Sources/LLM/Documentation.docc/MigratingFromTiers.md), [StreamingGuide](Sources/LLM/Documentation.docc/StreamingGuide.md) and [ToolsGuide](Sources/LLM/Documentation.docc/ToolsGuide.md) |
| Before changing images, PDFs or rate limits | DocC [MultimodalContent](Sources/LLM/Documentation.docc/MultimodalContent.md), [ImageHandling](Sources/LLM/Documentation.docc/ImageHandling.md) and [RateLimiting](Sources/LLM/Documentation.docc/RateLimiting.md) |
| Before relying on what a provider accepts or returns | The recorded replies in `Tests/LLMTests/Fixtures/recorded/`; `scripts/probe-providers.py` asks again |

## Build and test

- **Tests:** `swift test --quiet`. **Lint:** `swiftformat . --lint`, then `swiftformat .`.
- **Linux:** `scripts/test-linux.sh`, before a push and after touching streaming, networking or platform checks. It uses Apple's `container`.
- **Operator:** `scripts/check-operator.sh` builds and tests it against this working tree. Run it before a push and after touching the original API.
- **Docs:** `swift package generate-documentation --target LLM`.
- **Build cost, for sizing a fan-out:** a first build in a fresh worktree takes about 30 seconds, four at once included. Only one agent at a time should run the Linux script.
- **Live tests** call real providers and cost money, so they are off by default. Keep them small. Export the keys from `.env` (git-ignored, never printed), then run `LLM_LIVE_TESTS=1 LLM_LOCAL_PORT=8080 swift test --filter Live`.

## Local rulings

**Existing callers keep compiling and working.** This narrows the pilot stage below: sweeping changes are fine inside the library, but not at a public call site or in stored `Codable` data. Add beside the old API instead of changing it, and don't add a case to `StreamEvent` or `Role`, which Operator switches over. Replace a public API by marking it `@available(*, deprecated, message: "Use other(_:) instead")`, once Operator has moved off it.

**The new API never adjusts a request in silence.** It sends what the caller set, or fails and says why. Model facts in the library only choose defaults; they never refuse a request.

**Commit at will; ask before pushing** (Ben, 2026-12-20).

**No Docker** (Ben, 2026-12-20).

<!-- agents:begin core@2a7a02 -->
## Working rules

**Understand the why.** Work out the goal behind a request before solving it, from the docs and the context — beware the XY problem.

**Diverge, then converge.** First brainstorm options (create choices), weigh them against the user's goals, recommend one (make choices), then execute it. *A session* says when to stop for the user instead.

**Ambiguity.** If the *code* could go several ways, choose the idiomatic one for the language. If the *requirement* could, choose the reading that best serves the user's goal, and record it as a decision.

**Dependencies.** Avoid them unless re-implementing would be unreasonable; ask before adding one; each is security and maintenance surface.

**TDD, strictly red/green.** Write tests for every case and every new method first, watch them *all* fail, then implement. A test that is green during red tests nothing — remove or rewrite it. If an existing test must change to pass because the behavior or expectation has changed, explain why clearly. Every bug fix starts with a regression test.

**Plans and tasks live in `job`.** Open a work session with `job orient` (no arguments). Don't use Plan Mode or ad-hoc todo lists.

**Read by situation, not by habit.** The head of `AGENTS.md` has a *What to read, when* table: each row names a situation and the doc it calls for. Read a doc when its row applies.

**Don't tour the codebase.** Start from the README and the docs (an Explore agent is fine); dig only where the task leads — once you have a specific need, read as much as that need requires.

**Scripts.** Analysis tooling goes in `scripts/` so it can be re-run — check there before writing one.

**Shell variables.** Never store a command or a list of arguments in a plain shell variable. zsh doesn't split `$VAR` into words, so `git commit -- $FILES` passes one path made of every name. Use a function or an array, or write it out. This applies on remote machines too.

**Critique before declaring done.** Re-read the original request: is the need actually met? Do lint and tests pass? Are docs updated? What would an expert flag? Fix serious flaws before reporting.

**Tidiness.** No stray files in the repo root; delete transients, and file valuable artifacts (reports, scripts) where they belong.

**Documentation.** Keep the project docs current as you build. Touch the README only when a doc file is added or new users must know.

**Traps.** A project quirk that cost you time goes in a `## Traps` section of the README in the folder it's about, as one line of about 30 words: `- **<symptom>** → <what to do>. (confirmed YYYY-MM-DD)`. Anything longer is a bug to fix or a doc to write. When you hit a documented trap, delete it if it no longer happens, or update its date if it does.

**Where these rules come from.** The marked regions are generated and shared across repos via a CLI tool named `agents`; don't edit inside them. If a rule here is wrong, misled you or cost you time, say so in `project/gotchas.md` prefixed `rule:`; that is how shared rules get reviewed.

**Local rulings.** A repo-local ruling, or an override of a shared rule, lives in the project-owned head of `AGENTS.md`, above the generated regions. Keep these extremely concise and directive.

**American English.** Write American English everywhere; code, comments, docs, commit messages, memories: color, behavior, center, -ize, labeled, gray, catalog. Keep an external API's own spelling as-is (e.g. Apple's `isCancelled`).

## A session

- **Start from the handoff doc in `project/`, if the last session left one, and `job orient`.** A handoff is current only if nothing has been committed since it (`git log` after its date); an older one is history, not a starting point. A handoff the user pastes wins.
- **On the main thread, read `project/agents/delegation.md` in full before you begin, so whether to delegate is a choice, not a default.** A subagent skips this: its brief is its scope, and it doesn’t delegate further.
- **Work as if the user isn't around, even when they're replying.** At each decision, find the options, recommend one and go ahead with it. The user is *on* the loop, reading your reports, not *in* it. Stop for them only at a major fork: a philosophical or taste question about the system's design. At the end, report each decision you made, with the options you passed over and when the user would pick one of them instead.
- **Before starting, say what needs the user's eyes.**
- **Get independent review of the code you land**, at the triggers in `project/agents/review.md`, and before handoff.
- **Keep working while there's work; once past your context line, start nothing new.** The main thread's line is 33%, a subagent's 40% (read with contextfill; never estimate). Those are defaults: when the contextfill hook names a line, its line wins. The line is where wrapping up begins: finishing what's in flight and handing off happen after it, however far past it that takes. It is not a cutoff, so until you reach it, keep taking on work; don't start wrapping up early. A delegating main thread: delegation.md ▸ Carving the work.

## Git

- Offer to commit when a unit of work is complete and accepted. Rebase onto upstream; ask on real conflicts, explaining the conflict in plain terms first.
- Commit all uncommitted files together — later changes usually depend on earlier ones, and a half-working state helps nobody. Never amend.
- The subject completes "This commit…": present-tense verb first — "Adds…", "Fixes…", "Retires…". Detail goes in the body.
- Pass the message with `-F <file>`, not inline `-m`; the shell interprets `-m` first. Same for `job`: `note`, `done`, `add` and `edit` all take `-F <file>` (`-F -` reads stdin).
- Pre-commit hooks run the formatter and tests. Run them yourself first (see the stack rules).
- Never pipe a gating command (`git commit … | tail`) — the pipe swallows its exit status, so a following `&&` runs even after a failure.
- Before pushing a repo you haven't been working in, check what's ahead of upstream (`git log @{u}..`). Push only commits you made, or ask.
<!-- agents:end core -->

<!-- agents:begin principles@7a5b19 -->
## Principles

Defaults, not laws. When we break one, we do it consciously and say so in the report and the docs.

- **Pragmatism.** Builders, not purists. Practical choices that serve the near-term goal and protect the long-term one.
- **Eat the frog.** No band-aids. Given an easy-but-compromised path and a correct one, take the correct one; fix problems at the source. Keep YAGNI in mind, but when a need is obvious, don't underdeliver.
- **Composability.** Simple, strong components composed into systems — never a monolith.
- **Library + thin executable.** Core logic in a library; the app or CLI is a light consumer, so the core can be reused elsewhere. An adapter that holds a decision rather than wiring one is a bug.
- **Decoupling.** Tight coupling makes testing, debugging and refactoring hard — separate concerns. Separating a model, its storage and its UI is the everyday case: databases and UI frameworks change; today's web app may grow a CLI or mobile app.
- **Just enough abstraction.** One layer around an LLM provider is prudent; a `TextGenerationProvider` above it is not.
- **Readable file sizes.** Aim for files a reader can hold in their head (a few hundred lines; ~400 is the comfortable ceiling). Past ~2k lines, navigation degrades and errors accumulate; splitting also makes functionality discoverable by filename.
- **Comments say why, not what.** Doc comments state *what* concisely; other comments only explain the non-obvious. No change history in comments. Most code needs none.
- **Strongly typed.** Prefer enums, named constants and config over magic strings and numbers; prefer typed structs over dictionaries, even for wire types. Two packages exchanging data across a serialization seam share **one** struct that both import, never a hand-written twin on each side — the type checker cannot see across encode/decode, and two definitions drift. Given a bool and a typed constant, take the typed constant: a bool named for one consequence gets reused to gate the others until it means several things, so name the underlying *fact* as a type and let the behaviors follow.
- **Previews.** Give each UI component a way to render in its various states — a SwiftUI `#Preview`, a demo page, a story — the foundation for tests and for human review.
- **Async by default.** Keep the app interactive during heavy work; surface loading and error states. On the web, prefer progressive enhancement over full reloads.
- **Event streams where they fit.** Append-only logs are auditable, undoable, and time-travelable.
<!-- agents:end principles -->

<!-- agents:begin docs@5a5b31 -->
## Documentation practice

- **Plans, findings, designs and decisions go in `project/` as dated documents** (`YYYY-MM-DD-title.md`) — the written history of the project. They are point-in-time records: correct an earlier one *in place*, as a marked block quote, rather than silently editing a number or leaving a stale claim standing. Do not add them to the doc list in AGENTS.md.
- **Every figure names the tool and flags that reproduce it.**
- **Work decided against goes in `project/backlog.md`**, not into silence: one dated H2 per item — what it is, why it's parked, and *what would un-park it*. Nothing there is scheduled or blocking; active work lives in `job`. Check it before proposing something that sounds novel.
- **When a finding overturns a premise, edit the premise.** Readers act on the title and opening; a correction appended underneath doesn't reach them.
- **A wrong documented cause is worse than none** — it stops the next reader looking. Correcting one means saying it was wrong, not quietly rewording.
- **Open the note before you cite it**, and check whether a recorded ruling has been superseded before passing it on.
- **Every repo has a README; if none exists, write one (delegate it if you can).** It is tight: the project's name and a one-line description a non-technical reader understands (6th-grade reading level); one short paragraph of what it is; how to install or consume it; a crisp Quick Start with an example or two; links out to the specific docs for anything more; authorship and license at the end.
- **The head of `AGENTS.md` says where the documentation lives, in its *What to read, when* table; keep the table current with formal documentation, but exclude project/ docs such as plans and research.** AGENTS.md is read by every agent, even subagents, so keep it focused and intentional.
<!-- agents:end docs -->

<!-- agents:begin stage-pilot@bcbfaf -->
## Stage: PILOT

Real users are testing it and expect functionality to change without notice, so sweeping changes are still fair game — but the data is real now, and some of it is business data where an error is a monetary liability. Be careful with what already exists: schema changes and backfills are non-destructive by design; rehearse every migration against a copy of real data before running it for real; nothing deletes or rewrites user data without a stated, reviewed plan; flag anything that could interrupt users mid-session.
<!-- agents:end stage-pilot -->

<!-- agents:begin swift@4e03f7 -->
## Swift

- Keep DocC coverage at 100% for any code you add or change.
- Before committing: `swiftformat . --lint` (then `swiftformat .` if needed) and the full suite (`swift test --quiet`, or the project's `xcodebuild` invocation named in the head). The pre-commit hook `agents hooks install` writes runs both, the suite only for a package; an app adds its `xcodebuild` line below the hook's generated region. If the repo has no hook, run them yourself.
- Swift 6 strict concurrency; resolve warnings as you go. No `nonisolated(unsafe)` without permission. Prefer async/await.
- Prefer `struct` for data; `final class` for durable shared-reference objects; `actor` for shared mutable state or a single access point (DB connection, queue).
- New types conform to `Friendly` (`Codable & Hashable & Equatable & Sendable`) even without current plans to serialize or compare.
- **Library packages are cross-platform by default**: stay in Foundation so they build on Linux; wrap Apple-only APIs in `@available` and cover at least macOS and iOS. App targets state their platforms in the head.
- Modern Swift Regex, not the legacy APIs.
- Help the type checker: annotate the type when an initializer's expression is generic, chained, or overloaded (`let output: String = …`), and spell out `Type(...)` rather than `.init(...)` where the type would otherwise be inferred — but where swiftformat's `redundantType` rule disagrees, the formatter's output is the rule.
- **One type per file.** Nest small enums/structs inside their owner. Extensions go in `BaseType+Purpose.swift` (third-party types too). A file over ~200–300 lines wants splitting (tighter than the general guidance, on purpose).
- Sources and Tests organized in folders, at most one level deep. New test suites (new struct) get their own file.
- **A new combined library + CLI package** `FooBar` = library target `FooBarCore` + CLI target `FooBarCommand`.
<!-- agents:end swift -->

<!-- agents:begin index@9d0463 -->
## Situational instructions

These files carry instructions for specific situations. When one applies, read the file before acting and follow it.

| Situation | File |
|---|---|
| Before measuring anything, verifying a claim, or writing down a cause | `project/agents/evidence.md` |
| Before filing or claiming work in job, and when running as a subagent | `project/agents/jobs.md` |
| Before writing a plan, importing a `tasks:` block, or detailing the leaves of work ahead | `project/agents/planning.md` |
| Before dispatching any subagent | `project/agents/delegation.md` |
| The first time a tool call is refused or denied, and before briefing a subagent | `project/agents/harness.md` |
| Before handoff, when a job container closes, and before building on unreviewed code | `project/agents/review.md` |
| When running as a subagent, before your first tool call | `project/agents/subagent.md` |
| Before building or extending a command-line tool | `project/agents/cli-design.md` |
<!-- agents:end index -->

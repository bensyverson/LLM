# Backlog

Work decided against, parked rather than dropped in silence. Nothing here is scheduled or blocking — active work lives in `job`. Read it before proposing something that sounds novel; it may already have been weighed and parked.

- **One dated H2 per item:** what it is, why it's parked, and *what would un-park it*.
- **Delete an item when it lands, or when it stops being plausible.** A long list is one nobody reads.
- **Something parked that turns out to be needed becomes a task in `job`** — move it, don't work it from here.

Format: one dated H2 per entry, a headline, then what it is, why it's parked, and the trigger that would revive it.

---

## 2026-12-20 — The original API's `rawResponse.id` on rerouted calls

OpenAI calls with tools go through the Responses API, and there `rawResponse.id` is the request's id, not the reply's. Parked because the API is deprecated, the id is only good for support and logs, where the request's works too, and carrying the reply's would add a field to the public `Response`. Un-parks if someone needs to look a reply up by its id. (Was `rVOTv3` in `job`.)

## 2026-12-20 — Refusals tested against the live providers

Both providers' refusals are read as their documentation shows them, and tested offline only. Asking politely doesn't produce one: gpt-6-luna with a strict schema and claude-haiku-5-5 both answered in plain text (2026-12-20), and Anthropic's documentation names no safe trigger. Parked because a real one takes a harmful prompt on the owner's key. Un-parks if a provider offers a test trigger, or a user reports a refusal that was misread.

## 2026-12-20 — Long numbers in two more places

Numbers with more digits than a `Double` keeps are still rounded in two spots, both found by reading: tool calls that the original API sends back to Claude (`OpenAI+Anthropic.swift`), and Claude's own server tool calls, which are kept as `JSONValue` (`MessagesCoder+Reply.swift`). Parked because the first is deprecated, and a server tool's input is rarely more than a search. Un-parks if a server tool starts taking ids.

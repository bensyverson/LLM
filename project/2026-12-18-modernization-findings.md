# LLM modernization: findings and decisions (2026-12-18)

## Owner's decisions (settled; do not reopen)
- Goal: old consumers keep compiling and working (deprecation warnings OK); new consumers get newer APIs.
- Only LLM changes now. Operator (agent loop, tracks LLM `main`) comes later, but keep the source it uses today compiling.
- Adding cases to public enums is fine; consumers do not switch exhaustively.
- ModelType tiers: deprecate, FREEZE at today's models. Change one only when its model is about to be retired.
- New API has NO default model; the caller always names one exactly.
- Agent loop stays out of LLM. Owner is open to moving functionality to Operator and making it standalone; give a view with reasons, briefly.
- Audio: "some audio capability" for light testing from a separate voice-assistant project. Clips in/out now; full duplex designed separately.
- Gemini: owner asked for our take on direct support vs. pushing people to OpenRouter. Recommendation so far: OpenRouter. Check it.
- Wait for the implementation to fix existing bugs; no separate early fix.
- Paid tests allowed with keys in .env (git-ignored). No spending cap was stated, so keep live tests small and opt-in.

## Observed live today (scripts/probe-providers.py; one run per row unless noted)
- gpt-6.3-astra, gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna: Chat Completions + tools with default or low effort = 400 "use /v1/responses". All pass on /v1/responses with tools at low and max.
- effort none: astra and sol 400 everywhere; terra and luna accept it. Chat Completions lists efforts only to xhigh; Responses lists max on GPT-6. gpt-5.5 refuses max on Responses.
- gpt-5.5 (TODAY'S .flagship): tools + effort low on Chat Completions = 400. So existing callers using .flagship/.reasoning/tools are broken now. Without effort, or with none, it passes.
- temperature != 1 = 400 on all five OpenAI models tested.
- Responses may return only a function_call, or message + function_call, or reasoning first. `store:false` plus include reasoning.encrypted_content was accepted.
- Claude opus-5-5, sonnet-5-5: budget_tokens, disabled, tool_choice any, temperature all 400 (2 runs). sonnet-5-5 accepts between_tools; opus and haiku do not.
- haiku-5-5: disabled OK, tool_choice any OK; budget_tokens and temperature 400.
- Dropping thinking blocks on a tool turn did NOT 400. Only haiku produced a signed thinking block on this prompt, so opus/sonnet replay is untested. The cost of dropping is lost reasoning, not a proven error.
- Gemini 4 Argon and 3.8 Flash through OpenRouter: tool loop passes; reasoning_details is encrypted; dropping it also returned 200.
- gpt-audio-1.5 (Chat Completions, modalities text+audio): audio out works; WAV returned has RIFF size 0xFFFFFFFF, so players/parsers must tolerate it. Audio in works as input_audio on gpt-audio-1.5 and on google/gemini-3.8-flash via OpenRouter.
- Local server localhost:8080 ("splash", model qwen4-35b-a3b): /v1/chat/completions (tools OK, reasoning_content), /v1/responses, /v1/messages and /v1/systemone work; /v1/decisions 404; video_url and input_audio 400; "placeholder" model 404. /v1/models advertises vision, input_modalities [text,image,pdf], reasoning.efforts, context_length. Image and PDF input not tested.
- Baseline: 372 tests in 3 suites pass.

## Documented, not tested
- OpenAI recommends gpt-6.2-sol for most API workflows, gpt-6.3-astra for hardest. gpt-5.4-nano (today's .fast) is listed deprecated.
- gpt-live-1.2 is full duplex with live video; separate session API over WebRTC/WebSocket.
- Claude details: the `claude-api` skill, shared/model-migration.md (sections Opus 5.5 ~L1895, Sonnet 5.5 ~L2100, Haiku 5.5 ~L2253).

## Read in the code
- Thinking signatures discarded; stop_reason not surfaced; HTTP error bodies collapsed to a status code.
- ChatCompletionResponse.Content.ContentType is a closed enum, so an unknown block type likely fails decoding.
- Two near-identical request builders (ChatConfiguration, Conversation); hardcoded per-model lists.
- .audio/.video content parts are dropped (Anthropic) or become "[Unsupported media]" text (OpenAI).
- LLM.init's timeout mutates session.configuration, which is a copy, so it likely has no effect. Verify with a test.

## Added after the planner started
- Audio in was checked with a known recording: gemini-3.8-flash heard it 2/2; gpt-audio-1.5 heard it 4/4. Earlier misses were the probe's fault (the model refused to say the test line, so the clip lacked it).
- gpt-audio-1.5 often wraps text answers in improvised JSON, even when asked for one word. Audio output carries a `transcript`, and `content` is null.
- Mistral billing is fixed: small, medium and large (-latest) each returned 200 with a tool call on Chat Completions (one run each, first turn only). Mistral CAN now be live-tested. Reasoning and a second tool turn are not yet tested.

## Mistral, observed 2026-12-18 (scripts/probe-providers.py mistral; one run per row)
- Mistral 5 exists: mistral-5-flash and mistral-5-nano. No Mistral 5 Large or Medium in this account's catalog.
- -latest today: small -> mistral-small-2603, medium -> Medium 3.5 (mistral-medium-2604), large -> mistral-large-4. So "freezing" a tier that points to a -latest alias does not freeze the model.
- GET /v1/models/{id} reports reasoning_efforts, max_context_length, capabilities (vision, reasoning, function_calling, audio...), deprecation. The reported efforts matched the live 400s exactly on all five models it lists:
  5-flash/5-nano: low, high, max. small/medium: none, high. large-4: low, medium, high. Unsupported effort = 400.
- temperature 0.5: 400 on Mistral 5, accepted on the others. tool_choice any: accepted on all.
- With reasoning on, `content` is an ARRAY with {type: thinking} and sometimes text. Mistral 5 and Large 4 do this with no effort sent, so it is today's .flagship default.
- Turn 2 passed with thinking kept and with thinking dropped, on all six names tried.
- devstral-latest: 404 in the catalog, yet still answers chat requests. Which model serves it was not checked.

## Mistral streaming bug, reproduced through the library 2026-12-18
- Mistral streams content as arrays ({type: thinking} and {type: text}), then sometimes switches to plain strings partway through the visible answer. LLM drops every array chunk.
- .mistral + .flagship (Large 4), streamChat: 2 of 2 runs produced NO text: no deltas, .completed with text nil, no error. Non-streaming returned the full answer, but thinking was nil.
- mistral-5-flash, streamChat: the answer lost its beginning (" 23 = 391."). One run.
- .fast (Small) streams correctly.
- Fix for existing callers, belongs in the first phase: decode string-or-array content in stream deltas, route thinking parts to thinkingDelta, and stop swallowing chunk decode errors silently.
- README's streaming example does not compile: streamChat is actor-isolated, so it needs `await llm.streamChat(...)`.
- Pinned names mistral-small-2603, mistral-medium-2604 and mistral-large-4 all answer.
- AVAudioFile and AVAudioPlayer both open gpt-audio-1.5's WAV despite its 0xFFFFFFFF RIFF size.

## Readable reasoning, observed 2026-12-18 (one run per row; scripts/probe-providers.py reasoning, plus a throwaway streaming check)
- Claude opus-5-5 and sonnet-5-5: thinking text is empty by default and a summary with display "summarized". Signatures come back either way. Replaying the block on a tool turn passed on both, and passed too with the readable text edited.
- OpenAI (astra, sol, luna): no readable text by default, encrypted content always. With summary "auto", astra returned a summary; sol and luna returned none on this prompt. Replay passed on all three.
- OpenRouter streaming: gemini-4-argon and gpt-6-luna streamed `reasoning`. claude-sonnet-5.5 returned readable reasoning without streaming, but none in the two streamed runs, whose prompt had no tool call. gpt-6.3-astra streamed only encrypted reasoning.
- Local Qwen: thinking streams as `reasoning_content`, starting 0.07s in.
- Through today's library: thinkingDelta fires for local Qwen (136 deltas) and OpenRouter Gemini (1 delta).

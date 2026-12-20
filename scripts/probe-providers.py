#!/usr/bin/env python3
"""Probe live provider behaviour that LLM's request shaping depends on.

Usage: scripts/probe-providers.py [--save] [reasoning|openai|audio|anthropic|openrouter|mistral|streams|responses|messages|chat|media|catalog|understated|clips|decisions ...]

--save also writes each successful raw response to Tests/LLMTests/Fixtures/recorded,
for use as a test fixture. Only response bodies are saved, never headers or keys.
`streams` records raw Mistral responses, streamed and not.
`responses` records a two-turn tool loop on OpenAI's Responses API, streamed and not.
`messages` does the same on Anthropic's Messages API, and checks whether the key order
of a replayed tool input matters to the thinking blocks that follow it.
`chat` does the same on Chat Completions: OpenRouter, Mistral and the local server.
`media` asks the same providers which shapes of image, PDF and tool result they accept.
`catalog` records a few entries of each provider's model list (free).
`understated` tries things those lists leave out, since a fact read from a list mustn't
refuse a request that works.
`clips` records audio replies, whole and streamed, then sends a clip to each API that may take one.
`decisions` asks decision models one question of each kind, about a JSON state and a text one,
then one question no server knows, to see the error. It also checks which APIs Mistral has.

Models run in parallel, at most 8 at a time; each model's probes run in order.

Reads keys from .env in the repository root. Sends small PAID requests and
prints one line per probe; keys are never printed. Standard library only.
"""
import json, pathlib, re, sys, threading, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEYS = {}
for line in (ROOT / ".env").read_text().splitlines():
    m = re.match(r"\s*(?:export\s+)?(\w+)=(.*)$", line)
    if m:
        KEYS[m[1]] = m[2].strip().strip("'\"")

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}},
          "required": ["city"], "additionalProperties": False}
DESC = "Look up the current weather in a city."
ASK = "What is 17*23? Then use get_weather to check the weather in Paris."
CHAT_TOOL = [{"type": "function", "function": {"name": "get_weather", "description": DESC, "parameters": SCHEMA}}]
RESP_TOOL = [{"type": "function", "name": "get_weather", "description": DESC, "parameters": SCHEMA}]
ANTH_TOOL = [{"name": "get_weather", "description": DESC, "input_schema": SCHEMA}]


def post(url, headers, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"error": {"message": raw[:300]}}
    except Exception as e:  # network failure or timeout
        return 0, {"error": {"message": repr(e)}}


LOCAL = threading.local()
SAVE = False
RECORDED = ROOT / "Tests/LLMTests/Fixtures/recorded"


def save(name, raw):
    """Keep a raw response body as a test fixture, when --save is given."""
    if SAVE:
        RECORDED.mkdir(parents=True, exist_ok=True)
        (RECORDED / re.sub(r"[^A-Za-z0-9._-]+", "_", name)).write_bytes(raw)


def emit(line):
    LOCAL.lines.append(line)


def report(label, status, body, summary, keep=True):
    if status == 200 and keep:
        save(label + ".json", json.dumps(body, indent=2, ensure_ascii=False).encode())
    err = body.get("error") if isinstance(body, dict) else None
    if status != 200 and not err:
        err = json.dumps(body)  # e.g. Mistral's errors have no "error" member
    if status != 200 or err:
        text = err.get("message") if isinstance(err, dict) else err
        emit(f"{label:58} {status}  {str(text)[:230]}")
    else:
        emit(f"{label:58} {status}  {summary(body)}")


def chat_summary(b):
    c = b["choices"][0]
    m = c["message"]
    return (f"finish={c.get('finish_reason')} text={bool(m.get('content'))} tools={len(m.get('tool_calls') or [])} "
            f"audio={bool(m.get('audio'))} usage={b['usage'].get('completion_tokens')} model={b.get('model')}")


def openai(model):
    h = {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"]}
    base = "https://api.openai.com/v1/"
    msgs = [{"role": "user", "content": ASK}]
    for effort in [None, "none", "low"]:
        body = {"model": model, "messages": msgs, "tools": CHAT_TOOL, "max_completion_tokens": 1500}
        if effort:
            body["reasoning_effort"] = effort
        report(f"chat+tools {model} effort={effort}", *post(base + "chat/completions", h, body), chat_summary)
    for effort in ["none", "low", "max"]:
        body = {"model": model, "input": ASK, "tools": RESP_TOOL, "max_output_tokens": 1500, "store": False,
                "include": ["reasoning.encrypted_content"], "reasoning": {"effort": effort}}
        report(f"responses+tools {model} effort={effort}", *post(base + "responses", h, body),
               lambda b: f"status={b['status']} items={[o['type'] for o in b['output']]} "
                         f"reasoning={b['usage']['output_tokens_details']['reasoning_tokens']}")
    report(f"chat temperature=0.5 {model}", *post(base + "chat/completions", h, {
        "model": model, "messages": [{"role": "user", "content": "Say hi"}], "temperature": 0.5,
        "max_completion_tokens": 300}), chat_summary)


def audio(_):
    h = {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"]}
    base = "https://api.openai.com/v1/"
    # Audio out, then feed that audio back in.
    st, b = post(base + "chat/completions", h, {
        "model": "gpt-audio-1.5", "modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"},
        "messages": [{"role": "user", "content": "Read this sentence aloud exactly: The code word is marmalade."}]})
    report("audio out gpt-audio-1.5", st, b, chat_summary)
    if st == 200:
        clip = b["choices"][0]["message"]["audio"]["data"]
        # The model sometimes refuses to read the line, which would make the audio-in rows meaningless.
        emit(f"{'':58}      said={b['choices'][0]['message']['audio'].get('transcript')!r}")
        part = {"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}}
        content = [part, {"type": "text", "text": "What is the code word in this recording? One word."}]
        for name, url, hh, model in [
            ("openai", base, h, "gpt-audio-1.5"),
            ("openrouter", "https://openrouter.ai/api/v1/",
             {"authorization": "Bearer " + KEYS["OPENROUTER_API_KEY"]}, "google/gemini-3.8-flash")]:
            report(f"audio in {name} {model}", *post(url + "chat/completions", hh, {
                "model": model, "messages": [{"role": "user", "content": content}]}),
                lambda b: repr(b["choices"][0]["message"]["content"])[:80])


def anthropic(model):
    h = {"x-api-key": KEYS["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    url = "https://api.anthropic.com/v1/messages"
    show = lambda b: (f"stop={b['stop_reason']} blocks={[c['type'] for c in b['content']]} "
                      f"signed={[bool(c.get('signature')) for c in b['content'] if c['type'] == 'thinking']}")
    msgs = [{"role": "user", "content": ASK}]
    base = {"model": model, "max_tokens": 3000, "messages": msgs, "tools": ANTH_TOOL}
    for name, extra in [("budget_tokens", {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
                        ("disabled", {"thinking": {"type": "disabled"}}),
                        ("between_tools", {"thinking": {"type": "between_tools"}}),
                        ("tool_choice=any", {"tool_choice": {"type": "any"}}),
                        ("temperature=0.5", {"temperature": 0.5})]:
        report(f"{model} {name}", *post(url, h, {**base, **extra}), show)
    st, b = post(url, h, {**base, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
    report(f"{model} adaptive turn 1", st, b, show)
    calls = [c for c in b.get("content", []) if c["type"] == "tool_use"]
    if not calls:
        return
    results = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": c["id"], "content": "18C, rain"} for c in calls]}
    full = b["content"]
    stripped = [c for c in full if c["type"] != "thinking"]
    for name, content in [("turn 2, thinking kept", full), ("turn 2, thinking DROPPED (today)", stripped)]:
        report(f"{model} {name}", *post(url, h, {**base, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"},
               "messages": msgs + [{"role": "assistant", "content": content}, results]}), show)


def openrouter(model):
    h = {"authorization": "Bearer " + KEYS["OPENROUTER_API_KEY"]}
    url = "https://openrouter.ai/api/v1/chat/completions"
    msgs = [{"role": "user", "content": ASK}]
    body = {"model": model, "messages": msgs, "tools": CHAT_TOOL, "reasoning": {"effort": "low"}, "max_tokens": 2000}
    st, b = post(url, h, body)
    report(f"{model} turn 1", st, b, chat_summary)
    if st != 200 or b.get("error"):
        return
    m = b["choices"][0]["message"]
    emit(f"{'':58}      reasoning_details={[d.get('type') for d in m.get('reasoning_details') or []]}")
    tools = [{"role": "tool", "tool_call_id": c["id"], "content": "18C, rain"} for c in m.get("tool_calls") or []]
    kept = {k: m[k] for k in ("role", "content", "tool_calls", "reasoning_details") if m.get(k) is not None}
    dropped = {k: v for k, v in kept.items() if k != "reasoning_details"}
    for name, a in [("details kept", kept), ("details DROPPED (today)", dropped)]:
        report(f"{model} turn 2, {name}", *post(url, h, {**body, "messages": msgs + [a] + tools}), chat_summary)


def mistral(model):
    h = {"authorization": "Bearer " + KEYS["MISTRAL_API_KEY"]}
    url = "https://api.mistral.ai/v1/chat/completions"

    def show(b):
        c = b["choices"][0]
        content = c["message"].get("content")
        shape = [p.get("type") for p in content] if isinstance(content, list) else type(content).__name__
        return f"finish={c['finish_reason']} content={shape} tools={len(c['message'].get('tool_calls') or [])} usage={b['usage'].get('completion_tokens')}"

    req = urllib.request.Request(f"https://api.mistral.ai/v1/models/{model}", headers=h)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            info = json.load(r)
        emit(f"catalog {model:50} name={info.get('name')} efforts={info.get('reasoning_efforts')} ctx={info.get('max_context_length')}")
    except urllib.error.HTTPError as e:
        emit(f"catalog {model:50} {e.code}")
    msgs = [{"role": "user", "content": ASK}]
    base = {"model": model, "messages": msgs, "tools": CHAT_TOOL, "max_tokens": 2000}
    first = None
    for effort in [None, "none", "low", "medium", "high", "max"]:
        st, b = post(url, h, {**base, **({"reasoning_effort": effort} if effort else {})})
        report(f"{model} effort={effort}", st, b, show)
        if st == 200 and effort == "high":
            first = b["choices"][0]["message"]
    report(f"{model} tool_choice=any", *post(url, h, {**base, "tool_choice": "any"}), show)
    report(f"{model} temperature=0.5", *post(url, h, {**base, "temperature": 0.5}), show)
    if not first or not first.get("tool_calls"):
        return
    results = [{"role": "tool", "tool_call_id": c["id"], "name": "get_weather", "content": "18C, rain"} for c in first["tool_calls"]]
    content = first.get("content")
    text = "".join(p.get("text", "") for p in content) if isinstance(content, list) else content
    for name, kept in [("thinking kept", content), ("thinking DROPPED", text or "")]:
        assistant = {"role": "assistant", "content": kept, "tool_calls": first["tool_calls"]}
        report(f"{model} turn 2, {name}", *post(url, h, {**base, "reasoning_effort": "high", "messages": msgs + [assistant] + results}), show)


HARD = ("Three friends split a bill: Ana paid 2/5, Ben paid 3/7 of the remainder, and Cy paid the last $36. "
        "Work out the total carefully, then call get_weather for Paris.")


def trace(label, status, body, pick):
    """Report how much readable reasoning came back, and how much opaque replay data."""
    def summary(b):
        text, opaque = pick(b)
        return f"readable={len(text or '')} chars, opaque={opaque} chars  {(text or '')[:90]!r}"
    report(label, status, body, summary)


def reasoning(model):
    """What reasoning text is visible, by default and on request, and does it replay?"""
    if model.startswith("claude"):
        h = {"x-api-key": KEYS["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
        url = "https://api.anthropic.com/v1/messages"
        pick = lambda b: ("".join(c.get("thinking", "") for c in b["content"] if c["type"] == "thinking"),
                          sum(len(c.get("signature", "")) for c in b["content"] if c["type"] == "thinking"))
        msgs = [{"role": "user", "content": HARD}]
        for display in [None, "summarized"]:
            body = {"model": model, "max_tokens": 6000, "messages": msgs, "tools": ANTH_TOOL, "output_config": {"effort": "high"},
                    "thinking": {"type": "adaptive", **({"display": display} if display else {})}}
            st, b = post(url, h, body)
            trace(f"{model} display={display}", st, b, pick)
        calls = [c for c in b.get("content", []) if c["type"] == "tool_use"]
        if calls:
            results = [{"type": "tool_result", "tool_use_id": c["id"], "content": "18C, rain"} for c in calls]
            for name, blocks in [("kept", b["content"]), ("reasoning text edited", [
                    {**c, "thinking": "edited"} if c["type"] == "thinking" else c for c in b["content"]])]:
                st2, b2 = post(url, h, {**body, "messages": msgs + [{"role": "assistant", "content": blocks}, {"role": "user", "content": results}]})
                trace(f"{model} turn 2, {name}", st2, b2, pick)
    elif model.startswith("gpt"):
        h = {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"]}
        pick = lambda b: ("".join(p["text"] for o in b["output"] if o["type"] == "reasoning" for p in o["summary"]),
                          sum(len(o.get("encrypted_content") or "") for o in b["output"] if o["type"] == "reasoning"))
        items = [{"role": "user", "content": HARD}]
        for want in [None, "auto"]:
            body = {"model": model, "input": items, "tools": RESP_TOOL, "max_output_tokens": 6000, "store": False,
                    "include": ["reasoning.encrypted_content"], "reasoning": {"effort": "high", **({"summary": want} if want else {})}}
            st, b = post("https://api.openai.com/v1/responses", h, body)
            trace(f"{model} summary={want}", st, b, pick)
        calls = [o for o in b.get("output", []) if o["type"] == "function_call"]
        if calls:
            results = [{"type": "function_call_output", "call_id": c["call_id"], "output": "18C, rain"} for c in calls]
            trace(f"{model} turn 2, kept", *post("https://api.openai.com/v1/responses", h, {**body, "input": items + b["output"] + results}), pick)
    else:
        local = model.startswith("qwen")
        url = "http://localhost:8080/v1/chat/completions" if local else "https://openrouter.ai/api/v1/chat/completions"
        h = {} if local else {"authorization": "Bearer " + KEYS["OPENROUTER_API_KEY"]}
        extra = {"reasoning_effort": "high"} if local else {"reasoning": {"effort": "high"}}
        def pick(b):
            m = b["choices"][0]["message"]
            return (m.get("reasoning_content") or m.get("reasoning"),
                    sum(len(d.get("data") or d.get("signature") or "") for d in m.get("reasoning_details") or []))
        trace(f"{model}", *post(url, h, {"model": model, "messages": [{"role": "user", "content": HARD}], "max_tokens": 6000, **extra}), pick)


def streams(model):
    """Record what Mistral really sends, streamed and not, for the decoder's tests."""
    h = {"authorization": "Bearer " + KEYS["MISTRAL_API_KEY"], "content-type": "application/json"}
    url = "https://api.mistral.ai/v1/chat/completions"
    body = {"model": model, "messages": [{"role": "user", "content": "What is 17*23?"}], "max_tokens": 1500}
    report(f"{model} whole", *post(url, h, body), chat_summary)
    req = urllib.request.Request(url, json.dumps({**body, "stream": True}).encode(), h)
    with urllib.request.urlopen(req, timeout=180) as r:
        raw = r.read()
    save(f"{model} stream.txt", raw)
    shapes = {}
    for line in raw.decode().splitlines():
        if line.startswith("data: {"):
            choices = json.loads(line[6:]).get("choices") or [{}]
            kind = type(choices[0].get("delta", {}).get("content")).__name__
            shapes[kind] = shapes.get(kind, 0) + 1
    emit(f"{model + ' stream':58} 200  content shapes={shapes}")


def responses(model):
    """Record a two-turn tool loop on OpenAI's Responses API, for the coder's tests."""
    h = {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"], "content-type": "application/json"}
    url = "https://api.openai.com/v1/responses"
    items = [{"role": "user", "content": HARD}]
    body = {"model": model, "input": items, "tools": RESP_TOOL, "max_output_tokens": 4000, "store": False,
            "include": ["reasoning.encrypted_content"], "reasoning": {"effort": "medium", "summary": "auto"}}
    show = lambda b: (f"status={b['status']} items={[(o['type'], o.get('phase')) for o in b['output']]} "
                      f"summaries={[len(o['summary']) for o in b['output'] if o['type'] == 'reasoning']} usage={b['usage']}")
    st, b = post(url, h, body)
    report(f"responses {model} turn1", st, b, show)
    results = [{"type": "function_call_output", "call_id": o["call_id"], "output": "18C, rain"}
               for o in b.get("output") or [] if o["type"] == "function_call"]
    if results:
        report(f"responses {model} turn2", *post(url, h, {**body, "input": items + b["output"] + results}), show)
    followup = {**body, "input": items + b["output"] + results} if results else None
    for turn, sent in [("turn1", body), ("turn2", followup)]:
        if not sent:
            continue
        req = urllib.request.Request(url, json.dumps({**sent, "stream": True}).encode(), h)
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read()
        save(f"responses {model} {turn}_stream.txt", raw)
        kinds = {}
        for line in raw.decode().splitlines():
            if line.startswith("event: "):
                kinds[line[7:]] = kinds.get(line[7:], 0) + 1
        emit(f"{'responses ' + model + ' ' + turn + ' stream':58} 200  events={kinds}")


TRIP_TOOL = [{"name": "plan_trip", "description": "Book a trip leg.", "input_schema": {
    "type": "object", "required": ["to", "from", "nights"],
    "properties": {"to": {"type": "string"}, "from": {"type": "string"}, "nights": {"type": "number"}}}}]


def messages(model):
    """Record a two-turn tool loop on Anthropic's Messages API, for the coder's tests."""
    h = {"x-api-key": KEYS["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"}
    url = "https://api.anthropic.com/v1/messages"
    msgs = [{"role": "user", "content": HARD}]
    body = {"model": model, "max_tokens": 6000, "messages": msgs, "tools": ANTH_TOOL, "output_config": {"effort": "high"},
            "thinking": {"type": "adaptive", "display": "summarized"}}
    show = lambda b: (f"stop={b['stop_reason']} details={b.get('stop_details')} blocks={[c['type'] for c in b['content']]} usage={b['usage']}")

    def followup(content, output):
        return [{"role": "assistant", "content": content}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c["id"], "content": output} for c in content if c["type"] == "tool_use"]}]

    st, b = post(url, h, body)
    report(f"messages {model} turn1", st, b, show)
    turns = [("turn1", body)]
    if any(c["type"] == "tool_use" for c in b.get("content", [])):
        turns.append(("turn2", {**body, "messages": msgs + followup(b["content"], "18C, rain")}))
        report(f"messages {model} turn2", *post(url, h, turns[1][1]), show)
    for turn, sent in turns:
        req = urllib.request.Request(url, json.dumps({**sent, "stream": True}).encode(), h)
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read()
        save(f"messages {model} {turn}_stream.txt", raw)
        kinds = {}
        for line in raw.decode().splitlines():
            if line.startswith("data: {"):
                d = json.loads(line[6:])
                kind = d["type"] + ":" + (d.get("delta", {}).get("type") or d.get("content_block", {}).get("type") or "")
                kinds[kind] = kinds.get(kind, 0) + 1
        emit(f"{'messages ' + model + ' ' + turn + ' stream':58} 200  {kinds}")

    # Two tool turns, so that a thinking block follows the tool input that gets reordered.
    trip = {**body, "tools": TRIP_TOOL, "messages": [{"role": "user", "content":
            "Book Lyon to Rome for 2 nights with plan_trip. When that succeeds, work out which of 391 and 397 is "
            "prime, and book Rome to Oslo for as many nights as that prime's last digit. One call at a time."}]}
    for _ in range(2):
        st, b = post(url, h, trip)
        report(f"messages {model} trip", st, b, lambda b: show(b)[:150], keep=False)
        if st != 200 or b["stop_reason"] != "tool_use":
            break
        trip["messages"] = trip["messages"] + followup(b["content"], "Booked.")
    strict = {"block_binding": {"prefix_mismatch_behavior": "error"}}
    flip = lambda c: {**c, "input": dict(reversed(list(c["input"].items())))} if c.get("type") == "tool_use" else c
    flipped = [{**m, "content": [flip(c) for c in m["content"]]} if isinstance(m["content"], list) else m for m in trip["messages"]]
    emit(f"{'':58}      thinking blocks={[[c['type'] for c in m['content']] for m in trip['messages'] if m['role'] == 'assistant']}")
    beta = {**h, "anthropic-beta": "thinking-binding-controls-2026-08-01"}
    for name, history in [("as it came", trip["messages"]), ("input keys reversed", flipped)]:
        report(f"messages {model} strict, {name}", *post(url, beta, {**trip, "messages": history,
               "thinking": {**body["thinking"], **strict}}), lambda b: show(b)[:150], keep=False)


def chat_endpoint(model):
    """URL, headers and effort setting for a Chat Completions model."""
    if model.startswith("qwen"):
        return "http://localhost:8080/v1/chat/completions", {}, {"reasoning_effort": "high"}
    if "/" in model:
        return ("https://openrouter.ai/api/v1/chat/completions", {"authorization": "Bearer " + KEYS["OPENROUTER_API_KEY"]},
                {"reasoning": {"effort": "high"}})
    return ("https://api.mistral.ai/v1/chat/completions", {"authorization": "Bearer " + KEYS["MISTRAL_API_KEY"]},
            {"reasoning_effort": "high"})


def chat(model):
    """Record a two-turn tool loop on Chat Completions, for the coder's tests."""
    url, h, effort = chat_endpoint(model)
    h = {**h, "content-type": "application/json"}
    msgs = [{"role": "user", "content": HARD}]
    body = {"model": model, "messages": msgs, "tools": CHAT_TOOL, "max_tokens": 6000, **effort}

    def show(b):
        c = b["choices"][0]
        m = c["message"]
        content = m.get("content")
        shape = [p.get("type") for p in content] if isinstance(content, list) else type(content).__name__
        return (f"finish={c.get('finish_reason')}/{c.get('native_finish_reason')} content={shape} keys={sorted(m)} "
                f"tools={len(m.get('tool_calls') or [])} details={[d.get('type') for d in m.get('reasoning_details') or []]} usage={b['usage']}")

    st, b = post(url, h, body)
    report(f"chat {model} turn1", st, b, show)
    if st != 200 or b.get("error"):
        return
    turns = [("turn1", body)]
    message = b["choices"][0]["message"]
    if message.get("tool_calls"):
        results = [{"role": "tool", "tool_call_id": c["id"], "content": "18C, rain"} for c in message["tool_calls"]]
        turns.append(("turn2", {**body, "messages": msgs + [message] + results}))
        report(f"chat {model} turn2", *post(url, h, turns[1][1]), show)
    for turn, sent in turns:
        sent = {**sent, "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(url, json.dumps(sent).encode(), h)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            emit(f"{'chat ' + model + ' ' + turn + ' stream':58} {e.code}  {e.read().decode(errors='replace')[:230]}")
            continue
        save(f"chat {model} {turn}_stream.txt", raw)
        kinds = {}
        for line in raw.decode().splitlines():
            if line.startswith("data: {"):
                d = json.loads(line[6:])
                delta = (d.get("choices") or [{}])[0].get("delta") or {}
                for key in [k for k, v in delta.items() if v] + (["usage"] if d.get("usage") else []):
                    kinds[key] = kinds.get(key, 0) + 1
        emit(f"{'chat ' + model + ' ' + turn + ' stream':58} 200  {kinds}")


def png(rgb, size=64):
    """A square of one colour."""
    import struct, zlib
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    rows = (b"\0" + bytes(rgb) * size) * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def pdf(text):
    """A one-page PDF holding one line of text."""
    stream = f"BT /F1 24 Tf 40 100 Td ({text}) Tj ET".encode()
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
               b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
               b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (i, o)
    table = b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"xref\n0 6\n0000000000 65535 f \n" + table + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % len(out)


def media(model):
    """Which shapes of image, PDF and tool result does the server accept, and does the model see them?"""
    import base64
    url, h, _ = chat_endpoint(model)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png((255, 0, 0))).decode()}}
    document = {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64," + base64.b64encode(pdf("The code word is marmalade.")).decode()}}
    text = lambda t: {"type": "text", "text": t}
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "abcdefghi", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}
    ask = {"role": "user", "content": "Call get_weather for Paris, then tell me in one word the colour of the picture it returns."}
    tool = lambda content: {"role": "tool", "tool_call_id": "abcdefghi", "content": content}
    for name, msgs in [
        ("image", [{"role": "user", "content": [image, text("What colour is this? One word.")]}]),
        ("pdf", [{"role": "user", "content": [document, text("What is the code word? One word.")]}]),
        ("tool result as text parts", [ask, call, tool([text("The picture is green.")])]),
        ("image in tool result", [ask, call, tool([text("The picture:"), image])]),
        ("image in user turn after result", [ask, call, tool("The picture follows."), {"role": "user", "content": [image]}]),
    ]:
        report(f"media {model} {name}", *post(url, h, {"model": model, "messages": msgs, "tools": CHAT_TOOL, "max_tokens": 1500}),
               lambda b: repr(b["choices"][0]["message"]["content"])[:150], keep=False)


def clips(_):
    """Which audio each API gives and takes. Records one spoken reply whole and one streamed."""
    import base64
    h = {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"], "content-type": "application/json"}
    chat_url = "https://api.openai.com/v1/chat/completions"
    ask = {"model": "gpt-audio-1.5", "modalities": ["text", "audio"],
           "messages": [{"role": "user", "content": "Count from one to three."}]}
    spoken = {}
    for name, fmt, extra in [("whole.json", "wav", {}), ("mp3", "mp3", {}),
                             ("stream.txt", "pcm16", {"stream": True, "stream_options": {"include_usage": True}})]:
        body = {**ask, "audio": {"voice": "alloy", "format": fmt}, **extra}
        with urllib.request.urlopen(urllib.request.Request(chat_url, json.dumps(body).encode(), h), timeout=90) as r:
            raw = r.read()
        if extra:
            emit(f"streamed: finish_reason given={b'finish_reason\":\"' in raw}")
        else:
            reply = json.loads(raw)["choices"][0]["message"]["audio"]
            spoken[fmt] = reply["data"]
            emit(f"{fmt}: said {reply['transcript']!r}")
        if name != "mp3":
            save("audio_gpt-audio-1.5_" + name, raw)

    question = "Which numbers are spoken in the recording? Only list them."
    call = {"id": "abcdefghi", "name": "f", "arguments": "{}"}
    chat_part = lambda f: {"type": "input_audio", "input_audio": {"data": spoken[f], "format": f}}
    resp_part = lambda f: {"type": "input_audio", "audio_url": f"data:audio/{'mpeg' if f == 'mp3' else f};base64,{spoken[f]}"}
    for model in ["gpt-audio-1.5", "google/gemini-3.8-flash", "mistral-5-flash", "voxtral-small-latest", "mistral-large-2512"]:
        url, hh, _ = (chat_url, h, None) if model.startswith("gpt") else chat_endpoint(model)
        tool = [{"type": "function", "function": {"name": "f", "description": "Play a recording.", "parameters": {"type": "object", "properties": {}}}}]
        for name, msgs in [("user turn", [{"role": "user", "content": [chat_part("mp3"), {"type": "text", "text": question}]}]),
                           ("tool result", [{"role": "user", "content": "Call f. " + question},
                                            {"role": "assistant", "content": None, "tool_calls": [{"id": call["id"], "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                                            {"role": "tool", "tool_call_id": call["id"], "content": [chat_part("wav")]}])]:
            report(f"audio in {model} {name}", *post(url, hh, {"model": model, "messages": msgs, **({"tools": tool} if len(msgs) > 1 else {})}),
                   lambda b: str(b["choices"][0]["message"]["content"])[-110:] + " " + str({k: v for k, v in b["usage"].items() if k.endswith("tokens")}), keep=False)
    for name, items in [("user turn", [{"role": "user", "content": [resp_part("mp3"), {"type": "input_text", "text": question}]}]),
                        ("tool result", [{"role": "user", "content": "Call f. " + question},
                                         {"type": "function_call", "call_id": call["id"], "name": "f", "arguments": "{}"},
                                         {"type": "function_call_output", "call_id": call["id"], "output": [resp_part("wav")]}])]:
        report(f"audio in gpt-6.3-astra {name}", *post("https://api.openai.com/v1/responses", h, {"model": "gpt-6.3-astra", "input": items}),
               lambda b: str([c.get("text") for i in b["output"] for c in i.get("content") or []]), keep=False)


CATALOGS = {
    "anthropic": ("https://api.anthropic.com/v1/models?limit=1000", lambda: {"x-api-key": KEYS["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                  ["claude-opus-5-5", "claude-haiku-5-5", "claude-sonnet-4-6", "claude-opus-4-5-20251101", "claude-haiku-4-5-20251001"]),
    "mistral": ("https://api.mistral.ai/v1/models", lambda: {"authorization": "Bearer " + KEYS["MISTRAL_API_KEY"]},
                ["mistral-5-flash", "mistral-large-2512", "mistral-small-2603", "codestral-2508", "voxtral-small-2507", "voxtral-mini-2602"]),
    "openrouter": ("https://openrouter.ai/api/v1/models", lambda: {"authorization": "Bearer " + KEYS["OPENROUTER_API_KEY"]},
                   ["google/gemini-4-argon", "google/gemini-3.7-flash", "anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-4.5",
                    "openai/gpt-6-luna", "mistralai/mistral-5-flash", "mistralai/mistral-small-24b-instruct-2501"]),
    "openai": ("https://api.openai.com/v1/models", lambda: {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"]},
               ["gpt-6-luna", "gpt-5.5", "gpt-4o-2024-11-20"]),
    "local": ("http://localhost:8080/v1/models", dict, None),
}


def catalog(name):
    """Record chosen entries of a model list, without the bulky members the library doesn't read."""
    url, headers, keep = CATALOGS[name]
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers()), timeout=60) as r:
        listing = json.load(r)
    total = len(listing["data"])
    listing["data"] = [{k: v for k, v in m.items() if k not in ("benchmarks", "pricing", "description")}
                       for m in listing["data"] if keep is None or m["id"] in keep]
    missing = set(keep or []) - {m["id"] for m in listing["data"]}
    emit(f"{total} models, kept {len(listing['data'])}" + (f", MISSING {sorted(missing)}" if missing else ""))
    save(f"catalog_{name}.json", json.dumps(listing, indent=1, ensure_ascii=False).encode())


def understated(model):
    """Things the model's catalog entry leaves out. A 200 means the library mustn't refuse them."""
    import base64
    url, h, _ = chat_endpoint(model)
    key = (lambda e: {"reasoning": {"effort": e}}) if "/" in model else (lambda e: {"reasoning_effort": e})
    document = base64.b64encode(pdf("The code word is marmalade.")).decode()
    file = [{"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64," + document}},
            {"type": "text", "text": "What is the code word? One word."}]
    for name, content, extra in [("effort none", "Say hi.", key("none")), ("effort minimal", "Say hi.", key("minimal")),
                                 ("effort max", "Say hi.", key("max")), ("temperature", "Say hi.", {"temperature": 0.5}),
                                 ("pdf", file, {})]:
        report(f"understated {model} {name}", *post(url, h, {"model": model, "max_tokens": 1000,
               "messages": [{"role": "user", "content": content}], **extra}), chat_summary, keep=False)


TICKET = {"subject": "Payouts failing since Tuesday",
          "body": "Help! My payouts have been failing for 3 days and I have staff to pay."}


def decisions(model):
    """System One everywhere but OpenAI, which has its own format. Saves the JSON-state replies."""
    if "/" in model:
        url, h = "https://openrouter.ai/api/v1/systemone", {"authorization": "Bearer " + KEYS["OPENROUTER_API_KEY"]}
    elif model.startswith("mistral"):
        url, h = "https://api.mistral.ai/v1/systemone", {"authorization": "Bearer " + KEYS["MISTRAL_API_KEY"]}
    elif model.startswith("gpt"):
        url, h = "https://api.openai.com/v1/decisions", {"authorization": "Bearer " + KEYS["OPENAI_API_KEY"]}
    else:
        url, h = "http://localhost:8080/v1/systemone", {}
    team, urgent, anger = "Which team should handle this ticket?", "Does this ticket convey urgency?", "How frustrated is the customer?"
    teams, levels = {"technical": "Bugs, outages", "billing": "Payments, payouts", "sales": None}, ["Calm", "Annoyed", "Furious"]
    if model.startswith("gpt"):
        def body(state, kind="predicate"):
            wrapped = [{"type": "message", "role": "user", "content": [{"type": "input_json", "data": state}]}]
            return {"model": model, "input": state if isinstance(state, str) else wrapped, "questions": [
                {"type": "choice", "name": "team", "instructions": team,
                 "choices": [{"value": k, **({"description": v} if v else {})} for k, v in teams.items()]},
                {"type": kind, "name": "urgent", "instructions": urgent},
                {"type": "score", "name": "anger", "instructions": anger, "levels": [{"label": l} for l in levels]}]}
    else:
        def body(state, kind="noul"):
            return {"state": state, "model": model, "questions": {
                "team": {"type": "choice", "instructions": team, "criteria": teams},
                "urgent": {"type": kind, "instructions": urgent},
                "anger": {"type": "score", "instructions": anger, "criteria": levels}}}
    show = lambda b: json.dumps(b.get("answers"))[:400] + f" usage={b.get('usage')}"
    report(f"decisions_{model}", *post(url, h, body(TICKET)), show)
    report(f"decisions {model} text", *post(url, h, body(TICKET["body"])), show, keep=False)
    report(f"decisions {model} unknown question", *post(url, h, body(TICKET, "vibe")), show, keep=False)
    if model.startswith("mistral"):
        report(f"decisions {model} OpenAI's path", *post(url.replace("systemone", "decisions"), h, body(TICKET)), show, keep=False)


PROBES = {
    "reasoning": (reasoning, ["claude-opus-5-5", "claude-sonnet-5-5", "gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna",
                              "qwen4-35b-a3b", "google/gemini-4-argon", "anthropic/claude-sonnet-5.5"]),
    "openai": (openai, ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.5"]),
    "audio": (audio, ["gpt-audio-1.5"]),
    "anthropic": (anthropic, ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]),
    "openrouter": (openrouter, ["google/gemini-4-argon", "google/gemini-3.8-flash"]),
    "mistral": (mistral, ["mistral-5-flash", "mistral-5-nano", "devstral-latest", "mistral-small-latest", "mistral-medium-latest", "mistral-large-latest"]),
    "messages": (messages, ["claude-opus-5-5", "claude-sonnet-5-5"]),
    "responses": (responses, ["gpt-5.5", "gpt-6.3-astra"]),
    "chat": (chat, ["google/gemini-4-argon", "anthropic/claude-sonnet-5.5", "mistral-5-flash", "qwen4-35b-a3b"]),
    "media": (media, ["qwen4-35b-a3b", "google/gemini-4-argon", "mistral-5-flash"]),
    "clips": (clips, ["all"]),
    "catalog": (catalog, list(CATALOGS)),
    "understated": (understated, ["qwen4-35b-a3b", "google/gemini-4-argon", "anthropic/claude-sonnet-5.5",
                                  "mistralai/mistral-small-24b-instruct-2501"]),
    "decisions": (decisions, ["gpt-6-luna", "typesafe/jev-1.14", "openai/gpt-6-luna-decisions", "qwen4-35b-a3b",
                              "mistral-small-2603"]),
    "streams": (streams, ["mistral-large-4", "mistral-5-flash"]),
}


def run(probe, model):
    LOCAL.lines = []
    try:
        probe(model)
    except Exception as e:  # keep the other models' results
        emit(f"{model}: probe failed: {e!r}")
    return LOCAL.lines


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--save"]
    SAVE = "--save" in sys.argv[1:]
    jobs = [(n, *PROBES[n][:1], m) for n in names or PROBES for m in PROBES[n][1]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (name, _, model), lines in zip(jobs, pool.map(lambda j: run(j[1], j[2]), jobs)):
            print(f"\n## {name} {model}", *lines, sep="\n", flush=True)

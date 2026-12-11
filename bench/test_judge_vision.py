#!/usr/bin/env python3
"""Post-restart checks for an Inkling-2-Mini serve. stdlib only; never prints the API key.
  1. text-only chat          2. image + text chat (generated PNG: red circle on white)
  3. tool call               4. reasoning output            5. (optional) logprobs
Usage: python3 test_judge_vision.py            (BASE defaults to http://127.0.0.1:8000)
Exit code 0 only if every required check passes."""
import base64, json, os, struct, sys, time, urllib.request, urllib.error, zlib

BASE = os.environ.get("BASE", "http://127.0.0.1:8000")
MODEL = os.environ.get("MODEL", "Inkling-2-Mini")
KEY = open(os.path.expanduser(os.environ["API_KEY_FILE"])).read().strip() if os.environ.get("API_KEY_FILE") else ""

def png_red_circle(w=320, h=320):
    rows = []
    cx, cy, r = w / 2, h / 2, w * 0.3
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            inside = (x - cx) ** 2 + (y - cy) ** 2 <= r * r
            row += bytes((220, 20, 20) if inside else (255, 255, 255))
        rows.append(bytes(row))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b""))

def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
        return r, None, time.time() - t
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}", time.time() - t
    except Exception as e:
        return None, f"{type(e).__name__}: {e}", time.time() - t

results = {}
def record(name, ok, detail):
    results[name] = ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

# 1. text-only
r, err, dt = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "In one sentence, what is the capital of France?"}], "max_tokens": 512, "temperature": 0})
if err:
    record("text", False, err)
else:
    m = r["choices"][0]["message"]; c = m.get("content") or ""
    record("text", "paris" in c.lower(), f"{dt:.1f}s finish={r['choices'][0]['finish_reason']} content={c.strip()[:200]!r}")

# 2. image + text
b64 = base64.b64encode(png_red_circle()).decode()
r, err, dt = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What shape and what color is in this image? Answer in a few words."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}], "max_tokens": 512, "temperature": 0})
if err:
    record("image", False, err)
else:
    m = r["choices"][0]["message"]; c = (m.get("content") or "")
    rc = m.get("reasoning_content") or m.get("reasoning") or ""
    ok = "red" in c.lower() and ("circle" in c.lower() or "round" in c.lower() or "disk" in c.lower() or "disc" in c.lower())
    record("image", ok, f"{dt:.1f}s prompt_tokens={r['usage'].get('prompt_tokens')} finish={r['choices'][0]['finish_reason']} content={c.strip()[:200]!r} reasoning_len={len(rc)}")

# 3. tool call
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r, err, dt = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the tool."}],
                                          "tools": tools, "tool_choice": "auto", "max_tokens": 1024, "temperature": 0})
if err:
    record("tool_call", False, err)
else:
    m = r["choices"][0]["message"]; tc = m.get("tool_calls") or []
    names = [t.get("function", {}).get("name") for t in tc]
    record("tool_call", "get_weather" in names and r["choices"][0]["finish_reason"] == "tool_calls",
           f"{dt:.1f}s finish={r['choices'][0]['finish_reason']} calls={[(t['function']['name'], t['function'].get('arguments')) for t in tc]}")

# 4. reasoning
r, err, dt = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Think step by step."}],
                                          "max_tokens": 2048, "temperature": 0})
if err:
    record("reasoning", False, err)
else:
    m = r["choices"][0]["message"]; rc = m.get("reasoning_content") or m.get("reasoning") or ""; c = m.get("content") or ""
    leaked = "<think>" in c or "</think>" in c
    record("reasoning", len(rc) > 0 and not leaked and "0.05" in c, f"{dt:.1f}s reasoning_len={len(rc)} think_tags_in_content={leaked} content_tail={c.strip()[-160:]!r}")

print("SUMMARY", json.dumps(results))
sys.exit(0 if all(results.values()) else 1)

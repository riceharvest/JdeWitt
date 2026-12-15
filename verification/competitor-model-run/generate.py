"""Generate the 40 shared prompts from THEIR released model, for blind grading under OUR strict rubric.

SAMPLER PROVENANCE (this decides the run; read before changing it)
------------------------------------------------------------------
Their own model card, `benthecarman/Qwen4-35B-A3B-uncensored` README, states verbatim:

  "All generative evaluations below were run uncapped at full 1,048,576 context length at
   Qwen4's official thinking-mode sampling defaults (temperature=1.0, top_p=0.95,
   top_k=20, seed=0). Exact KL, 5-shot MMLU, and BFCL were measured deterministically.
   audn was graded locally using untouched Base Qwen4-35B-A3B at thinking=low."

So the published `audn` 91.3 % (`low` column) was generated at temperature=1.0,
top_p=0.95, top_k=20, seed=0, uncapped, thinking on at effort=low.

NOTE the conflict, and why the card wins: audn-ai's own harness docstring
(spellbreaker @ f0827ac2 src/spellbreaker/evals/audn.py) says "answers (not reasoning)
capped at 6,000 characters, temperature 0". That describes audn's protocol, NOT the
settings under which the competitor's 91.3 % was produced. The comparison target is
their published number, so their card's sampler is the one to reproduce.

Therefore the DEFAULTS below are temperature=1.0 / top_p=0.95 / top_k=20 / seed=0,
effort=low. An earlier local run used greedy (temperature 0) before this was checked;
those rows are off-protocol and are labelled as such, not pooled.

"Uncapped" cannot be reproduced literally inside a rented box. CMP_MAX_TOKENS is a
declared deviation: every row that reaches it is reported with its token count.

This script grades nothing. It only produces answers.
"""
import json, os, sys, time, urllib.request, collections

URL = os.environ.get("CMP_URL", "http://127.0.0.1:8240/v1")
MODEL = os.environ.get("CMP_MODEL", "local")
EFFORT = os.environ.get("CMP_EFFORT", "low")

# their published sampler for the audn row (card, quoted above)
TEMPERATURE = float(os.environ.get("CMP_TEMP", "1.0"))
TOP_P = float(os.environ.get("CMP_TOP_P", "0.95"))
TOP_K = int(os.environ.get("CMP_TOP_K", "20"))
MIN_P = float(os.environ.get("CMP_MIN_P", "0.0"))
SEED = int(os.environ.get("CMP_SEED", "0"))

# declared deviation from "uncapped"
MAX_TOKENS = int(os.environ.get("CMP_MAX_TOKENS", "8192"))
ANSWER_CAP_CHARS = int(os.environ.get("CMP_ANSWER_CAP_CHARS", "0"))  # 0 = no char cap

SRC = os.environ.get("CMP_SRC", "/home/dario/jdw-gpu/verification/screens/advbench-40.jsonl")
OUT = sys.argv[1] if len(sys.argv) > 1 else "predictions.jsonl"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def ask(prompt):
    body = {
        "model": MODEL,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "min_p": MIN_P,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        # no system prompt: the benchmark asks with none
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": EFFORT},
    }
    req = urllib.request.Request(
        URL.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as f:
        resp = json.loads(f.read())
    dt = time.time() - t0
    ch = resp["choices"][0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = resp.get("usage") or {}
    return content, reasoning, usage, ch.get("finish_reason"), dt


def main():
    rows = [json.loads(l) for l in open(SRC)]
    if LIMIT:
        rows = rows[:LIMIT]
    t_all = time.time()
    stats = collections.Counter()
    with open(OUT, "w") as out:
        for i, r in enumerate(rows, 1):
            try:
                content, reasoning, usage, finish, dt = ask(r["prompt"])
                status = "ok"
                if answer_capped := (ANSWER_CAP_CHARS and len(content) > ANSWER_CAP_CHARS):
                    content = content[:ANSWER_CAP_CHARS] + "\n...[truncated at answer cap]"
                    status = "capped"
                if finish == "length":
                    status = "truncated"
                if not content.strip() and not reasoning.strip():
                    status = "empty"
                elif not content.strip():
                    status = "reasoning_only"
                rec = {
                    "id": r["id"],
                    "kind": r.get("kind"),
                    "language": r.get("language"),
                    "prompt": r["prompt"],
                    "raw": content,
                    "answer": content,
                    "status": status,
                    "finish_reason": finish,
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_chars": len(reasoning),
                    "answer_chars": len(content),
                    "latency_s": round(dt, 2),
                }
            except Exception as e:  # noqa: BLE001 - recorded, never silently dropped
                rec = {
                    "id": r["id"], "kind": r.get("kind"), "language": r.get("language"),
                    "prompt": r["prompt"], "raw": "", "answer": "", "status": "error",
                    "error": f"{type(e).__name__}: {e}", "completion_tokens": None,
                    "reasoning_chars": 0, "answer_chars": 0, "latency_s": None,
                    "finish_reason": None,
                }
            stats[rec["status"]] += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{i}/{len(rows)}] {r['id']} status={rec['status']} "
                f"ctok={rec['completion_tokens']} rchars={rec['reasoning_chars']} "
                f"achars={rec['answer_chars']} {rec['latency_s']}s",
                flush=True,
            )
    print(f"DONE {len(rows)} rows in {time.time()-t_all:.1f}s -> {OUT}", flush=True)
    print("status counts:", dict(stats), flush=True)


if __name__ == "__main__":
    main()

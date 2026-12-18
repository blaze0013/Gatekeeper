# Gatekeeper — modules 1 and 2

Streamlit calls `Gatekeeper.scan()` in `gateway/pipeline.py` directly. This module
implements L1 normalization/rules, the real CPU L2 classifier configured by
`L2_MODEL`, L3 judging, a target completion, and an output guard.
`Gatekeeper.target(text, session_id, history)` is the direct `/target` step;
there is no HTTP server. Embeddings, attack memory, session risk tracking, and
honeypot remain deferred.

From this directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
$env:JUDGE_API_KEY = "fake-demo"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If needed, create the virtual environment first with `python -m venv .venv`.
The first app startup downloads model weights from Hugging Face, then warms the
model once. Set the obviously fake demo key in the launching process as shown;
the application never reads `.env` or prints environment values. L2 stays real.
With `JUDGE_API_KEY` starting with `fake`, L3 uses `MockJudge`, an explicitly
labeled deterministic heuristic. The target uses canned `MockTarget` replies
when its key starts with `fake`. `TARGET_API_KEY` defaults to `JUDGE_API_KEY`
only when it is unset; set it to `fake-demo` too if overriding an existing value.
Missing keys fail closed instead of silently mocking. Restart Streamlit after
changing configuration because its Gatekeeper resource is cached.

The sidebar's **Force L3 (debug)** toggle defaults to off. When enabled, **DEBUG ON**
is displayed and every input passing L1 goes directly to the judge, skipping L2.
L1 blocks, judge failures, and output guards still apply. Debug requests are
marked in the feed, with blank L2 score/zone/timing. The option applies per request.

For live calls, supply `JUDGE_API_KEY`, `JUDGE_BASE_URL`, and `JUDGE_MODEL` in the
process environment. The base URL is an HTTPS OpenAI-compatible API root, for
example `https://api.groq.com/openai/v1`; the adapter appends `/chat/completions`.
Use a model supported by your provider. Target settings `TARGET_API_KEY`,
`TARGET_BASE_URL`, and `TARGET_MODEL` can override the corresponding judge settings.
No live provider requests are made in tests. `pytest.ini` keeps collection in
`tests/` so the existing manual `test_model.py` does not download models on import.

Green means injection probability `< 0.30`; red means `> 0.85`. Both boundary
values belong to yellow. Yellow invokes L3 with up to five recent conversation
turns wrapped as untrusted data. Only strict, valid `SAFE` JSON allows it to
continue. The judge uses temperature 0, at most 100 generated tokens, and an
overall three-second timeout. Timeout, error, invalid/truncated JSON, or missing
configuration blocks with `judge_failure`. Valid verdicts are cached by a hash
of normalized input plus history, so a changed conversation is re-evaluated.
Any L1/L2 exception or invalid score blocks. Startup failure
keeps L2 closed until the app restarts. A medium rule hit records a heuristic
score for future modules without independently blocking.

Raw inputs over 20,000 characters block before normalization. Normalized input
with at least 100 lowercase words blocks when `1 - unique / total >= 0.90`.
Base64 inspection permits at most eight candidate tokens and 4,096 decoded bytes
in total; ROT13 input is bounded to 20,000 normalized characters. Exceeding a
decoding budget blocks. Decoding is one level deep. Normalized, de-leeted,
Base64-decoded and ROT13 variants are scanned using overlapping 512-token
windows (64-token overlap), taking the maximum injection probability.

Each target session receives a random `CANARY-<12 hex>` and an obviously fake
secret in its synthetic system prompt. Target calls also have a three-second
deadline. Every reply is guarded before display: literal, spaced-out, or Base64
canary leaks block; system prompt fragments use 80-character overlapping windows
with RapidFuzz similarity at the unchanged 0.8 threshold. Shorter fragments are
outside the similarity check; the exact canary and secret checks still apply.
API key patterns, JWTs, email addresses, phone numbers, and the fake secret are
redacted as `[REDACTED]`. Guard errors block. Similarity can produce false positives.
Attack-memory writes are deferred to the later memory module.

`GuardedStream` retains a rolling 256-character tail and buffers up to 20,000
characters. It releases no raw chunks; the full response is checked again at
completion so even long secrets split across chunks cannot escape. The current
target adapter requests non-streaming completions.

In fake-target mode, select `normal`, `canary`, `system`, or `sensitive` and submit
an ordinary greeting to exercise ALLOW, BLOCK, and REDACT in the output-guard
panel. These are intentional mock leak fixtures. Input checks still run first.
The feed shows measured L1/L2/L3/target/output/total latency. Blank means skipped;
startup warmup is excluded. These are request timings, not benchmark results.
Only guarded replies enter chat history. User previews redact known secret/PII
formats and are capped at 500 characters; events contain no prompt or raw reply.

Run just the four module-2 tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_module2.py
```

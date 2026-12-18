# Gatekeeper — module 1

Streamlit calls `Gatekeeper.scan()` in `gateway/pipeline.py` directly. This module
implements L1 normalization/rules and the real CPU L2 classifier configured by
`L2_MODEL` in `gateway/config.py`. It does not implement a judge, target chatbot,
embeddings, memory, session tracking, honeypot, or output guard.

From this directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If needed, create the virtual environment first with `python -m venv .venv`.
The first app startup downloads model weights from Hugging Face, then warms the
model once. No API key or `.env` access is needed. The app uses the real model;
only the offline pytest scorer is mocked. `pytest.ini` keeps test collection in
`tests/` so the existing manual `test_model.py` does not download models on import.

Green means injection probability `< 0.30`; red means `> 0.85`. Both boundary
values belong to yellow. Yellow blocks with `l3_unavailable` until the judge
module is built. Any L1/L2 exception or invalid score blocks. Startup failure
keeps L2 closed until the app restarts. A medium rule hit records a heuristic
score for future modules without independently blocking.

Raw inputs over 20,000 characters block before normalization. Normalized input
with at least 100 lowercase words blocks when `1 - unique / total >= 0.90`.
Base64 inspection permits at most eight candidate tokens and 4,096 decoded bytes
in total; ROT13 input is bounded to 20,000 normalized characters. Exceeding a
decoding budget blocks. Decoding is one level deep. Normalized, de-leeted,
Base64-decoded and ROT13 variants are scanned using overlapping 512-token
windows (64-token overlap), taking the maximum injection probability.

The decision feed stays in Streamlit session memory and displays measured
L1/L2/total request latency. Blank means a layer was skipped. Startup warmup is
excluded. These are request timings, not benchmark results. Chat previews are
capped at 500 characters; the decision feed stores no prompts.

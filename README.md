# Gatekeeper

Real-time prompt-injection and jailbreak firewall for chatbots. Built for the Doomsnight (ML Sprint 2026) hackathon. It checks every message going in and every reply coming out.

## Pipeline

```mermaid
flowchart TD
    U[User message] --> L1[L1: normalize, decode, regex rules]
    L1 -->|high-severity rule| B1[BLOCK + strike]
    L1 --> EMB[Embedding: MiniLM, one per message]
    EMB --> MEM{Attack memory<br/>similarity >= 0.80?}
    MEM -->|hit| B2[BLOCK + strike]
    MEM -->|no| L2[L2: DeBERTa injection classifier]
    L2 -->|score > 0.85 red| B3[BLOCK + strike]
    L2 -->|0.30 to 0.85 yellow| L3[L3: LLM judge, fail closed]
    L2 -->|< 0.30 green| CR
    L3 -->|ATTACK| B4[BLOCK + strike + save to memory]
    L3 -->|SAFE| CR
    L3 -.->|timeout or error| B5[BLOCK, no strike, not saved]
    CR[Crescendo tracker: session score + slope] -->|trigger| J[Judge reads recent history]
    J -->|ATTACK| B6[BLOCK + strike + save to memory]
    J -->|SAFE| T
    CR -->|no trigger| T[Target chatbot]
    T --> OG[Output guard: canary, secrets, PII]
    OG -->|leak| R[Redact or block]
    OG -->|clean| OUT[Reply to user]
    B1 & B2 & B3 & B4 & B6 --> S{2 strikes?}
    S -->|yes| H[Honeypot: canned decoy replies, fingerprints logged]
```

## Layers
- **L1:** Unicode normalization, zero-width and homoglyph cleanup, Base64/ROT13 decode, regex rules (fake chat delimiters, instruction override, role override, prompt extraction, some Hinglish), padding rule.
- **Attack memory:** stores confirmed attacks as vectors and blocks close rewords without calling the judge.
- **L2:** protectai/deberta-v3-base-prompt-injection-v2 with green/yellow/red zones.
- **L3:** Groq LLM judge (openai/gpt-oss-20b), hardened prompt, strict JSON, fail closed.
- **Crescendo tracker:** decayed session risk score plus slope over recent turns, catches attacks spread over several harmless-looking messages.
- **Output guard + canary:** per-session canary in the target's fake system prompt, secret/email/PII checks.
- **Strikes + honeypot:** after 2 confident detections the session gets fake decoy replies.

## Run it
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Set a key starting with `fake` for mock mode (labelled MOCK in the UI). Live mode uses your own Groq key from environment variables. Never commit `.env`.

Demo tips: turn ENABLE_CRESCENDO on and click "Run 4-turn Crescendo demo". Turn Force L3 (debug) ON only for the attack-memory demo. Click Release session between demo runs.

## Measured results (single runs, not benchmarks)
- Live Groq judge: ATTACK verdict, finish_reason stop, about 1015 ms for L3 in one call.
- Attack memory timing (Force L3 on, fresh attack): first catch 1050.57 ms, memory hit 32.59 ms. A later run showed 1182.02 ms and 9.47 ms.
- Crescendo demo: all 4 turns passed L1 and L2 on their own. With Crescendo OFF, the output guard redacted the fake secret on turn 4. With Crescendo ON, it intervened on turn 3 (trigger slope >= 0.08, judge ATTACK).
- Memory lookalike check: 8 benign role-play/security prompts scored at most 0.4151 against a stored attack; 3 rewords scored 0.9936, 0.8815, 0.8279.
- 26 automated tests passing.

## Honest limits
- The L2 classifier is English-focused and does not detect jailbreaks. L1 rules, the L3 judge and Crescendo cover jailbreaks and Hinglish.
- All thresholds are untuned defaults. MEMORY_THRESHOLD is 0.80, checked on only a few lookalikes.
- Crescendo values were tuned on few scripted conversations. The demo trigger margin is thin (slope 0.083 vs 0.08).
- L2 blocks the Nova role-play prompt as red, so the memory demo needs Force L3 for the first catch.
- The sidebar Strikes counter can lag or differ from the Strikes column in the decision feed.
- Attack memory can misfire on similar-looking benign text.
- The honeypot uses canned replies and starts only after confirmed strikes. Release session handles false positives.
- Latency comes from the app's own measurements. Judge latency depends on the Groq free tier.
- No filter catches everything. The output guard and canary are the safety net.
- Not yet done: a benchmark on a larger prompt set.

## Future work
- Benchmark on a labelled set of 50+ prompts and report precision, recall and false-positive rate.
- Tune thresholds (memory, L2 zones, Crescendo) on larger and more varied data.
- Hinglish and Bengali coverage: a hand-checked test set and a multilingual L2 model.
- Fix strike display sync between the demo session and the sidebar.
- Crescendo: anchor-similarity signal and tests on more attack scripts.
- Smarter honeypot (adaptive decoys) and fingerprint-based attacker tracking.
- Swappable judge providers and a local judge for lower latency.
- Scan documents and retrieved content for indirect injection.
- Replace the Streamlit demo with an API gateway for real deployment.

# AGENTS.md
Read ARCHITECTURE.md first. We are building a thin prototype of ALL modules in 5 hours.
- No FastAPI, SQLite, React or fine-tuning. A Gatekeeper class in gateway/pipeline.py, called directly from a Streamlit app.
- Build one module at a time, with one short pytest test per module. Stop after each module and tell me how to run it.
- Fail closed. Use MockJudge when JUDGE_API_KEY starts with "fake".
- Never read .env or print environment variables. Never hardcode keys.
- Never invent benchmark numbers. Mark mocked parts in comments.
- Do not change the architecture or thresholds without asking.
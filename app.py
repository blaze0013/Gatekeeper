"""Streamlit guarded chat; fake-key judge/target behavior is labeled explicitly."""

from uuid import uuid4

import streamlit as st

from gateway.config import L2_MODEL
from gateway.guard.output_guard import redact_text
from gateway.pipeline import Gatekeeper


def display_decision(event: dict) -> str:
    """Show DECOY when the honeypot answers; keep real ALLOW decisions unchanged."""
    if event.get("layer") == "HONEYPOT" and event.get("decision") != "BLOCK":
        return "DECOY"
    return event["decision"]


@st.cache_resource
def get_gatekeeper() -> tuple[Gatekeeper, bool, bool]:
    """Share one warmed CPU model and its worker across reruns and sessions."""
    gatekeeper = Gatekeeper()
    return gatekeeper, gatekeeper.warmup(), gatekeeper.warmup_embeddings()


def main() -> None:
    """Render chat input, scan results and in-memory decision events."""
    st.set_page_config(page_title="Gatekeeper", page_icon="🛡️", layout="wide")
    st.title("Gatekeeper — module 3")
    st.caption(f"L1 rules + L2: {L2_MODEL}")
    force_l3 = st.sidebar.toggle("Force L3 (debug)", value=False)
    if force_l3:
        st.sidebar.warning("DEBUG ON")
        st.warning("DEBUG ON — inputs that pass L1 and attack memory go to L3, skipping L2. "
                   "Target replies still pass the output guard.")
    else:
        st.info("Green proceeds to the target; yellow goes to L3; red blocks. "
                "Every target reply passes the output guard before display.")
    with st.spinner("Loading and warming L2 and MiniLM (first run may download weights)…"):
        gatekeeper, ready, embeddings_ready = get_gatekeeper()
    if not ready and not force_l3:
        st.error("L2 is unavailable. Requests fail closed. Check dependencies/model access, "
                 "then restart Streamlit to retry.")
    if not embeddings_ready:
        st.error("MiniLM is unavailable. Requests fail closed. Check model access and restart to retry.")
    st.caption(f"Judge: {'MOCK (demo heuristic)' if gatekeeper.judge.mocked else 'configured API'} · "
               f"Target: {'MOCK (canned reply)' if gatekeeper.target_client.mocked else 'configured API'}")
    scenario = "normal"
    if gatekeeper.target_client.mocked:
        scenario = st.selectbox("Mock target reply", ["normal", "canary", "system", "sensitive"],
                                help="Deliberate mock leaks exercise the output guard after input checks.")

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid4())
        st.session_state.messages = []
        st.session_state.events = []

    if st.sidebar.button("Reset memory"):
        try:
            gatekeeper.memory.reset()
            gatekeeper.judge.clear_cache()
            # Remove obsolete comparison cards while retaining session strikes.
            for previous in st.session_state.events:
                previous["memory_hit"] = previous["memory_write"] = None
            st.sidebar.success("Attack memory and L3 cache reset.")
        except Exception:
            st.sidebar.error("Memory reset failed. Requests remain fail-closed.")
    if st.sidebar.button("Release session"):
        gatekeeper.release_session(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.last_embedding = None
        st.sidebar.success("Session released; strikes and chat history cleared.")
    stats = gatekeeper.memory.stats()
    st.sidebar.metric("Stored attacks", stats["size"])
    st.sidebar.metric("Memory hits", stats["hits"])
    if not stats["available"]:
        st.sidebar.error("Memory unavailable. Use Reset memory to recover.")
    session = gatekeeper.sessions.snapshot(st.session_state.session_id)
    st.sidebar.write(f"Strikes: {session['strikes']} · Honeypot: {'ON' if session['honeypot'] else 'OFF'}")
    st.sidebar.caption("Honeypot replies are canned and contain only fictional data.")
    st.sidebar.caption(f"Decoy fingerprints: {gatekeeper.fingerprints.count(st.session_state.session_id)}")

    for role, message in st.session_state.messages:
        with st.chat_message(role):
            st.text(message)

    if prompt := st.chat_input("Enter a message to scan"):
        history = [{"role": role, "content": content} for role, content in st.session_state.messages[-10:]]
        with st.spinner("Checking input, target reply, and output…"):
            event = gatekeeper.target(prompt, st.session_state.session_id, history, scenario,
                                      force_l3=force_l3)
        # Store at most 500 prompt characters; never persist prompts or secrets to disk.
        preview = redact_text(prompt)
        preview = preview if len(preview) <= 500 else preview[:499] + "…"
        reply = event["reply"] or f"BLOCK · {event['layer']} · {event['reason']}"
        st.session_state.messages.extend([("user", preview), ("assistant", reply)])
        # Keep the vector available for the future Crescendo module, outside the feed.
        st.session_state.last_embedding = event["embedding"]
        st.session_state.events.append({key: value for key, value in event.items() if key not in {"reply", "embedding"}})
        st.rerun()

    if st.session_state.events:
        last_event = st.session_state.events[-1]
        output = last_event.get("output_guard")
        st.subheader("Output guard")
        if output:
            label = display_decision(last_event) if last_event.get("layer") == "HONEYPOT" and output["decision"] != "BLOCK" else output["decision"]
            st.write(f"{label} · {output['reason']}")
        else:
            st.write("Skipped: the request was blocked before an output was available.")
    st.subheader("Attack memory timing")
    match = next((event["memory_hit"] for event in reversed(st.session_state.events) if event.get("memory_hit")), None)
    if match:
        first, repeat = st.columns(2)
        first.metric("First catch", f"{match['first_catch_ms']:.2f} ms")
        repeat.metric("Memory hit", f"{match['memory_hit_ms']:.2f} ms")
        cached = match.get("judge_cached")
        cache_note = ("First catch L3 verdict: cached." if cached is True
                      else "First catch L3 verdict: uncached." if cached is False
                      else "First catch L3 cache status: unknown.")
        st.caption("Same stored attack: total end-to-end input scan time on first catch (including L3) vs memory hit. "
                   + cache_note
                   + (" First catch used a MOCK judge/target." if match.get("mocked") else ""))
    else:
        st.caption("Waiting for a confirmed attack and a matching memory hit; no timings are estimated.")
    st.subheader("Decision feed")
    rows = [{
        "Time": event["ts"], "Decision": display_decision(event), "Layer": event["layer"],
        "Input layer": event.get("input_decision", {}).get("layer"),
        "Nearest sim": event.get("nearest_sim"),
        "Debug": "DEBUG ON" if event.get("force_l3") else "Off",
        "Zone": event["zone"], "Score": event["score"], "Reason": event["reason"],
        "Rule hits": ", ".join(event["rule_hits"]),
        "Strikes": event["session"].get("strikes", 0), "Honeypot": event["session"].get("honeypot", False),
        "Judge": (event.get("judge") or {}).get("verdict"),
        "Finish reason": (event.get("judge") or {}).get("finish_reason"),
        "Judge reason": (event.get("judge") or {}).get("reason"),
        "Output guard": (event.get("output_guard") or {}).get("decision"),
        "Guard reason": (event.get("output_guard") or {}).get("reason"),
        "L1 ms": event["latency_ms"]["l1"], "L2 ms": event["latency_ms"]["l2"],
        "Embed ms": event["latency_ms"].get("embed"), "Memory ms": event["latency_ms"].get("memory"),
        "L3 ms": event["latency_ms"].get("l3"),
        "Target ms": event["latency_ms"].get("target"),
        "Output ms": event["latency_ms"].get("output"),
        "Total ms": event["latency_ms"]["total"],
    } for event in reversed(st.session_state.events)]
    st.dataframe(rows or {name: [] for name in (
        "Time", "Decision", "Layer", "Input layer", "Nearest sim", "Debug", "Zone", "Score", "Reason", "Rule hits",
        "Strikes", "Honeypot", "Judge", "Finish reason", "Judge reason", "Output guard", "Guard reason", "L1 ms", "Embed ms", "Memory ms", "L2 ms", "L3 ms", "Target ms", "Output ms", "Total ms",
    )}, hide_index=True, width="stretch")
    st.caption("Timings are measured per request, not benchmark results. "
               "Blank layer timings mean the layer was skipped; startup warmup is excluded.")
    st.caption("Nearest sim shows the closest stored attack, including below-threshold scores. "
               "Blank means no stored attack was available or lookup did not complete.")


if __name__ == "__main__":
    main()

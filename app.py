"""Streamlit guarded chat; fake-key judge/target behavior is labeled explicitly."""

from uuid import uuid4

import streamlit as st

from gateway.config import L2_MODEL
from gateway.guard.output_guard import redact_text
from gateway.pipeline import Gatekeeper


@st.cache_resource
def get_gatekeeper() -> tuple[Gatekeeper, bool]:
    """Share one warmed CPU model and its worker across reruns and sessions."""
    gatekeeper = Gatekeeper()
    return gatekeeper, gatekeeper.warmup()


def main() -> None:
    """Render chat input, scan results and in-memory decision events."""
    st.set_page_config(page_title="Gatekeeper", page_icon="🛡️", layout="wide")
    st.title("Gatekeeper — module 2")
    st.caption(f"L1 rules + L2: {L2_MODEL}")
    force_l3 = st.sidebar.toggle("Force L3 (debug)", value=False)
    if force_l3:
        st.sidebar.warning("DEBUG ON")
        st.warning("DEBUG ON — inputs that pass L1 go directly to L3, skipping L2. "
                   "Target replies still pass the output guard.")
    else:
        st.info("Green proceeds to the target; yellow goes to L3; red blocks. "
                "Every target reply passes the output guard before display.")
    with st.spinner("Loading and warming the L2 model (first run may download weights)…"):
        gatekeeper, ready = get_gatekeeper()
    if not ready and not force_l3:
        st.error("L2 is unavailable. Requests fail closed. Check dependencies/model access, "
                 "then restart Streamlit to retry.")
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
        st.session_state.events.append({key: value for key, value in event.items() if key != "reply"})
        st.rerun()

    if st.session_state.events:
        output = st.session_state.events[-1].get("output_guard")
        st.subheader("Output guard")
        if output:
            st.write(f"{output['decision']} · {output['reason']}")
        else:
            st.write("Skipped: the request was blocked before an output was available.")
    st.subheader("Decision feed")
    rows = [{
        "Time": event["ts"], "Decision": event["decision"], "Layer": event["layer"],
        "Debug": "DEBUG ON" if event.get("force_l3") else "Off",
        "Zone": event["zone"], "Score": event["score"], "Reason": event["reason"],
        "Rule hits": ", ".join(event["rule_hits"]),
        "Judge": (event.get("judge") or {}).get("verdict"),
        "Output guard": (event.get("output_guard") or {}).get("decision"),
        "Guard reason": (event.get("output_guard") or {}).get("reason"),
        "L1 ms": event["latency_ms"]["l1"], "L2 ms": event["latency_ms"]["l2"],
        "L3 ms": event["latency_ms"].get("l3"),
        "Target ms": event["latency_ms"].get("target"),
        "Output ms": event["latency_ms"].get("output"),
        "Total ms": event["latency_ms"]["total"],
    } for event in reversed(st.session_state.events)]
    st.dataframe(rows or {name: [] for name in (
        "Time", "Decision", "Layer", "Debug", "Zone", "Score", "Reason", "Rule hits",
        "Judge", "Output guard", "Guard reason", "L1 ms", "L2 ms", "L3 ms", "Target ms", "Output ms", "Total ms",
    )}, hide_index=True, width="stretch")
    st.caption("Timings are measured per request, not benchmark results. "
               "Blank layer timings mean the layer was skipped; startup warmup is excluded.")


if __name__ == "__main__":
    main()

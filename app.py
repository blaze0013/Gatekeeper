"""Streamlit scan shell for module 1; no target chatbot or judge is mocked."""

from uuid import uuid4

import streamlit as st

from gateway.config import L2_MODEL
from gateway.pipeline import Gatekeeper


@st.cache_resource
def get_gatekeeper() -> tuple[Gatekeeper, bool]:
    """Share one warmed CPU model and its worker across reruns and sessions."""
    gatekeeper = Gatekeeper()
    return gatekeeper, gatekeeper.warmup()


def main() -> None:
    """Render chat input, scan results and in-memory decision events."""
    st.set_page_config(page_title="Gatekeeper", page_icon="🛡️", layout="wide")
    st.title("Gatekeeper — module 1")
    st.caption(f"L1 rules + L2: {L2_MODEL}")
    st.info("Scan playground only. Green passes these checks; red blocks. "
            "Yellow blocks until L3 is implemented. No chatbot reply is generated.")
    with st.spinner("Loading and warming the L2 model (first run may download weights)…"):
        gatekeeper, ready = get_gatekeeper()
    if not ready:
        st.error("L2 is unavailable. Requests fail closed. Check dependencies/model access, "
                 "then restart Streamlit to retry.")

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid4())
        st.session_state.messages = []
        st.session_state.events = []

    for role, message in st.session_state.messages:
        with st.chat_message(role):
            st.text(message)

    if prompt := st.chat_input("Enter a message to scan"):
        with st.spinner("Scanning…"):
            event = gatekeeper.scan(prompt, st.session_state.session_id)
        # Store at most 500 prompt characters; never persist prompts or secrets to disk.
        preview = prompt if len(prompt) <= 500 else prompt[:499] + "…"
        reply = f"{event['decision']} · {event['layer']} · {event['reason']}"
        st.session_state.messages.extend([("user", preview), ("assistant", reply)])
        st.session_state.events.append(event)
        st.rerun()

    st.subheader("Decision feed")
    rows = [{
        "Time": event["ts"], "Decision": event["decision"], "Layer": event["layer"],
        "Zone": event["zone"], "Score": event["score"], "Reason": event["reason"],
        "Rule hits": ", ".join(event["rule_hits"]),
        "L1 ms": event["latency_ms"]["l1"], "L2 ms": event["latency_ms"]["l2"],
        "Total ms": event["latency_ms"]["total"],
    } for event in reversed(st.session_state.events)]
    st.dataframe(rows or {name: [] for name in (
        "Time", "Decision", "Layer", "Zone", "Score", "Reason", "Rule hits",
        "L1 ms", "L2 ms", "Total ms",
    )}, hide_index=True, width="stretch")
    st.caption("Timings are measured per request, not benchmark results. "
               "Blank layer timings mean the layer was skipped; startup warmup is excluded.")


if __name__ == "__main__":
    main()

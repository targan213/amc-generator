"""Streamlit review tool for inspecting generated problems."""
import json
from pathlib import Path

import streamlit as st

BANK = Path(__file__).resolve().parents[1] / "data" / "generated" / "question_bank.jsonl"

st.set_page_config(page_title="AMC Problem Reviewer", layout="wide")
st.title("AMC Problem Reviewer")

if not BANK.exists():
    st.warning("No question bank found. Run `scripts/generate_bank.py` first.")
    st.stop()

problems = [json.loads(line) for line in BANK.read_text().splitlines() if line.strip()]

idx = st.slider("Problem", 1, len(problems), 1) - 1
p = problems[idx]

st.subheader(f"Problem {idx + 1} — {p.get('difficulty', 'unknown')}")
st.markdown(p["statement"])

if p.get("answer_choices"):
    for label, choice in zip("ABCDE", p["answer_choices"]):
        st.markdown(f"**{label}.** {choice}")

with st.expander("Answer & Solution"):
    st.markdown(f"**Answer:** {p['answer']}")
    st.markdown(p.get("solution", ""))

st.caption(f"Topics: {', '.join(p.get('topics', []))}")

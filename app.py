"""Streamlit interface. Run:  streamlit run app.py
Add ?debug=1 to the URL to see the extraction output and every LLM call."""
import json

import streamlit as st

from pipeline import Session, list_sessions

st.set_page_config(page_title="Your story", page_icon="📝")
debug = st.query_params.get("debug") == "1"

# Each session is saved to outputs/ after every step, and its id is kept in the URL
# (?session=...), so refreshing the page or reopening the link continues the same chat.


def restart():
    st.session_state.s = Session()
    st.session_state.saved = None
    st.query_params["session"] = st.session_state.s.id


def resume(session_id):
    loaded = Session.load(session_id)
    if loaded is None:
        return False
    st.session_state.s = loaded
    st.session_state.saved = None
    st.query_params["session"] = loaded.id
    return True


if "s" not in st.session_state:
    if not (st.query_params.get("session") and resume(st.query_params["session"])):
        restart()
elif not isinstance(st.session_state.s, Session):
    # pipeline.py was edited while the app was running: keep the chat, use the new code.
    fresh = Session.__new__(Session)
    fresh.__dict__.update(st.session_state.s.__dict__)
    st.session_state.s = fresh
s: Session = st.session_state.s

st.title("Your story")

if debug:
    with st.sidebar:
        st.caption(f"Stage: {s.stage} · turns: {s.participant_turns()} · session {s.id}")
        if st.button("Restart"):
            restart(); st.rerun()
        with st.expander("Resume a saved session"):
            for sid, stage, started, turns in list_sessions():
                if sid != s.id and st.button(f"{started} · {stage} · {turns} turns", key=f"resume_{sid}"):
                    resume(sid); st.rerun()
        if s.extracted:
            st.subheader("Extraction")
            st.json(s.extracted)
            st.subheader("Answers given to the narrative prompt")
            st.code(s.answers)
        with st.expander("LLM call log"):
            for c in s.log:
                st.markdown(f"**{c['step']}**")
                st.code(c["output"] if isinstance(c["output"], str) else json.dumps(c["output"], indent=2))

# ---- 1. conversation
for m in s.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if s.stage == "collection":
    if text := st.chat_input("Type your answer"):
        with st.spinner("..."):
            s.user_turn(text)
        st.rerun()

# ---- 2 + 3. extraction and stories
if s.stage == "stories" and not s.stories:
    with st.spinner("Writing your story..."):
        s.extract()
        s.build_stories()
    st.rerun()

if s.stage == "stories" and s.stories:
    st.divider()
    st.subheader("Pick the version that fits best")
    st.write("Each version uses your answers in a different voice. Pick the one that best "
             "captures what you wanted to say and sounds most like you.")
    for name, story in s.stories.items():
        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.write(story)
            if st.button(f"Choose {name}", key=f"choose_{name}"):
                s.choose(name); st.rerun()

# ---- 4. adaptation
if s.stage == "adapting":
    st.divider()
    st.subheader("Your story")
    st.write(s.current_story)
    st.caption("Ask for any change (for example: 'I didn't stop completely' or 'make it shorter'), "
               "or accept the story as it is.")
    req = st.text_input("What would you like to change?", key=f"req_{len(s.adaptations)}")
    c1, c2 = st.columns(2)
    if c1.button("Change it", disabled=not req):
        with st.spinner("Revising..."):
            s.adapt(req)
        st.rerun()
    if c2.button("Accept story", type="primary"):
        s.accept()
        st.session_state.saved = s.save()
        st.rerun()

if s.stage == "done":
    st.success("Thank you! Your story has been saved.")
    st.write(s.current_story)
    if debug and st.session_state.saved:
        st.caption(f"Saved to {st.session_state.saved}")
    if st.button("Start again"):
        restart(); st.rerun()

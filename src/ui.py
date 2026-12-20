import os

import httpx
import streamlit as st

API_URL = os.getenv("ASSISTANT_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Knowledge Assistant", page_icon="📚")
st.title("Enterprise Knowledge Assistant")
st.caption("Prototype: keyword search over mock internal documents")

with st.sidebar:
    st.subheader("Demo identity")
    user_id = st.text_input("User ID", "demo-user")
    role = st.selectbox("Role", ["viewer", "analyst", "administrator"])

if "messages" not in st.session_state:
    st.session_state.messages = []
for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("citations"):
            with st.expander("Evidence"):
                for citation in item["citations"]:
                    st.markdown(f'**{citation["document_id"]}: {citation["title"]}** — {citation["department"]}')
                    st.caption(citation["excerpt"])
        if item.get("activity"):
            with st.expander("Agent activity"):
                for event in item["activity"]:
                    st.write(f"• {event}")

if prompt := st.chat_input("Ask about an internal document"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            response = httpx.post(
                f"{API_URL}/chat",
                json={"user_id": user_id, "role": role, "message": prompt},
                timeout=20,
            )
            response.raise_for_status()
            data = response.json()
            st.markdown(data["answer"])
            with st.expander("Evidence"):
                if data["citations"]:
                    for citation in data["citations"]:
                        st.markdown(f'**{citation["document_id"]}: {citation["title"]}** — {citation["department"]}')
                        st.caption(citation["excerpt"])
                else:
                    st.write("No sources found.")
            with st.expander("Agent activity"):
                for event in data["activity"]:
                    st.write(f"• {event}")
            st.session_state.messages.append({"role": "assistant", "content": data["answer"], "citations": data["citations"], "activity": data["activity"]})
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the assistant API: {exc}")

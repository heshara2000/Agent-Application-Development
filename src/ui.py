import json
import os
import uuid

import httpx
import streamlit as st

API_URL = os.getenv("ASSISTANT_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Knowledge Assistant", page_icon="📚")
st.title("Enterprise Knowledge Assistant")
st.caption("Prototype: grounded answers with server-assigned demo roles")

with st.sidebar:
    st.subheader("Demo identity")
    username = st.selectbox("Demo account", ["viewer", "analyst", "administrator"])
    password = st.text_input("Password", type="password")
    st.caption("Role is assigned by the API after the demo account is authenticated.")

if st.session_state.get("active_username") != username:
    st.session_state.active_username = username
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.messages = []
elif "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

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
    if not password:
        st.error("Enter the selected demo account's password in the sidebar first.")
        st.stop()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        status_box = st.status("Starting the assistant...", expanded=True)
        answer_area = st.empty()
        try:
            response_data = None
            streamed_answer = ""
            with httpx.stream(
                "POST",
                f"{API_URL}/chat/stream",
                json={
                    "username": username,
                    "password": password,
                    "session_id": st.session_state.session_id,
                    "message": prompt,
                },
                timeout=httpx.Timeout(120.0, connect=10.0),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[len("data:") :].strip())
                    if event["type"] == "status":
                        status_box.write(event["message"])
                        status_box.update(label=event["message"], state="running")
                    elif event["type"] == "token":
                        streamed_answer += event["delta"]
                        answer_area.markdown(streamed_answer + "▌")
                    elif event["type"] == "final":
                        response_data = event["response"]
                    elif event["type"] == "error":
                        raise RuntimeError(event["message"])

            if response_data is None:
                raise RuntimeError("The assistant stream ended before returning a final response.")
            data = response_data
            answer_area.markdown(data["answer"])
            status_box.update(label="Answer complete", state="complete", expanded=False)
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
        except httpx.HTTPStatusError as exc:
            status_box.update(label="Request failed", state="error")
            if exc.response.status_code == 401:
                st.error("Login failed. Check the demo account password in your .env file.")
            elif exc.response.status_code == 422:
                st.error("The request was rejected by input validation. Rephrase it and try again.")
            elif exc.response.status_code == 429:
                st.error("You have reached this account's request limit. Wait briefly and try again.")
            else:
                st.error(f"Assistant request failed (HTTP {exc.response.status_code}).")
        except httpx.HTTPError as exc:
            status_box.update(label="Connection problem", state="error")
            st.error(f"Could not reach the assistant API: {exc}")
        except RuntimeError as exc:
            status_box.update(label="Assistant failed", state="error")
            st.error(str(exc))

import os
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Support LLM", page_icon="💬")
st.title("Support LLM")
st.caption("E-commerce customer support assistant")

client = OpenAI(
    base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
    api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
    timeout=120,
)
MODEL = os.getenv("MODEL_NAME", "support-llm")
SYSTEM = "You are a helpful e-commerce customer support assistant. Provide clear and accurate answers. Do not invent customer or company information."

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("New conversation"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("How can we help you?"):
    user = {"role": "user", "content": question}
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            # Keep recent turns to limit context usage.
            messages = [{"role": "system", "content": SYSTEM}]
            messages += st.session_state.messages[-6:] + [user]
            stream = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0,
                max_tokens=256, stream=True,
            )
            def tokens():
                for chunk in stream:
                    if chunk.choices:
                        yield chunk.choices[0].delta.content or ""
            answer = st.write_stream(tokens())
            st.session_state.messages.extend([user, {"role": "assistant", "content": answer}])
        except Exception:
            st.error("Unable to generate a response. Check the vLLM server and try again.")

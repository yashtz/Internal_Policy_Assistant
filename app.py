import streamlit as st
from src.retriever import PolicyRetriever
from src.prompt_builder import build_prompt
from src.llm import ask_llm


st.set_page_config(page_title="Internal Policy Assistant", layout="wide")

st.title("📘 Internal Policy Assistant")
st.write("Ask questions about company HR policies.")


@st.cache_resource
def load_retriever():
    return PolicyRetriever(
        parquet_path="data/policy_chunks_with_embeddings.parquet"
    )

retriever = load_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a policy question...")

if query:
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )
    with st.chat_message("user"):
        st.markdown(query)

    retrieved = retriever.retrieve(query)
    prompt = build_prompt(query, retrieved)
    answer = ask_llm(prompt)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    with st.chat_message("assistant"):
        st.markdown(answer)
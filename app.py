import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

st.title("DocuMentor - IR Study Assistant")


embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = ChatOllama(model="qwen2.5:7b", temperature=0)


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


question = st.chat_input("Ask a question about your IR documents...")

if question:
    with st.chat_message("user"):
        st.write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            found_chunks = retriever.invoke(question)
            context = "\n\n".join([chunk.page_content for chunk in found_chunks])

            prompt = f"""Answer the question based only on the following context. Do not use any outside knowledge or prior facts not explicitly mentioned in the context. If you cannot find the answer in the context, say 'I don't know based on the provided documents.'

Context: {context}

Question: {question}
"""
            response = llm.invoke(prompt)

        st.write(response.content)

        with st.expander("View Source Excerpts"):
            for i, chunk in enumerate(found_chunks):
                st.markdown(f"**Chunk {i + 1}** — `{chunk.metadata['source']}` (Page {chunk.metadata['page'] + 1})")
                st.write(chunk.page_content)
                st.divider()

    st.session_state.messages.append({"role": "assistant", "content": response.content})
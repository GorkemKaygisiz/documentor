from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

embeddings = OllamaEmbeddings(model='nomic-embed-text')
db = Chroma(persist_directory='chroma_db', embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={'k':3})


question = 'What is Confucianism?'
found_chunks = retriever.invoke(question)

context = "\n\n".join([chunk.page_content for chunk in found_chunks])


print(f'Found {len(found_chunks)} relevant chunks for the question \n')
print(f'Most relevant chunk \n')
print(found_chunks[0].page_content)
print(f"\nSource document: {found_chunks[0].metadata['source']} - Page: {found_chunks[0].metadata['page'] + 1}")




llm = ChatOllama(model='qwen2.5:7b')
prompt = f""" Answer the question based only on the following context. If you cannot find the answer in the context, say 'I don't know based on the provided documents.' 

Context: {context}

Question: {question}



"""

response = llm.invoke(prompt)
print('\n--- AI ANSWER ---')
print(response.content)



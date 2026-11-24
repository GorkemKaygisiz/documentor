from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

embeddings = OllamaEmbeddings(model='nomic-embed-text')
db = Chroma(persist_directory='chroma_db', embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={'k':3})


question = 'What is the main topic of the document?'
found_chunks = retriever.invoke(question)

print(f'Found {len(found_chunks)} relevant chunks for the question \n')
print(f'Most relevant chunk \n')
print(found_chunks[0].page_content)
print(f"\nSource document: {found_chunks[0].metadata['source']} - Page: {found_chunks[0].metadata['page'] + 1}")
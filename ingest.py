from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma



pdf_path ='data'
loader = PyPDFDirectoryLoader(pdf_path)
documents = loader.load()
print(f'Loaded {len(documents)} pages from {pdf_path}')

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
print(f'Split into {len(chunks)} chunks')



db_path = 'chroma_db'
embeddings = OllamaEmbeddings(model ='nomic-embed-text')

Chroma.from_documents(documents=chunks, embedding = embeddings, persist_directory = db_path)
print(f'Saved vector database to {db_path}')

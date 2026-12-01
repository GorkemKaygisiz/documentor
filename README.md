# DocuMentor - Local RAG Study Assistant

DocuMentor is a 100% offline Retrieval-Augmented Generation (RAG) web application designed for querying and studying academic PDF documents (such as International Relations texts) with exact page-level citations and zero API costs.

## Architecture & Tech Stack

- **LLM & Embeddings:** Local inference via [Ollama](https://ollama.com/) (`qwen2.5:7b` for grounded synthesis, `nomic-embed-text` for vector embeddings)
- **Orchestration:** LangChain (`langchain-ollama`, `langchain-chroma`, `langchain-community`)
- **Vector Database:** ChromaDB (local persistent storage)
- **Frontend UI:** Streamlit (conversational chat interface with session memory and source citation drawers)

## Project Structure

```text
documentor/
├── data/               # Place your input PDF documents here
│   └── .gitkeep
├── ingest.py           # Loads PDFs, splits text into chunks, and builds ChromaDB
├── query.py            # CLI script for testing retrieval and Q&A
├── app.py              # Interactive Streamlit chat web interface
├── requirements.txt    # Python dependencies
└── README.md
```

## Setup & Usage

1. **Install Ollama & Pull Required Models**
   Make sure Ollama is installed and running locally, then pull the models:
   ```bash
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```

2. **Create a Virtual Environment & Install Dependencies**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Ingest Your Documents**
   Place your `.pdf` files inside the `data/` directory and run:
   ```bash
   python ingest.py
   ```

4. **Launch the Chat Interface**
   ```bash
   streamlit run app.py
   ```
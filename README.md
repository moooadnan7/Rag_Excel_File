# Injaz Company: RAG Chatbot

A chatbot that answers questions about Superstore sales data using Retrieval-Augmented Generation (RAG). Everything runs locally with open models, so no API keys and no data leaving your machine.

Ask about orders, customers or products, or ask general questions. The assistant searches the data, finds the most relevant records, and answers in the same language as your question (English or Arabic).

## Features

- **Semantic search** over 51,000+ order records stored as vectors
- **Local LLM** through Ollama, with no external API required
- **Custom chat interface** with a time-based greeting, typing indicator and animated background
- **Bilingual input**: handles English and Arabic questions
- **Resumable indexing**: the embedding script skips records that are already stored

## How it works

```
Excel file ──► one text document per row ──► embeddings (nomic-embed-text)
                                                      │
                                                      ▼
User question ──► embed question ──► ChromaDB similarity search (top 5)
                                                      │
                                                      ▼
                                      qwen2.5:1.5b answers from the records
                                                      │
                                                      ▼
                                           FastAPI ──► chat UI
```

## Tech stack

| Layer | Tool |
|---|---|
| Embeddings | `nomic-embed-text` (Ollama) |
| LLM | `qwen2.5:1.5b` (Ollama) |
| Vector database | ChromaDB |
| Orchestration | LangChain |
| Backend | FastAPI + Uvicorn |
| Frontend | HTML, CSS, JavaScript |

## Project structure

```
.
├── convert.py          # Excel rows → text documents (docs/)
├── embed.py            # Embeds documents and stores them in ChromaDB
├── server.py           # FastAPI backend (RAG pipeline + /chat endpoint)
├── index.html          # Chat interface
└── requirements.txt
```

## Getting started

### 1. Prerequisites

- Python 3.12 (3.14 can cause dependency problems)
- [Ollama](https://ollama.com) installed and running

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
```

### 2. Install dependencies

```bash
pip install langchain-core langchain-ollama langchain-chroma fastapi uvicorn pandas openpyxl
```

### 3. Prepare the data

Convert each Excel row into a text document:

```bash
python convert.py
```

Each file looks like this:

```
Customer: Ahmed
Product: Laptop
Quantity: 2
Price: 30000
```

### 4. Build the vector store

```bash
python embed.py
```

Indexing about 51,000 records takes roughly 1.5 hours on a typical laptop. It can be stopped and resumed at any time.

### 5. Run the app

```bash
uvicorn server:app --reload
```

Open `http://127.0.0.1:8000`.

## Known limitations

- **Aggregate questions** (total sales, top customer, record counts) are unreliable, because the model only sees the 5 most relevant records out of 51,000+. These are better handled by querying the data directly with pandas or SQL.
- **Exact IDs** such as order numbers can be retrieved less accurately by embeddings than by keyword search.
- A 1.5B-parameter model can make mistakes on complex questions. Larger models (`qwen2.5:3b` or `7b`) give better answers if your hardware allows.

## Possible improvements

- Hybrid search (keyword + vector) for order IDs and names
- A pandas or SQL tool for aggregate questions
- Streaming responses and Markdown rendering
- Saved chat history

## License

MIT

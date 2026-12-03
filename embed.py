from pathlib import Path
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

print("Loaded modules successfully.")


folder = Path("docs")

documents = []
for file in sorted(folder.glob("*.txt")):
    text = file.read_text(encoding="utf-8").strip()
    if text:
        documents.append(Document(page_content=text, metadata={"source": file.name}))

print("Total Documents:", len(documents))

embeddings = OllamaEmbeddings(model="nomic-embed-text")
print("Vector size:", len(embeddings.embed_query("Customer: Ahmed")))

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="chroma_ollama"
)
print("Stored documents:", vectorstore._collection.count())

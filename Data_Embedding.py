
# from pathlib import Path
# from langchain_core.documents import Document
# from langchain_ollama import OllamaEmbeddings
# from langchain_chroma import Chroma

# print("Loaded modules successfully.")

# # 1. تحميل الملفات
# folder = Path("docs")

# documents = []
# for file in sorted(folder.glob("*.txt")):
#     text = file.read_text(encoding="utf-8").strip()
#     if text:
#         documents.append(Document(page_content=text, metadata={"source": file.name}))

# print("Total Documents:", len(documents))

# # 2. الـ embedding
# embeddings = OllamaEmbeddings(model="nomic-embed-text")
# print("Vector size:", len(embeddings.embed_query("Customer: Ahmed")))

# # 3. التخزين
# vectorstore = Chroma.from_documents(
#     documents=documents,
#     embedding=embeddings,
#     persist_directory="chroma_ollama"
# )
# print("Stored documents:", vectorstore._collection.count())



# if the first run was interrupted, you can continue from here:
# it allows you to save chunks as vectors not all data it data is too large


import time
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

folder = Path("docs")
files = sorted(p for p in folder.iterdir() if p.is_file())
print("Total files:", len(files))
print("First files:", [f.name for f in files[:3]])

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    collection_name="docs",
    embedding_function=embeddings,
    persist_directory="chroma_superstore"       
)

start = time.time()
batch = files[:200]
texts = [f.read_text(encoding="utf-8").strip() for f in batch]
vectorstore.add_texts(
    texts=texts,
    metadatas=[{"source": f.name} for f in batch],
    ids=[f.name for f in batch],
)
print("Stored:", vectorstore._collection.count())
print("Time for 200 docs: %.1f sec" % (time.time() - start))



import time

BATCH = 200
done = set(vectorstore.get()["ids"])           # اللي اتخزن قبل كده
todo = [f for f in files if f.name not in done]
print("Remaining:", len(todo))

start = time.time()
for i in range(0, len(todo), BATCH):
    batch = todo[i:i + BATCH]
    texts = [f.read_text(encoding="utf-8").strip() for f in batch]
    vectorstore.add_texts(
        texts=texts,
        metadatas=[{"source": f.name} for f in batch],
        ids=[f.name for f in batch],
    )
    print(f"{i + len(batch)}/{len(todo)} | {time.time() - start:.0f}s")

print("Stored documents:", vectorstore._collection.count())

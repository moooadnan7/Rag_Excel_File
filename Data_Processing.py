import pandas as pd
data = pd.read_csv("superstore.csv")

data.columns = data.columns.astype(str).str.strip()  # Remove any leading/trailing whitespace from column names

data = data.dropna()

data = data.drop_duplicates()

documents = []
for _, row in data.iterrows():
    text = "\n".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
    documents.append(text)


import os
os.makedirs("docs", exist_ok=True)
for i, doc in enumerate(documents, start=1):
    with open(f"docs/row_{i}.txt", "w", encoding="utf-8") as f:
        f.write(doc)

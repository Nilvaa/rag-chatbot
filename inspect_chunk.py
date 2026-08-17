import chromadb

client=chromadb.PersistentClient(path="./chroma_db")

collection=client.get_collection(name="apple_policy")

results=collection.get(include=["documents"])

for i,document in enumerate(results["documents"]):
    print(f"\n---Chunk {i+1}---")
    print(document)
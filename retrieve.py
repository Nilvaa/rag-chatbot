from sentence_transformers import SentenceTransformer
import chromadb

#load the embedding model
model=SentenceTransformer("all-MiniLM-L6-v2")

#connect to chromadb
client=chromadb.PersistentClient(path="./chroma_db")

collection=client.get_collection(name="apple_policy")

question=input("Ask a question: ")

#converting question into embedding
question_embedding=model.encode(question)

#search chromadb
results=collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=3
)

print("\n Relevant information \n")
for i,document in enumerate(results["documents"][0]):
    print(f"---Result {i+1}---")
    print(document)
    print()
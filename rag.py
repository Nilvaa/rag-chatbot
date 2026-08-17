import chromadb
from sentence_transformers import SentenceTransformer
import ollama

#load embedding model
model=SentenceTransformer("all-MiniLM-L6-v2")

#connect to chromadb
client=chromadb.PersistentClient(path="./chroma_db")

collection=client.get_collection(name="apple_policy")

question=input("Ask a question: ")

#converting question into embedding
question_embedding=model.encode(question)

results= collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=3
)

#get retrived documents
documents=results["documents"][0]

#combine retrived chunks
context="\n\n".join(documents)

#create prompt for llm 
prompt=f"""
You are a company policy assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer cannot be found in the context, say:
"I could not find this information in the provided policy."

Do not make up information.

Context:{context}
Question:{question}
Answer:
"""

#send prompt to ollama
response=ollama.chat(
    model="llama3.1:8b",
    messages=[
        {
            "role":"user",
            "content":prompt
        }
    ]
)

print("\n Answer:")
print(response["message"]["content"])
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

#read pdf
pdf_path="data/documents/Business-Conduct-Policy.pdf"
reader=PdfReader(pdf_path)

#extract page by page
pages=[]

for page_number,page in enumerate(reader.pages,start=1):
    page_text=page.extract_text()

    if page_text:
        pages.append({
            "page":page_number,
            "text":page_text
        })

#create chunks
chunk_size=600
overlap=100

chunks=[]
metadatas=[]

for page in pages:
    words=page["text"].split()
    start=0 

    while start<len(words):
        end=start+chunk_size
        chunk=" ".join(words[start:end])
        chunks.append(chunk)

        metadatas.append({
            "source":"Business-Conduct-Policy.pdf",
            "page":page["page"]
        })
        start+=chunk_size-overlap
print("Numbers of chunks:",len(chunks))

#load embedding model
model=SentenceTransformer("all-MiniLM-L6-v2")

#create embeddings
embeddings=model.encode(chunks)

#db creation
client=chromadb.PersistentClient(path="./chroma_db")

#delete old collection
try:
    client.delete_collection(name="apple_policy")
except:
    pass

#create new collection
collection=client.create_collection(
    name="apple_policy"
)

#store chunk + embedding
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("Documents successfully stored in ChromaDB.")
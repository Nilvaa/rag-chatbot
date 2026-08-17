from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

#read pdf
pdf_path="data/documents/Business-Conduct-Policy.pdf"
reader=PdfReader(pdf_path)

text=""

for page in reader.pages:
    page_text=page.extract_text()

    if page_text:
        text+=page_text+"\n"

#spliting text to chunks
words=text.split()
chunk_size=600
overlap=100

chunks=[]
start=0

while start<len(words):
    end=start + chunk_size
    chunk=" ".join(words[start:end])
    chunks.append(chunk)
    start+=chunk_size-overlap

print("Number of chunks:",len(chunks))

#load embedding model
model=SentenceTransformer("all-MiniLM-L6-v2")

#create embeddings
embeddings=model.encode(chunks)

#db creation
client=chromadb.PersistentClient(path="./chroma_db")

collection=client.get_or_create_collection(
    name="apple_policy"
)

#store chunk + embedding
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("Documents successfully stored in ChromaDB.")
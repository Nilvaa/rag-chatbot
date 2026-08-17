import chromadb
from sentence_transformers import SentenceTransformer
import ollama


class RAGEngine:

    def __init__(self):

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        self.collection = self.client.get_collection(
            name="apple_policy"
        )

    def rewrite_question(self,question,chat_history):
        if not chat_history:
            return question

        history_text=""

        for message in chat_history[-6:]:
            history_text+=(
                f"{message['role']}:{message['content']}\n"
            )

        prompt = f"""
You rewrite follow-up questions for a document question-answering system.

Your job is ONLY to rewrite the latest question when it depends
on previous conversation.

Rules:

1. If the latest question is already clear and self-contained,
   return it EXACTLY as written.

2. Do not add facts, assumptions, people, organizations,
   customers, topics, or relationships that are not present
   in the question or conversation.

3. If the question is a follow-up, resolve references such as:
   "it", "they", "this", "that", "what about", or "how about"
   using the conversation history.

4. Do NOT answer the question.

5. Return ONLY the rewritten question.

Conversation history:
{history_text}

Latest question:
{question}

Rewritten question:
"""
        response=ollama.chat(
            model="llama3.1:8b",
            messages=[{
                "role":"user",
                "content":prompt
            }]
        )
        return response["message"]["content"].strip()

    def ask(self, question,chat_history=None):

        if chat_history is None:
            chat_history=[]
        question=self.rewrite_question(question,chat_history)

        question_embedding = self.model.encode(
            question
        )

        results = self.collection.query(
            query_embeddings=[
                question_embedding.tolist()
            ],
            n_results=3,
            include=["documents","metadatas","distances"]
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        best_distance=distances[0]

        # if best_distance>0.8:
        #     return {
        #         "answer":"I could not find this information in the provided policy.",
        #         "sources":[]
        #     }

        context_parts = []

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):
            print( f"Page: {metadata['page']} | Distance: {distance}")
            context_parts.append(
                f"""
Source: {metadata['source']}
Page: {metadata['page']}
Content:
{document}
"""
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are an Apple Business Conduct Policy assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer cannot be found in the context, say:
"I could not find this information in the provided policy."

Do not use your general knowledge.
Do not make up information.

Context:
{context}

Question:
{question}

Answer:
"""

        response = ollama.chat(
            model="llama3.1:8b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = response["message"]["content"]

        if "I could not find this information in the provided policy." in answer:
            return {
                "answer":answer,
                "sources":[]
            }

        return {
            "answer": answer,
            "sources": metadatas
        }
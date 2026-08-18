# Apple Business Conduct Policy RAG Chatbot

A document-based question-answering chatbot built using **Retrieval-Augmented Generation (RAG)**. The chatbot allows users to ask questions about Apple's Business Conduct Policy and generates answers using only the information retrieved from the policy document.

## Features

- Question answering from the Apple Business Conduct Policy
- Semantic search using vector embeddings
- ChromaDB vector database
- Local LLM inference using Ollama and Llama 3.1 8B
- Conversational chat history
- Follow-up question rewriting
- Relevance filtering to reject unrelated questions
- Source/page references for relevant answers
- Streamlit-based chat interface
- Local and persistent vector storage

## Technologies Used

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- Ollama
- Llama 3.1 8B
- `all-MiniLM-L6-v2`

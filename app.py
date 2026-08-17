import streamlit as st
from rag_engine import RAGEngine

st.set_page_config(
    page_title="Apple Policy Assistant",
    layout="centered"
)

#load rag engine
@st.cache_resource
def load_rag_engine():
    return RAGEngine()

rag=load_rag_engine()

st.title("Apple Business Conduct Assistant")
st.write("Ask questions about Apple's Business Conduct Policy.")

#chat history
if "messages" not in st.session_state:
    st.session_state.messages=[]

#display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

#user input
question=st.chat_input("Ask a question about the policy...")

if question:
    #save previous conversation
    chat_history=st.session_state.messages.copy()
    #display user question
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({
        "role":"user",
        "content":question
    })

    #get rag response
    with st.chat_message("assistant"):
        with st.spinner("Searching the policy..."):
            result=rag.ask(question,chat_history)

        #answer
        st.markdown(result["answer"])

        if result["sources"]:
            #display resources
            st.markdown("### Sources")
            for source in result["sources"]:
                st.markdown(
                    f"- **{source['source']}**-Page{source['page']}"
                        )

    #store assistant response
    st.session_state.messages.append({
        "role":"assistant",
        "content":result["answer"]
    })

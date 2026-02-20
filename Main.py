import streamlit as st
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

st.title("AI Chatbot")
if 'first_input' not in st.session_state:
    st.session_state.first_input = False
if not st.session_state.first_input:
    st.write("Ich warte auf weitere Anweisungen...")
else:
    st.write("\n")
user_input = st.text_input("Eingabefester:")
document = st.file_uploader("")
if user_input:
    if document:
        with open("temp.pdf", "wb") as f:
            f.write(document.getbuffer())
        loaderPDF = PyPDFLoader("temp.pdf")
        loaderData = loaderPDF.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        document_chunk = splitter.split_documents(loaderData)
        embeddings = OllamaEmbeddings(model="llama3.1")
        vector = Chroma.from_documents(documents=document_chunk, embedding=embeddings)
        search_results = vector.similarity_search(user_input, k=3)
        context = "\n\n".join([doc.page_content for doc in search_results])
    else:
        context = "Es wurde keine Datei hochgeladen."
    inputAndDocument = f"Hier ist ein ein Ausschnitt eines Dokuments: {context} und hier die dazugehörige Fragestellung: {user_input}"
    st.session_state.first_input = True
    client = ollama.Client()
    response = client.generate(model="llama3.1", prompt=inputAndDocument, stream=True)
    placeholder = st.empty()
    answer_full = ""
    for chunk in response:
        answer_chunk = chunk['response']
        answer_full += answer_chunk
        placeholder.write(answer_full)
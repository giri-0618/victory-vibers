import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_ibm import WatsonxLLM   # Granite LLM connector

# ------------------------------
# CONFIG: Set IBM Watsonx API Key and URL
# ------------------------------
# 🔹 Replace these with your real IBM Cloud credentials
os.environ["WATSONX_APIKEY"] = "your_real_ibm_api_key"
os.environ["WATSONX_URL"] = "https://us-south.ml.cloud.ibm.com"  # change region if different
PROJECT_ID = "your_real_project_id"  # find this in IBM Watsonx project settings

# ------------------------------
# Helper: Extract text from PDFs
# ------------------------------
def get_pdf_text(pdf_files):
    text = ""
    for pdf in pdf_files:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

# ------------------------------
# Helper: Create vector store
# ------------------------------
def create_vectorstore(text):
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)

    # Embeddings (using HuggingFace MiniLM as example)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Create vector index
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return vectorstore

# ------------------------------
# Load IBM Granite LLM via Watsonx
# ------------------------------
def load_granite_llm():
    llm = WatsonxLLM(
        model_id="ibm/granite-13b-chat-v2",   # Granite chat model
        url=os.environ["WATSONX_URL"],
        apikey=os.environ["WATSONX_APIKEY"],
        project_id=PROJECT_ID
    )
    return llm

# ------------------------------
# Streamlit Frontend
# ------------------------------
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate")
st.write("Upload PDFs and ask questions powered by IBM Watsonx Granite LLM 🚀")

# File uploader
st.subheader("Upload Your PDF Files")
uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    raw_text = get_pdf_text(uploaded_files)
    if raw_text.strip() == "":
        st.warning("⚠ No text could be extracted from the PDF. Please try another file.")
    else:
        vectorstore = create_vectorstore(raw_text)

        # Retrieve documents and keep conversation memory
        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        llm = load_granite_llm()

        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            memory=memory
        )

        st.success("✅ Files uploaded and processed! Ready for Q&A.")

        # Ask a Question Section
        st.subheader("❓ Ask a Question")
        question = st.text_input("Enter your question:")

        if st.button("Submit"):
            if question.strip() != "":
                try:
                    response = qa_chain.run(question)

                    # Answer
                    st.markdown("### 📝 Answer")
                    st.write(response)

                    # Q&A History
                    st.markdown("### 🔄 Q&A History")
                    for msg in memory.chat_memory.messages:
                        if msg.type == "human":
                            st.markdown(f"*Q:* {msg.content}")
                        else:
                            st.markdown(f"*A:* {msg.content}")
                except Exception as e:
                    st.error(f"❌ Error querying document: {e}")
            else:
                st.warning("Please enter a question.")

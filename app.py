import streamlit as st
import tempfile
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_community.embeddings import OpenAIEmbeddings , HuggingFaceEmbeddings 
from langchain.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import Chroma
import pdfplumber
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


# Extract text from documents(pdf)
def extract_text_from_pdf(file_path: str) -> str:
    text_chunks = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_chunks.append(text)
    return "\n".join(text_chunks)

# Pipeline /// split -> embeddings -> vectorstore

def create_documents_from_text(text: str , chunk_size: int=1000 , chunk_overlap: int=200)-> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size , chunk_overlap = chunk_overlap)
    texts = splitter.split_text(text)
    docs = [Document(page_content=t) for t in texts]
    return docs

def get_embeddings_provider(provider: str = "hf"):
    if provider == "hf":
        return HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

def build_vectorstore(docs: list[Document] , embeddings):
    return Chroma.from_documents(docs , embeddings)


## creating QA chain

def create_qa_chain(vectorstore , llm_provider: str = "hf" , temperature: float =0.0):
    if llm_provider == "hf": 
        llm = ChatGroq(model = "llama-3.1-8b-instant" , temperature=temperature)

    retriever = vectorstore.as_retriever(search_type = "similarity")
    qa = ConversationalRetrievalChain.from_llm(llm , retriever)

    return qa

## Streamlit App

st.set_page_config(page_title="AI PDF / Doc QA", layout="wide")
st.title("🚀 AI-Powered PDF / Document Question-Answering")

with st.sidebar:
    st.header("Settings")
    chunk_size = st.number_input("Chunk size", min_value=256, max_value=4000, value=1000, step=128)
    chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=200, step=50)
    embeddings_provider = st.selectbox("Embeddings provider", options=["hf"], index=0)
    llm_provider = st.selectbox("LLM provider", options=["hf"], index=0)
    
st.write("Upload a PDF and ask questions about its contents.")

# session state for vectorstore / chain
if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None
if "qa_chain" not in st.session_state:
    st.session_state["qa_chain"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# File uploader
uploaded_file = st.file_uploader("Upload file", type=["pdf"], accept_multiple_files=False)

if uploaded_file is not None:
    # Save to a temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix="_uploaded")
    tfile.write(uploaded_file.getbuffer())
    tfile.flush()
    fname = tfile.name

    # Extract text based on type
    name_lower = uploaded_file.name.lower()
    try:
        if name_lower.endswith(".pdf"):
            text = extract_text_from_pdf(fname)

    except Exception as e:
        st.error(f"Failed to extract text: {e}")
        text = None

    if text:
            st.success("Document text extracted — building vector store...")
            docs = create_documents_from_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

# Create embeddings
            try:
                embeddings = get_embeddings_provider(embeddings_provider)
            except Exception as e:
                st.error(f"Failed to create embeddings provider: {e}")
                embeddings = None

            if embeddings:
                try:
                    vectorstore = build_vectorstore(docs, embeddings)
                    st.session_state["vectorstore"] = vectorstore
                    st.success("Vector store built — ready to answer questions")
                except Exception as e:
                    st.error(f"Failed to build vectorstore: {e}")

# QA UI
if st.session_state.get("vectorstore") is not None:
    if st.session_state.get("qa_chain") is None:
        try:
            st.session_state["qa_chain"] = create_qa_chain(st.session_state["vectorstore"], llm_provider=llm_provider)
        except Exception as e:
            st.error(f"Failed to create QA chain: {e}")

    st.write("---")
    st.subheader("Chat with the document")

    cols = st.columns([4, 1])
    with cols[0]:
        question = st.text_input("Ask a question about the document:")
    with cols[1]:
        ask_btn = st.button("Ask")

    if ask_btn and question:
        qa = st.session_state.get("qa_chain")
        if qa is None:
            st.error("QA chain not ready")
        else:
            with st.spinner("Generating answer..."):
                result = qa({"question": question, "chat_history": st.session_state["chat_history"]})
                answer = result.get("answer")
                source_docs = result.get("source_documents", [])

            st.session_state["chat_history"].append((question, answer))

            st.markdown("**Answer:**")
            st.write(answer)

            if source_docs:
                st.markdown("**Source snippets:**")
                for i, sd in enumerate(source_docs[:5], 1):
                    text_snip = sd.page_content
                    metadata = sd.metadata if hasattr(sd, "metadata") else {}
                    st.markdown(f"**Source {i}:** {text_snip[:500].replace('//n', ' ')}{'...' if len(text_snip)>500 else ''}")
                    if metadata:
                        st.write(metadata)

    # show conversation history
    if st.session_state["chat_history"]:
        st.write("---")
        st.subheader("Conversation history")
        for q, a in st.session_state["chat_history"][::-1]:
            st.markdown(f"**Q:** {q}")
            st.markdown(f"**A:** {a}")

else:
    st.info("Upload a file to begin — extraction and vector store will be created automatically.")

# Footer
st.write("---")
st.caption("Built with LangChain + Chroma + Sentence-Transformers. Modify create_qa_chain() to use other LLM providers (Groq/Ollama).")



    




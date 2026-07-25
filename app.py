import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate


# -----------------------------------
# 1. Load environment variables
# -----------------------------------

load_dotenv()


# -----------------------------------
# 2. Streamlit Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="ML Q&A Chatbot",
   
)


# -----------------------------------
# 3. Application Title
# -----------------------------------

st.title(" Machine Learning Q&A Chatbot")

st.write(
    "Ask questions related to the Machine Learning PDF."
)


# -----------------------------------
# 4. Load PDF from the data folder
# -----------------------------------

loader = PyPDFLoader(
    "data/ml.pdf"
)

documents = loader.load()


# -----------------------------------
# 5. Split PDF into chunks
# -----------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(
    documents
)


# -----------------------------------
# 6. Create Embeddings
# -----------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# -----------------------------------
# 7. Create FAISS Vector Database
# -----------------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)


# -----------------------------------
# 8. Create Retriever
# -----------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 3
    }
)


# -----------------------------------
# 9. Create Gemini LLM
# -----------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)


# -----------------------------------
# 10. Create Prompt
# -----------------------------------

prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful question-answering assistant.

    Answer the question only using the context provided below.

    Context:
    {context}

    Question:
    {question}

    If the answer is not available in the PDF,
    say:

    I don't know based on the provided PDF.
    """
)


# -----------------------------------
# 11. User asks a question
# -----------------------------------
# -----------------------------------
# 11. User asks a question
# -----------------------------------

question = st.chat_input(
    "Ask a question from the PDF..."
)


# -----------------------------------
# 12. Process the question
# -----------------------------------

if question:

    # Display user's question
    st.chat_message(
        "user"
    ).write(
        question
    )


    # Retrieve relevant documents
    relevant_documents = retriever.invoke(
        question
    )


    # Create context
    context = "\n\n".join(
        document.page_content
        for document in relevant_documents
    )


    # Format prompt
    formatted_prompt = prompt.invoke(
        {
            "context": context,
            "question": question
        }
    )


    # Ask Gemini
    response = llm.invoke(
        formatted_prompt
    )


    # Get actual answer
    answer = response.content


    # If response is a list of text blocks
    if isinstance(answer, list):

        answer = "\n\n".join(
            block["text"]
            for block in answer
            if block.get("type") == "text"
        )


    # Display normal answer
    st.chat_message(
        "assistant"
    ).write(
        answer
    )
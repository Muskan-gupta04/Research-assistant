import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Set up the app interface
st.title("📰 News Research Assistant")
st.sidebar.title("News Article URLs")

# Step 1: Get URLs from user
st.sidebar.subheader("Step 1: Add News URLs")
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"News URL {i+1}", key=f"url_{i}", placeholder="https://example.com")
    urls.append(url)

# Step 2: Process button
process_clicked = st.sidebar.button("Process Articles")

# Main area for questions and answers
main_area = st.empty()

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return ChatGroq(
        model_name="deepseek-r1-distill-llama-70b",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY")
    )

embedding_model = load_embedding_model()
llm = load_llm()

# Process URLs when button clicked
if process_clicked:
    # Filter out empty URLs and validate
    valid_urls = [url.strip() for url in urls if url.strip()]
    
    if not valid_urls:
        st.error(" Please enter at least one valid URL")
    else:
        with st.spinner("Reading and processing articles..."):
            try:
                # Load web pages
                loader = WebBaseLoader(valid_urls)
                docs = loader.load()
                
                # Split text into chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                text_chunks = text_splitter.split_documents(docs)
                
                # Create searchable knowledge base
                vectorstore = FAISS.from_documents(text_chunks, embedding_model)
                st.session_state['vectorstore'] = vectorstore
                st.success(f"Processed {len(valid_urls)} article(s) successfully!")
                
            except Exception as e:
                st.error(f"Error processing articles: {str(e)}")

# Step 3: Ask questions
question = main_area.text_input("Ask a question about the news articles:")

if question and 'vectorstore' in st.session_state:
    with st.spinner("Researching answer..."):
        try:
            prompt = ChatPromptTemplate.from_template("""
            You are an expert research assistant analyzing news articles. Your task is to provide accurate, well-structured answers based solely on the provided context.

            **Guidelines:**
            1. Be factual, concise, and objective
            2. Only use information from the provided context
            3. If the question cannot be answered from the context, say "I couldn't find sufficient information in the provided articles"
            4. Always cite your sources clearly
            5. Break down complex answers into logical sections
            
            Context: {context}
            
            Question: {input}
            
            Answer:
            """)
            
            retriever = st.session_state['vectorstore'].as_retriever()
            document_chain = create_stuff_documents_chain(llm, prompt)
            retrieval_chain = create_retrieval_chain(retriever, document_chain)
            
            response = retrieval_chain.invoke({"input": question})
            
            st.subheader("Answer")
            st.write(response["answer"])
            
            # Show unique sources with usage counts
            st.subheader("Sources")
            source_counts = {}
            for doc in response["context"]:
                source = doc.metadata.get('source', 'Unknown')
                source_counts[source] = source_counts.get(source, 0) + 1

            for source, count in sorted(source_counts.items()):
                st.write(f"- {source} ")
                
        except Exception as e:
            st.error(f"Error finding answer: {str(e)}")
elif question:
    st.warning("Please process articles first before asking questions")
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def create_index(chunks, index_dir='index'):
    # Embedding model (lightweight, runs locally)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create FAISS index
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_dir)
    return vector_store

def load_and_split_documents(data_dir='data'):
    documents = []
    for filename in os.listdir(data_dir):
        if filename.endswith('.pdf'):
            loader = PyPDFLoader(os.path.join(data_dir, filename))
            docs = loader.load()
            documents.extend(docs)
            
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500, # Adjust based on needs
        chunk_overlap = 50 # Overlap for context community
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

if __name__ == "__main__":
    chunks = load_and_split_documents()
    create_index(chunks)
    print("Index created and saved.")
# query.py - updated for local pipeline (no API issues)

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFacePipeline   # <--- key import
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

load_dotenv()  # optional now, since no token needed

def load_index(index_dir="index"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(
        index_dir, 
        embeddings, 
        allow_dangerous_deserialization=True
    )

def get_qa_chain(vector_store):
    # Local pipeline - downloads model ~2.5GB on first run
    model_id = "google/flan-t5-base"  # or "google/flan-t5-large" for slow but more accurate
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.7,
        device=-1,           # -1 = CPU; change to 0 if you have GPU + CUDA
        do_sample=True
    )
    
    llm = HuggingFacePipeline(
        pipeline=pipe,
        model_kwargs={"temperature": 0.7},
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    return qa_chain

if __name__ == "__main__":
    vector_store = load_index()
    qa_chain = get_qa_chain(vector_store)
    
    query = "What is an algorithm?"  # your test query
    
    # Modern invocation (fixes deprecation warning)
    result = qa_chain.invoke({"query": query})
    
    print("Answer:", result["result"])
    print("\nSources:")
    for i, doc in enumerate(result["source_documents"]):
        print(f"[{i+1}] {doc.page_content[:150]}... (source: {doc.metadata.get('source', 'unknown')})")
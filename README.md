# RAG Document Q&A System

A simple Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents and ask natural language questions about their content.

## Features

- PDF document ingestion & chunking
- Semantic search using sentence-transformers + FAISS
- Local LLM inference with google/flan-t5-large (via Hugging Face Transformers)
- Clean Streamlit web interface
- Source document reference for every answer

## Tech Stack

- Python 3.10+
- LangChain & langchain-huggingface
- Sentence Transformers (all-MiniLM-L6-v2)
- FAISS (local vector store)
- Transformers (flan-t5-large)
- Streamlit

## Setup

```bash
# 1. Clone repo
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa

# 2. Create & activate virtual environment
python -m venv rag_env
source rag_env/bin/activate    # Windows: rag_env\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py


What I Learned / Challenges Overcome

Handling multiple LangChain deprecations & import changes (2025–2026 versions)
Managing local LLM loading in Streamlit (cache_resource + lazy loading)
Debugging torch multiprocessing issues on Windows
Building a complete end-to-end RAG pipeline from scratch

Feedback & contributions welcome!


### Next Steps (Choose 1–2 to level up)

1. **Improve speed** → switch to `flan-t5-base` or `google/flan-t5-small`
2. **Better generation** → try `mistralai/Mistral-7B-Instruct-v0.3` (needs more RAM/GPU)
3. **Add chat history** → use `ConversationBufferMemory` in LangChain
4. **Evaluation** → create 10 question-answer pairs and manually score relevance
5. **Deploy** → Hugging Face Spaces (free) or Render.com
6. **Move to more modern stack** → LlamaIndex + Ollama + local Llama 3.1 8B (very popular in 2026)

this project already shows real engineering maturity.

Happy coding! 🚀

```

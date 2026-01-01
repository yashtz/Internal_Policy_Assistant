# 🧠 Internal Policy Assistant (RAG-based GenAI App)

A Retrieval-Augmented Generation (RAG) based internal HR policy assistant that answers employee questions using company policy documents.

---

## 🚀 Features
- PDF document ingestion & chunking
- Sentence-transformer embeddings
- Semantic retrieval using cosine similarity
- Local LLM inference via Ollama (no API keys)
- Streamlit-based chat interface
- Fully offline & privacy-friendly

---

## 🏗️ Architecture
1. **User Query** 2. **Embedding Model** (SentenceTransformers)
3. **Vector Similarity Search**
4. **Relevant Policy Chunks**
5. **Local LLM** (Ollama – Phi-3 Mini)
6. **Grounded Answer**

---

## 🧰 Tech Stack
- Python 3.10
- SentenceTransformers
- PyTorch
- Ollama (Phi-3 Mini)
- Streamlit
- Pandas / NumPy

---

## ▶️ How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the local LLM
ollama run phi3:mini

# 3. Run the Streamlit app
python3.10 -m streamlit run app.py
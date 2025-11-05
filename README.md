# 📄 RAG Powered AI Knowledge Assistant

A **Retrieval Augmented Generation (RAG)** based research assistant that allows users to upload PDF documents and ask questions about the content.  
The system extracts text, creates embeddings, retrieves relevant text using **FAISS**, and generates grounded answers using **Llama models via OpenRouter**.

---

## 🚀 Features

- Upload & read PDF documents
- Extract and chunk document text
- Generate embeddings using SentenceTransformers (MiniLM)
- Vector search using FAISS
- Llama 3 via OpenRouter API
- Accurate answers grounded in PDF content (no hallucinations)
- Streamlit UI — clean and fast

---

## 🛠️ Tech Stack

| Component | Tool |
|----------|------|
Language Model | Llama (OpenRouter API)  
Embedding Model | SentenceTransformers (all-MiniLM-L6-v2)  
Vector Database | FAISS  
Frontend | Streamlit  
Environment | Python  
Architecture | RAG (Retrieval-Augmented Generation)  

---

## 📂 Project Structure
```
📦 RAG-Based-Research-Assistant
┣ 📜 app.py
┣ 📜 requirements.txt
┣ 📜 .gitignore
┣ 📜 .env (not included)
┗ 📜 README.md
```


---

## 🔧 Setup & Installation

### 1️⃣ Clone the repo

```bash
git clone https://github.com/Moin9054/RAG Powered AI Knowledge Assistant.git
cd RAG Powered AI Knowledge Assistant
```

### 2️⃣ Install dependencies
```
pip install -r requirements.txt
```

### 3️⃣ Add your OpenRouter API key

**Create a .env file:**
```
OPENROUTER_API_KEY=your_key_here
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct
```

### 4️⃣ Run the app
```
streamlit run app.py
```

## 🧠 How It Works

- Upload a PDF
- Extract text & split into chunks
- Create embeddings (MiniLM)
- Store vectors using FAISS
- Ask a question
- Retrieve best matching chunks
- Model answers using only PDF content

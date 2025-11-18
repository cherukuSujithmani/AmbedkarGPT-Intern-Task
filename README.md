# AmbedkarGPT - RAG-Based Q&A System

> A Retrieval-Augmented Generation (RAG) system for answering questions about Dr. B.R. Ambedkar's "Annihilation of Caste" speech using LangChain, ChromaDB, and Ollama.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)](https://www.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technical Stack](#️-technical-stack)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Example Q&A](#-example-qa)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

This project implements a **complete RAG (Retrieval-Augmented Generation) pipeline** that enables intelligent question-answering based on Dr. B.R. Ambedkar's seminal work. The system:

1. **Ingests** text from a speech document
2. **Chunks** the text into semantically meaningful segments
3. **Embeds** text chunks into vector representations
4. **Stores** embeddings in a local vector database
5. **Retrieves** relevant context based on user queries
6. **Generates** accurate answers using a local LLM

**Key Advantage**: 100% local execution - no API keys, no cloud services, no costs!

---

## ✨ Features

- 🚀 **Fully Local**: Runs entirely on your machine without internet dependency
- 💰 **Zero Cost**: No API keys or subscriptions required
- 🔒 **Privacy-First**: Your data never leaves your computer
- 📚 **Contextual Answers**: Responses based solely on provided text
- 🎯 **Source Attribution**: Shows exact text sources for each answer
- ⚡ **Fast Retrieval**: Vector similarity search with ChromaDB
- 🤖 **Powerful LLM**: Uses Mistral 7B via Ollama
- 🔄 **Persistent Storage**: Build database once, use repeatedly

---

## 🛠️ Technical Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Language** | Python 3.8+ | Core programming language |
| **Framework** | LangChain (LCEL) | RAG pipeline orchestration |
| **Vector DB** | ChromaDB | Local persistent vector storage |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Text-to-vector conversion |
| **LLM** | Ollama (Mistral 7B) | Answer generation |
| **Text Processing** | LangChain Text Splitters | Document chunking |

---

## 📦 Prerequisites

### 1. Python 3.8 or Higher

Check your Python version:
```bash
python --version
```

If not installed, download from [python.org](https://www.python.org/downloads/)

### 2. Ollama Installation

Ollama provides local LLM execution. Install based on your OS:

**🪟 Windows:**
- Download installer from [ollama.ai](https://ollama.ai)
- Run the installer
- Ollama will start automatically

**🍎 macOS:**
```bash
brew install ollama
```

**🐧 Linux:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### 3. Download Mistral Model

After installing Ollama, pull the Mistral model:
```bash
ollama pull mistral
```

**Verify installation:**
```bash
ollama list
```

Expected output:
```
NAME              ID              SIZE      MODIFIED
mistral:latest    6577803aa9a0    4.4 GB    X minutes ago
```

---

## 🚀 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/cherukuSujithmani/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task
```

### Step 2: Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Packages installed:**
- `langchain-text-splitters` - Text chunking utilities
- `langchain-huggingface` - HuggingFace embeddings integration
- `langchain-chroma` - ChromaDB vector store
- `langchain-ollama` - Ollama LLM integration
- `langchain-core` - Core LangChain components
- `chromadb` - Vector database backend
- `sentence-transformers` - Embedding model

**Installation time:** ~2-3 minutes (depending on internet speed)

---

## 💻 Usage

### First Time Setup: Build Vector Database

**⚠️ Run this only ONCE (or when you update speech.txt):**

```bash
python main.py --build
```

**What happens:**
1. Loads `speech.txt` (Dr. Ambedkar's speech)
2. Splits text into 400-character chunks with 50-character overlap
3. Downloads HuggingFace embedding model (~90MB, first time only)
4. Generates vector embeddings for each chunk
5. Stores embeddings in `./chroma_db/` directory

**Expected output:**
```
[*] Splitting text into chunks...
[*] Loading HuggingFace embedding model...
[*] Building Chroma vectorstore at: ./chroma_db
[+] Vectorstore created successfully!

[+] Database built successfully!
Now run: python main.py
```

⏱️ **Time:** 1-2 minutes (first run); ~10 seconds (subsequent builds)

---

### Start Q&A Session

```bash
python main.py
```

**Expected output:**
```
[*] Loading existing ChromaDB from ./chroma_db...
[*] Loading Ollama LLM model: mistral

=== Q&A Chat (type 'exit' to quit) ===

You: 
```

---

### Interactive Chat

Type your questions and press Enter:

```
You: What is the real remedy according to the text?

[*] Processing your question...

Answer:
The real remedy is to destroy the belief in the sanctity of the shastras. 
According to the context, people must take a stand against the scriptures 
and stop believing in them to eliminate the caste system.

--- Sources ---
[1] The real remedy is to destroy the belief in the sanctity of the 
shastras. How do you expect to succeed if you allow the shastras to 
continue to be held as sacred and infallible?...

[2] So long as people believe in the sanctity of the shastras, they 
will never be able to get rid of caste...

You: exit
Bye!
```

---

## 📁 Project Structure

```
ambedkargpt/
│
├── main.py                 # Main application code
├── requirements.txt        # Python dependencies
├── README.md              # This documentation
├── speech.txt             # Source text (Ambedkar's speech)
│
├── chroma_db/             # Vector database (created after --build)
│   ├── chroma.sqlite3     # SQLite database
│   └── ...                # Vector index files
│
└── venv/                  # Virtual environment (not in git)
```

---

## 🔍 How It Works

### RAG Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INDEXING PHASE (--build)                  │
└─────────────────────────────────────────────────────────────┘

speech.txt → Text Splitter → Chunks → HuggingFace Embeddings
                                              ↓
                                         Vector DB
                                        (ChromaDB)

┌─────────────────────────────────────────────────────────────┐
│                    QUERY PHASE (main.py)                     │
└─────────────────────────────────────────────────────────────┘

User Question → Embedding → Vector Search → Top-3 Chunks
                                                  ↓
                                    [Context + Question]
                                                  ↓
                                      LLM (Mistral 7B)
                                                  ↓
                                        Generated Answer
                                                  ↓
                                        Display to User
                                        + Show Sources
```

### Component Details

#### 1. **Text Splitting**
- **Method**: Character-based splitting
- **Chunk Size**: 400 characters
- **Overlap**: 50 characters (ensures context continuity)
- **Why**: Balances context size with retrieval precision

#### 2. **Embeddings**
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions**: 384
- **Speed**: ~1000 sentences/second
- **Size**: 90MB (downloaded once)

#### 3. **Vector Database**
- **Engine**: ChromaDB (SQLite + HNSW index)
- **Storage**: Local filesystem (`./chroma_db/`)
- **Persistence**: Data persists across sessions
- **Search**: Cosine similarity

#### 4. **Retrieval**
- **Method**: Semantic similarity search
- **Top-K**: 3 most relevant chunks
- **Algorithm**: HNSW (Hierarchical Navigable Small World)

#### 5. **LLM Generation**
- **Model**: Mistral 7B (via Ollama)
- **Context Window**: 8192 tokens
- **Parameters**: 7 billion
- **Memory**: ~4GB RAM required

---

## 💬 Example Q&A

### Question 1: Basic Factual
```
You: What is the real remedy mentioned in the text?

Answer: The real remedy is to destroy the belief in the sanctity 
of the shastras.
```

### Question 2: Analytical
```
You: What choice does the text present regarding caste and shastras?

Answer: The text presents two choices: either stop the practice of 
caste, or stop believing in the sanctity of the shastras. According 
to the context, you cannot have both.
```

### Question 3: Comparative
```
You: What comparison is made about social reform?

Answer: Social reform is compared to the work of a gardener who 
constantly prunes leaves and branches without attacking the roots. 
This metaphor illustrates that social reform addresses surface 
issues without tackling the fundamental problem.
```

### Question 4: Critical
```
You: Is caste a problem of social reform?

Answer: No, according to the text, the problem of caste is not a 
problem of social reform. It is a problem of overthrowing the 
authority of the shastras.
```

---

## ⚙️ Configuration

Modify these constants in `main.py` to customize behavior:

```python
# File paths
SPEECH_FILE = "speech.txt"          # Input document
PERSIST_DIR = "./chroma_db"         # Database location

# Models
HUGGINGFACE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "mistral"            # Can use: mistral, llama2, etc.

# Text processing
CHUNK_SIZE = 400                    # Characters per chunk
CHUNK_OVERLAP = 50                  # Overlap between chunks

# Retrieval
k = 3                               # Number of chunks to retrieve
```

### Using Different LLM Models

To use a different Ollama model:

```bash
# Download alternative model
ollama pull llama2

# Update main.py
OLLAMA_MODEL = "llama2"
```

Available models: `mistral`, `llama2`, `codellama`, `neural-chat`, etc.

---

## 🐛 Troubleshooting

### Issue: `ModuleNotFoundError`

**Problem**: Python packages not installed

**Solution**:
```bash
pip install -r requirements.txt
```

---

### Issue: `Ollama connection error`

**Problem**: Ollama service not running

**Solution**:
```bash
# Check if Ollama is installed
ollama list

# Ollama usually auto-starts, but if not:
# Windows: Restart Ollama from Start Menu
# Linux/Mac:
ollama serve
```

---

### Issue: `Vectorstore missing`

**Problem**: Database not built yet

**Solution**:
```bash
python main.py --build
```

---

### Issue: Slow first run

**Cause**: Initial downloads
- HuggingFace model: ~90MB
- Mistral loading: ~10 seconds

**Solution**: Be patient on first run. Subsequent runs are fast!

---

### Issue: Out of memory

**Problem**: Mistral requires ~4GB RAM

**Solution**: Use a smaller model:
```bash
ollama pull phi
# Update OLLAMA_MODEL = "phi" in main.py
```

---

### Issue: Wrong answers

**Problem**: Question not related to text content

**Expected Behavior**: System should say it cannot answer

**Solution**: Ensure questions are relevant to the speech content

---

## 🧪 Testing Checklist

Before submitting, verify these work:

- [ ] `python main.py --build` creates `chroma_db/` folder
- [ ] `python main.py` starts without errors
- [ ] Questions return relevant answers
- [ ] Source documents are displayed
- [ ] `exit` command quits properly
- [ ] Rebuild updates database correctly

---

## 📚 Learning Resources

- **LangChain Docs**: [docs.langchain.com](https://docs.langchain.com)
- **ChromaDB Guide**: [docs.trychroma.com](https://docs.trychroma.com)
- **Ollama Models**: [ollama.ai/library](https://ollama.ai/library)
- **RAG Fundamentals**: [LangChain RAG Tutorial](https://python.langchain.com/docs/use_cases/question_answering/)

---

## 🎓 Key Concepts Demonstrated

This project showcases:

✅ **Retrieval-Augmented Generation (RAG)** architecture  
✅ **Vector embeddings** for semantic search  
✅ **Local LLM deployment** with Ollama  
✅ **Persistent vector storage** with ChromaDB  
✅ **LangChain Expression Language (LCEL)** for pipelines  
✅ **Text chunking** strategies for better retrieval  
✅ **Source attribution** for transparency  

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- [ ] Add support for multiple documents
- [ ] Implement conversation history
- [ ] Add web interface (Streamlit/Gradio)
- [ ] Support for PDF/DOCX files
- [ ] Advanced chunking strategies
- [ ] Query refinement and follow-ups

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Dr. B.R. Ambedkar** - For the profound text from "Annihilation of Caste"
- **LangChain** - For the excellent RAG framework
- **Ollama** - For making local LLM deployment accessible
- **ChromaDB** - For the fast, embedded vector database
- **HuggingFace** - For open-source embedding models

---

## 👤 Author

**[ Sujith Mani Cheruku  ]**

- GitHub: [@cherukusujithmani]( https://github.com/cherukuSujithmani )
- LinkedIn: [cheruku sujith ]( https://www.linkedin.com/in/sujithmani/ )
- Email: cherukusujithmani@gmail.com

---

## 📊 Project Stats

- **Lines of Code**: ~150
- **Dependencies**: 7 packages
- **Build Time**: ~2 minutes (first time)
- **Query Time**: ~2-5 seconds per question
- **Database Size**: ~500KB (for provided text)
- **LLM Size**: 4.4GB (Mistral model)

---

## 🚀 Future Enhancements

### Phase 2 Ideas:
1. **Multi-document support**: Ingest multiple speeches
2. **Web UI**: Streamlit/Gradio interface
3. **Conversation memory**: Multi-turn dialogues
4. **Advanced retrieval**: Hybrid search (vector + keyword)
5. **Answer evaluation**: Confidence scores
6. **Export functionality**: Save Q&A sessions

---

<div align="center">

**⭐ If you found this helpful, please star the repository! ⭐**

Made with ❤️ for the Ambedkar Internship Task

</div>
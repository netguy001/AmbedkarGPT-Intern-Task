# AmbedkarGPT - RAG-based Q&A System

**AI Intern Assignment for Kalpit Pvt Ltd, UK**

A command-line Question & Answer system built using Retrieval-Augmented Generation (RAG) pipeline. This system ingests text from Dr. B.R. Ambedkar's "Annihilation of Caste" speech and answers questions based solely on that content.

---

## 🎯 Project Overview

This project demonstrates the implementation of a complete RAG pipeline using:
- **LangChain** - Framework for orchestrating the RAG pipeline
- **ChromaDB** - Local vector database for storing embeddings
- **HuggingFace Embeddings** - Using `sentence-transformers/all-MiniLM-L6-v2`
- **Ollama with Mistral 7B** - Local LLM for answer generation

---

## ✨ Features

- ✅ Document loading and intelligent text chunking
- ✅ Local embedding generation (no API keys required)
- ✅ Persistent vector storage with ChromaDB
- ✅ Semantic search for relevant context retrieval
- ✅ LLM-powered answer generation
- ✅ Interactive command-line interface
- ✅ Fully local operation (no external API calls)

---

## 📋 Prerequisites

### System Requirements
- Python 3.8 or higher
- 4GB RAM minimum
- ~2GB disk space for models

### Software Requirements
- **Ollama** installed and running
- **Mistral 7B model** downloaded via Ollama

---

## 🚀 Installation & Setup

### Step 1: Install Ollama

If you haven't already installed Ollama:

```bash
# Linux/Mac
curl -fsSL https://ollama.ai/install.sh | sh

# Windows
# Download from https://ollama.ai/download
```

### Step 2: Pull Mistral Model

```bash
ollama pull mistral
```

Verify installation:
```bash
ollama list
```

### Step 3: Clone This Repository

```bash
git clone https://github.com/YOUR_USERNAME/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task
```

### Step 4: Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** First-time installation may take 5-10 minutes as it downloads the embedding model (~90MB).

---

## 📁 Project Structure

```
AmbedkarGPT-Intern-Task/
│
├── main.py              # Main application code
├── speech.txt           # Input text from Ambedkar's speech
├── requirements.txt     # Python dependencies
├── README.md           # This file
│
└── chroma_db/          # (Auto-generated) Vector database storage
    └── ...
```

---

## 🎮 Usage

### Running the Application

1. **Ensure Ollama is running:**
   ```bash
   ollama serve
   ```
   (Keep this terminal open)

2. **In a new terminal, run the application:**
   ```bash
   python main.py
   ```

### First Run
On the first run, the system will:
1. Load the speech text
2. Split it into chunks
3. Generate embeddings
4. Create and persist the vector database
5. Initialize the LLM
6. Start the interactive Q&A session

**Note:** The first run takes 2-3 minutes for model loading and vector creation.

### Subsequent Runs
The vector database is saved locally, so subsequent runs are much faster (10-15 seconds).

---

## 💬 Example Questions to Ask

Once the system is running, try these questions:

```
Your Question: What is the real remedy according to Ambedkar?

Your Question: What does Ambedkar say about the shastras?

Your Question: Why does Ambedkar compare social reform to a gardener?

Your Question: What is the real enemy according to the text?

Your Question: Can you keep both caste practice and belief in shastras?
```

Type `quit`, `exit`, or `q` to end the session.

---

## 🔧 Technical Details

### RAG Pipeline Components

1. **Document Loading**
   - Uses `TextLoader` from LangChain
   - Loads `speech.txt` with UTF-8 encoding

2. **Text Splitting**
   - `CharacterTextSplitter` with 500 character chunks
   - 50 character overlap to maintain context

3. **Embeddings**
   - Model: `sentence-transformers/all-MiniLM-L6-v2`
   - Dimension: 384
   - Runs on CPU (no GPU required)

4. **Vector Store**
   - ChromaDB for local storage
   - Persisted to `./chroma_db` directory
   - Supports semantic similarity search

5. **LLM**
   - Ollama with Mistral 7B model
   - Temperature: 0.2 (for focused answers)
   - Runs completely locally

6. **Retrieval**
   - Top-k retrieval (k=3)
   - Returns most relevant text chunks
   - Includes source document tracking

---

## 🐛 Troubleshooting

### Issue: "Failed to initialize Ollama LLM"
**Solution:** 
- Ensure Ollama is running: `ollama serve`
- Verify Mistral is installed: `ollama list`
- Pull Mistral if needed: `ollama pull mistral`

### Issue: "speech.txt not found"
**Solution:** 
- Ensure `speech.txt` exists in the project directory
- Check file name spelling (case-sensitive on Linux/Mac)

### Issue: Slow response times
**Solution:**
- First query is always slower (model loading)
- Subsequent queries should be faster
- Close other heavy applications
- Consider using GPU if available (modify `model_kwargs` in code)

### Issue: Module import errors
**Solution:**
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

### Issue: ChromaDB errors
**Solution:**
```bash
# Delete the vector database and recreate
rm -rf chroma_db/
python main.py
```

---

## 🎯 Key Learning Outcomes

This project demonstrates understanding of:

- ✅ **RAG Architecture**: Document retrieval + LLM generation
- ✅ **Vector Embeddings**: Converting text to numerical representations
- ✅ **Semantic Search**: Finding relevant content based on meaning
- ✅ **LangChain Framework**: Chaining multiple AI components
- ✅ **Local AI Operations**: Running AI without cloud dependencies
- ✅ **Python Best Practices**: Clean code, documentation, error handling

---

## 📝 Assignment Compliance Checklist

- ✅ Python 3.8+
- ✅ LangChain framework for RAG orchestration
- ✅ ChromaDB as vector store
- ✅ HuggingFace embeddings (all-MiniLM-L6-v2)
- ✅ Ollama with Mistral 7B
- ✅ Well-commented code
- ✅ requirements.txt with all dependencies
- ✅ Detailed README.md
- ✅ speech.txt included
- ✅ No API keys required
- ✅ Fully functional prototype

---

## 🔮 Future Enhancements

Potential improvements for this system:
- Add support for multiple documents
- Implement conversation history/memory
- Add web interface using Streamlit/Gradio
- Support for PDF/DOCX input files
- Query refinement and follow-up questions
- Export conversation history
- Add evaluation metrics (relevance, accuracy)

---

## 📚 References

- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Ollama Documentation](https://ollama.ai/)
- [Sentence Transformers](https://www.sbert.net/)

---

## 👤 Author

**Your Name**  
AI Intern Candidate  
Assignment for Kalpit Pvt Ltd, UK

---

## 📧 Contact

For questions regarding this assignment:
- **Hiring Manager:** kalpiksingh2005@gmail.com
- **Repository:** [GitHub Link]

---

## 📜 License

This project is created for educational purposes as part of the Kalpit Pvt Ltd AI Intern hiring process.

---

**Note:** This is a prototype demonstration system built for learning purposes. It showcases fundamental RAG concepts and is not intended for production use.
# Marginalia: Ask Questions About Your PDFs

An industry-standard, beginner-friendly **Generative AI PDF Question-Answering Chatbot** built with **Retrieval-Augmented Generation (RAG)**. Upload one or more PDF documents, index their contents into a local **ChromaDB** vector database using **Google Gemini Embeddings**, and ask natural-language questions answered strictly from your documents by **Google Gemini** via **LangChain** and **Streamlit**.

---

## Project Objectives

- Enable users to upload one or multiple PDF files through a clean web interface.
- Extract, clean, and chunk PDF text while preserving source filename and page number metadata.
- Convert text chunks into vector embeddings using Google Gemini Embeddings (`gemini-embedding-001`) and store them locally in ChromaDB.
- Retrieve only the most semantically relevant chunks for a user's question (filtering out irrelevant noise).
- Generate accurate, grounded answers with source citations using Google Gemini (`gemini-3.5-flash-lite`), and clearly admit when the uploaded documents do not contain enough information.

---

## Technology Stack

| Layer | Technology | Role in This Project |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core programming language |
| **LLM** | Google Gemini API (`gemini-3.5-flash-lite`) | Generates grounded answers from retrieved context |
| **Embeddings** | Google Gemini Embeddings (`gemini-embedding-001`) | Converts PDF chunks and user questions into vectors |
| **Orchestration** | LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`, `langchain-google-genai`, `langchain-chroma`) | Connects text splitting, embeddings, vector retrieval, and LLM prompts |
| **Vector Database** | ChromaDB | Stores document embeddings and metadata locally for fast semantic search |
| **PDF Processing** | PyPDF (`pypdf`) | Extracts text page-by-page from uploaded PDF files |
| **Frontend** | Streamlit | Provides the interactive web UI and chat interface |
| **Secrets & Env** | `python-dotenv` | Loads `GOOGLE_API_KEY` from `.env` locally (and falls back to `st.secrets` in cloud) |
| **Deployment** | Streamlit Community Cloud | Hosts the web app publicly from GitHub |

---

## Architecture & How RAG Works

```text
[PDF Upload] -> [PyPDF Text Extraction & Cleaning] -> [Recursive Text Chunking]
                                                               |
                                                               v
[ChromaDB Vector Store] <--- [Gemini Embeddings (gemini-embedding-001)]
         ^
         | (Cosine Similarity Search + Threshold Filter)
[User Question] -> [Gemini Embeddings] -> [Top-K Relevant Chunks]
                                                   |
                                                   v
[Streamlit Chat UI] <--- [Grounded Answer + Sources] <--- [Gemini LLM]
```

### Step-by-Step Workflow

1. **Upload PDFs:** Users upload one or more PDF files in the Streamlit sidebar.
2. **Validate & Extract:** `pypdf.PdfReader` validates the PDF and extracts text page-by-page, attaching `source` (filename) and `page` metadata.
3. **Clean & Split:** Text is cleaned and split into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using `RecursiveCharacterTextSplitter`.
4. **Embed Chunks:** `GoogleGenerativeAIEmbeddings` converts each chunk into a numerical vector representation.
5. **Store in ChromaDB:** Vectors, chunk text, and metadata are persisted locally in `./chroma_db` using cosine distance.
6. **Embed Question:** When a user asks a question, the same Gemini embedding model converts the question into a vector.
7. **Semantic Search & Filtering:** ChromaDB finds the top `k=4` most similar chunks and filters out chunks below `similarity_threshold=0.35`.
8. **Grounded Generation:** Relevant chunks and the user's question are passed into a strict `ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser` LangChain LCEL pipeline.
9. **Cite Sources:** Streamlit displays Gemini's answer alongside clickable source badges and expandable retrieved excerpts. If no chunks match, the chatbot refuses to guess.

---

## Project Folder Structure

```text
marginalia/
├── app.py               # Main Streamlit frontend UI and chat interface
├── rag_pipeline.py      # Complete RAG ingestion, ChromaDB indexing, and QA logic
├── config.py            # Secure API key loading and central configuration settings
├── requirements.txt     # Compatible Python package dependencies
├── .env                 # Local private API key (ignored by Git)
├── .env.example         # Template showing required environment variables
├── .gitignore           # Prevents secrets, venv, caches, and local DBs from being pushed
├── README.md            # Project documentation and setup/deployment guide
├── data/                # Stores uploaded PDF files locally
└── chroma_db/           # Local persistent ChromaDB vector storage
```

---

## Core Concepts Explained Simply

- **LLM (Large Language Model):** An AI trained on vast amounts of text that can understand questions and write human-like responses.
- **Gemini:** Google's family of multimodal AI models accessed via the Google Gemini API.
- **LangChain:** A Python framework that provides standard building blocks (document splitters, prompt templates, model wrappers, vector store connectors) to wire GenAI apps cleanly.
- **RAG (Retrieval-Augmented Generation):** Instead of relying on an LLM's memory alone, RAG first *retrieves* relevant passages from your own documents and feeds them to the LLM to *generate* a factual, grounded answer.
- **Tokens:** Small pieces of text (roughly 3–4 characters or ~3/4 of a word in English) that models read, process, and bill against.
- **Embeddings:** Lists of numbers (vectors) that capture the *meaning* of text so similar concepts sit close together mathematically.
- **Vector Database (ChromaDB):** A specialized database built to store embeddings and search them by meaning rather than exact keyword matching.
- **Semantic Search:** Searching by *intent and meaning* (e.g., matching "salary" with "compensation") using vector similarity.
- **Document Chunking:** Splitting long PDFs into smaller overlapping pieces so retrieval finds precise paragraphs without overflowing the LLM's context window.
- **Deployment:** Publishing your local code to a cloud server (like Streamlit Community Cloud) so anyone can use it via a public URL.

---

## Local Setup & Running in VS Code (Windows)

### 1. Open the Project in VS Code
1. Open **Visual Studio Code**.
2. Click **File > Open Folder...** and select the `marginalia` folder.
3. Open the VS Code integrated terminal using **`Ctrl + ~`** (or **Terminal > New Terminal**).

### 2. Create and Activate a Python Virtual Environment
In the VS Code PowerShell terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then re-run `.\.venv\Scripts\Activate.ps1`.)*

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Obtain a Google Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/).
2. Sign in with your Google account.
3. Click **Get API key** -> **Create API key**.
4. Copy the generated key (keep it private!).

### 5. Configure `.env`
Open `.env` in VS Code (or copy `.env.example` to `.env`) and replace the placeholder with your real key:

```env
GOOGLE_API_KEY=AIzaSyYourRealKeyHere
```

### 6. Run the Application

```powershell
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## How to Use the Chatbot

1. In the left sidebar, click **Browse files** and select one or more `.pdf` files.
2. Click **🚀 Process Documents** and wait for the indexing confirmation message.
3. Type a question in the chat box at the bottom and press **Enter**.
4. Expand **View retrieved source excerpts** under any answer to inspect the exact PDF name, page number, and text snippet used.
5. Use **🗑️ Clear Chat History** to reset the conversation or **♻️ Reset Knowledge Base** to remove indexed documents.

---

## Deploying to Streamlit Community Cloud

### 1. Push Your Code to GitHub
1. Verify `.gitignore` is present so `.env`, `.venv/`, `chroma_db/`, and `data/*.pdf` are **not** uploaded.
2. Create a new repository on [GitHub](https://github.com/new) named `marginalia`.
3. In VS Code terminal:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: Marginalia"
   git branch -M main
   git remote add origin https://github.com/<your-username>/marginalia.git
   git push -u origin main
   ```

### 2. Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** -> **Yup, I have an app**.
3. Select your repository (`marginalia`), branch (`main`), and main file (`app.py`).
4. Click **Advanced settings...** -> **Secrets** and add:
   ```toml
   GOOGLE_API_KEY = "your_actual_gemini_api_key_here"
   ```
5. Click **Deploy!** and wait for the build to finish. You will receive a public URL such as `https://your-app-name.streamlit.app`.

### Important Storage Limitation on Streamlit Community Cloud
Streamlit Community Cloud runs your app in an **ephemeral container**:
- Local files written at runtime (`chroma_db/` and `data/*.pdf`) work during an active session, **but they are wiped whenever the app restarts, sleeps due to inactivity, or redeploys**.
- **Recommended Upgrade Path for Production:** To keep documents permanently across restarts or share a persistent knowledge base across users, replace local `persist_directory` ChromaDB with a managed vector database such as **Chroma Cloud**, **Pinecone**, **Qdrant Cloud**, or **Weaviate Cloud**, and store uploaded PDFs in object storage such as **AWS S3** or **Google Cloud Storage**.

---

## Common Errors & Solutions

| Error | Cause | Solution |
| :--- | :--- | :--- |
| **Missing or placeholder `GOOGLE_API_KEY`** | `.env` still has `your_gemini_api_key_here` or Streamlit Secrets is empty | Add your real key to `.env` (locally) or App Settings -> Secrets (cloud). |
| **Authentication failed (`401`/`403`/`API_KEY_INVALID`)** | Typo in API key or revoked key | Generate a fresh key in Google AI Studio and update `.env`. |
| **Rate limit / quota exceeded (`429`)** | Too many requests in a short window on free tier | Wait 30–60 seconds and retry, or upload fewer/smaller PDFs at once. |
| **No readable text found in PDF** | PDF is scanned images without embedded text | Run OCR on the PDF (e.g., Adobe/PDF24/Tesseract) before uploading. |
| **Corrupted or password-protected PDF** | File is damaged or encrypted | Re-export the PDF or remove the password before uploading. |
| **`ModuleNotFoundError`** | Virtual environment is not activated or packages weren't installed | Activate `.venv` (`.\.venv\Scripts\Activate.ps1`) and run `pip install -r requirements.txt`. |

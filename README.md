# RAG_Pipeline

# HEC AI Chatbot: A Retrieval-Augmented Generation (RAG) System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An advanced AI chatbot designed to provide fast and accurate answers from a vast repository of Higher Education Commission (HEC) documents. This project leverages a sophisticated Retrieval-Augmented Generation (RAG) pipeline to query complex PDFs, including annual reports and scorecards, delivering concise information to users.

![Chatbot Demo Screenshot](https://raw.githubusercontent.com/username/repo/main/chatbot_screenshot.png) 
*Note: You will need to replace the screenshot URL above with a real screenshot of your app.*

**[► View Live Demo](https://your-app-url.streamlit.app)** *(Replace with your Streamlit Community Cloud URL)*

## ✨ Key Features

-   **Advanced RAG Pipeline:** Moves beyond simple semantic search by using a multi-stage process to find the most relevant context for generating accurate answers.
-   **Intelligent Document Processing:** Automatically ingests and parses complex PDF files, extracting not only text but also structured data from tables.
-   **High-Accuracy Retrieval:**
    -   **Stage 1 (Semantic Search):** Uses `Sentence-Transformers` and `FAISS` for fast, broad retrieval of potentially relevant text chunks.
    -   **Stage 2 (Re-ranking):** Employs a `Cross-Encoder` model to re-rank the initial results, ensuring only the most contextually relevant information is passed to the LLM.
-   **Cost & Usage Management:**
    -   **Token Limiting:** Implements a strict, persistent daily token limit (e.g., 100,000 tokens) for each user.
    -   **User Tracking:** Identifies users by session ID (for local testing) or IP address (when deployed) to enforce fair usage policies.
    -   **Daily Reset:** The token count for all users automatically resets to zero at the start of each day.
-   **Interactive Frontend:** A clean, user-friendly chat interface built with Streamlit.
-   **Powered by Gemini:** Integrates Google's powerful Gemini Flash model for fast and factual answer generation.

## ⚙️ How It Works: The RAG Architecture

This chatbot doesn't just pass a question to an LLM. It follows a structured pipeline to ensure the answers are grounded in the provided documents.

1.  **User Query:** The user asks a question through the Streamlit interface.
2.  **Intent Filtering:** The system first identifies core entities (e.g., "ORIC", "BIC") in the query to narrow the search scope to relevant document indexes.
3.  **Candidate Retrieval (FAISS):** The query is embedded into a vector and compared against the pre-indexed document chunks using FAISS for a high-speed similarity search. A large set of candidate chunks is retrieved.
4.  **Re-Ranking (Cross-Encoder):** The initial candidates are passed to a more powerful Cross-Encoder model, which re-evaluates the relevance of each chunk in relation to the query, providing a much more accurate ranking.
5.  **Context Assembly:** The top-ranked, most relevant text chunks are compiled into a concise context block.
6.  **Prompt Engineering & LLM Generation:** The context, along with the original question and a set of strict instructions, is sent to the Gemini API.
7.  **Final Answer:** The LLM generates an answer based *only* on the provided context, which is then displayed to the user.

## 🛠️ Technology Stack

-   **Backend:** Python
-   **Frontend:** Streamlit
-   **AI & ML:**
    -   **LLM:** Google Gemini 1.5 Flash
    -   **Embeddings:** Sentence-Transformers (`all-mpnet-base-v2`)
    -   **Vector Store:** FAISS (Facebook AI Similarity Search)
    -   **Re-ranking:** Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)
-   **Data Processing:** PDFPlumber, NumPy
-   **Deployment:** Streamlit Community Cloud

## 🚀 Getting Started Locally

Follow these steps to set up and run the project on your local machine.

### Prerequisites

-   Python 3.9+
-   Git

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name```

### 2. Set Up a Virtual Environment

It's highly recommended to use a virtual environment.

```bash
# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies

Install all the required libraries from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 4. Prepare Your Documents

Place your PDF files into the corresponding directories. The application will automatically find and index them.

```
/
├── ORIC/
│   ├── report1.pdf
│   └── report2.pdf
├── BIC/
│   └── report3.pdf
└── ...
```

### 5. Configure Environment Variables

Create a file named `.env` in the root of the project directory. This file will store your secret API key.

```
GEMINI_API_KEY="YOUR_GOOGLE_GEMINI_API_KEY"```

### 6. Run the Application

The first time you run the app, it will take some time to process your PDFs and build the FAISS indexes. These indexes will be saved in the `indexes/` directory for faster startup on subsequent runs.

```bash
streamlit run app.py
```

Your chatbot should now be running and accessible in your web browser!

## ☁️ Deployment

This application is designed for easy deployment on [Streamlit Community Cloud](https://share.streamlit.io/).

-   **Dependencies:** The `requirements.txt` file ensures all necessary libraries are installed.
-   **Secrets:** The `GEMINI_API_KEY` must be configured in the Streamlit Cloud "Secrets" management instead of using a `.env` file.
-   **Ephemeral Filesystem:** Note that Streamlit Cloud has an ephemeral filesystem. This means the indexes and the `token_usage.json` file will be rebuilt/recreated whenever the app restarts. For a production environment, the token tracking mechanism should be migrated to a persistent database (e.g., Supabase, Firebase).

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

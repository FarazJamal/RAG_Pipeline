import os
import json
import requests
import numpy as np
import pdfplumber
import faiss
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
import re
import pickle
from collections import defaultdict


# ------------- CONFIG -------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("Gemini API key not found in .env file.")
    st.stop()

INDEX_DIR = Path("indexes")
INDEX_DIR.mkdir(exist_ok=True)
ORIC_INDEX_PATH = INDEX_DIR / "oric_index"
BIC_INDEX_PATH = INDEX_DIR / "bic_index"
HEC_DOC_INDEX_PATH = INDEX_DIR / "hec_document_embeddings"
HEC_QA_INDEX_PATH = INDEX_DIR / "hec_qa_embeddings"
NCE_COE_DOC_INDEX_PATH = INDEX_DIR / "nce_coe_document_embeddings"
NCE_COE_QA_INDEX_PATH = INDEX_DIR / "nce_coe_qa_embeddings"
ORIC_DOC_INDEX_PATH = INDEX_DIR / "oric_document_embeddings"
ORIC_QA_INDEX_PATH = INDEX_DIR / "oric_qa_embeddings"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


# ------------- HELPERS -------------
def list_pdfs(folder: str) -> list[str]:
    """List all PDF files in a folder recursively."""
    folder_path = Path(folder)
    return [str(p.resolve()) for p in folder_path.glob("**/*.pdf") if p.suffix.lower() == ".pdf"]


def extract_fiscal_year_from_path(path: str,  text: str = "") -> str:
    """Extracts a fiscal year like '2022-23' from a file path."""
    # This regex looks for four digits, an optional hyphen/space, and two more digits
    filename = os.path.basename(path).lower()
    combined = f"{filename} {text}".lower()

    # Match patterns like 2023-24, 2023/24, 2023–24, FY2023-24, etc.
    match = re.search(r'(20\d{2})\s*[-_/–]?\s*(\d{2,4})', combined)
    if match:
        y1 = match.group(1)
        y2 = match.group(2)
        if len(y2) == 2:
            y2 = y1[:2] + y2
        return f"{y1}-{y2}"
    return "N/A"


def expand_fiscal_year_context(user_query: str, core_entity: str, target_indexes: dict, base_results: list[tuple[dict, float]]):
    """
    Ensures all fiscal years of the same entity (e.g., NED University)
    are included in context — even if not highly ranked initially.
    """
    if not core_entity:
        return base_results

    seen_texts = {m.get("text", "").strip() for m, _ in base_results}
    all_results = list(base_results)  # start with existing

    for key, index in target_indexes.items():
        if not index or not index.metadatas:
            continue

        for doc in index.metadatas:
            txt = doc.get("text", "")
            if not txt or txt.strip() in seen_texts:
                continue

            # Include docs mentioning the same entity and a fiscal year pattern
            if re.search(r'20\d{2}\s*[-_/–]\s*\d{2,4}', txt):
                if any(
                    key in txt.lower()
                    for key in core_entity.split()[:3]  # match partial tokens of entity
                ):
                    all_results.append((doc, 0.45))
                all_results.append((doc, 0.45))  # small score boost to keep all years

    return all_results



def extract_text_from_pdf(path: str) -> list[dict]:
    """
    Extracts structured text from a PDF, intelligently distinguishing between
    summary tables and detailed scorecard tables to preserve context.
    """
    fiscal_year = extract_fiscal_year_from_path(path, text="")
    docs = []
    
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            
            full_text = page.extract_text(x_tolerance=1) or ""
            tables = page.extract_tables()

            for table in tables:
                if not table or len(table) < 2:
                    continue
                
                headers = [h.strip().lower() for h in table[0] if h and h.strip()]
                if not headers:
                    continue
                

                # Define keywords that indicate a detailed scorecard
                KPI_KEYWORDS = {'kpi', 'criteria', 'metric', 'indicator', 'max score', 'weightage'}
                
                # Check if this is a detailed scorecard table
                is_detailed_scorecard = any(keyword in header for keyword in KPI_KEYWORDS for header in headers)

                # Remove the raw table text from the main text to avoid duplication
                table_as_raw_text = "\n".join(["\t".join(map(str, row)) for row in table])
                full_text = full_text.replace(table_as_raw_text, "")

                if is_detailed_scorecard:

                    table_description = f"Detailed scorecard from page {i}:\n"
                    header_line = " | ".join([str(h or '').strip() for h in table[0]])
                    
                    table_description += header_line + "\n"
                    table_description += "-" * len(header_line) + "\n"
                    
                    for row in table[1:]:
                        row_line = " | ".join([str(cell or '').strip() for cell in row])
                        table_description += row_line + "\n"

                    docs.append({
                        "text": table_description,
                        "source": path,
                        "page": i,
                        "fiscal_year": fiscal_year
                    })
                else:
    
                    original_headers = [h.strip() for h in table[0] if h and h.strip()]
                    for row in table[1:]:
                        row_data = {header: str(cell).strip() for header, cell in zip(original_headers, row) if cell}
                        
                        if len(original_headers) > 1 and original_headers[1] in row_data:
                            entity_name = row_data[original_headers[1]]
                            description_parts = [f"the {key} is {value}" for key, value in row_data.items() if key != original_headers[1]]
                            
                            if description_parts:
                                full_description = f"For the entry '{entity_name}': " + "; ".join(description_parts) + "."
                                docs.append({
                                    "text": full_description,
                                    "source": path,
                                    "page": i,
                                    "fiscal_year": fiscal_year
                                })
                
            # Process any remaining non-table text
            if full_text.strip():
                docs.append({
                    "text": full_text.strip(),
                    "source": path,
                    "page": i,
                    "fiscal_year": fiscal_year
                })
                
    return docs


def chunk_text(text: str, chunk_size=800, overlap=150) -> list[str]:
    text = re.sub(r'\s+', ' ', text).strip()
    parts = re.split(r'(?=\b\d+\s+[A-Z][a-zA-Z\s,&\-]+,?\s*(University|Institute|College|Campus|Center))', text)
    chunks, current = [], ""
    for part in parts:
        if len(current) + len(part) < chunk_size: current += " " + part
        else:
            chunks.append(current.strip())
            current = part
    if current: chunks.append(current.strip())
    return [c for c in chunks if len(c) > 20]




# ------------- RAG Index -------------
class RAGIndex:
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        self.embedder = SentenceTransformer(model_name)
        # --- ADD THIS ---
        # Initialize the Cross-Encoder model
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        # --------------
        self.dim = self.embedder.get_sentence_embedding_dimension()
        self.index: faiss.IndexFlatIP | None = None
        self.metadatas: list[dict] = []

    def add_documents(self, docs: list[dict]) -> None:
        texts = [d.get("question", d["text"]).strip() for d in docs if len(d.get("question", d["text"]).strip()) > 10]
        valid_docs = [d for d in docs if len(d.get("question", d["text"]).strip()) > 10]
        if not texts: return

        embs = self.embedder.encode(texts, convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(embs)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(np.ascontiguousarray(embs)) # type: ignore
        self.metadatas = valid_docs

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict, float]]:
        if not self.index or self.index.ntotal == 0: return []
        q_emb = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(np.ascontiguousarray(q_emb), int(top_k)) # type: ignore
        results = [(self.metadatas[i], float(D[0][j])) for j, i in enumerate(I[0]) if 0 <= int(i) < len(self.metadatas)]
        return results

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self.index:
            faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump(self.metadatas, f)

    def load(self, path: Path) -> None:
        """
        Loads index and metadata from inside the given directory path.
        Dynamically finds the first .faiss and .pkl file.
        """
   
        
        # Find the first .faiss file in the directory
        faiss_files = list(path.glob("*.faiss"))
        if not faiss_files:
            raise FileNotFoundError(f"No FAISS index file (.faiss) found in {path}")
        index_file = faiss_files[0]

        # Find the first .pkl file in the directory
        meta_files = list(path.glob("*.pkl"))
        if not meta_files:
            raise FileNotFoundError(f"No metadata file (.pkl) found in {path}")
        meta_file = meta_files[0]
        
        # print(f"  [INFO] Loading index from: {index_file.name}")
        # print(f"  [INFO] Loading metadata from: {meta_file.name}")

        self.index = faiss.read_index(str(index_file))
        with open(meta_file, "rb") as f:
            meta = pickle.load(f)
        
       
        normalized_meta = []
        if isinstance(meta, list):
            for item in meta:
                if isinstance(item, list): normalized_meta.extend(item)
                elif isinstance(item, dict): normalized_meta.append(item)
        elif isinstance(meta, dict):
            normalized_meta = list(meta.values())
        else: raise ValueError(f"Unexpected metadata format: {type(meta)}")
        self.metadatas = normalized_meta


# ------------- GEMINI REST API CALL -------------
def call_gemini(prompt_text: str) -> str:
    """Send the prompt to Gemini REST API."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:generateContent"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": API_KEY,
    }
    payload = {"contents": [{"parts": [{"text": prompt_text}]}]}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        return text.strip() if text else "OUT_OF_CONTEXT: No relevant info found."
    except Exception as e:
        return f"Error calling Gemini API: {str(e)}"


def gemini_answer(question: str, contexts: list[tuple[dict, float]]) -> str:
    """Formats context from both documents and QA pairs for Gemini."""
    ctx_str_parts = []
    for md, score in contexts:
        
        if isinstance(md, list) and len(md) > 0:
            md = md[0]
        if not isinstance(md, dict):
            continue

       
        if "question" in md and "answer" in md:
            source_info = f"[Source: Pre-verified Q&A, Similarity: {score:.2f}]"
            ctx_str_parts.append(f"{source_info}\nQuestion: {md['question']}\nAnswer: {md['answer']}")
        
        else:
            
            source_name = Path(md.get("source", "unknown_source")).name
            page_num = md.get("page", "?")
            text_snippet = md.get("text", "").strip() or "[No text available]"
            source_info = f"[Source: {source_name} | Page {page_num}, Similarity: {score:.2f}]"
            ctx_str_parts.append(f"{source_info}\n{text_snippet}")

    
    ctx_str = "\n\n---\n\n".join(ctx_str_parts)

    prompt = f"""
    You are an expert factual assistant for the Higher Education Commission (HEC).
    Your job is to give the most accurate, complete, and context-grounded answer possible using ONLY the provided context.

    1. Use all fiscal years available in the context — do NOT skip any.
    2. Organize your answer clearly by fiscal year (e.g., "For FY 2023-24:", "For FY 2022-23:", "For FY 2021-22:").
    3. If multiple years mention the same university or entity, summarize **each year's** data separately.
    4. Present detailed results of scorecards and major KPIs if mentioned — do not generalize them.
    5. If multiple fiscal years are present for the same university, list them **chronologically (oldest to newest)**.
    6. Avoid phrases like "context does not contain..." if partial data exists.
    7. Maintain factual consistency. If some year lacks details, simply state that briefly (e.g., "Only summary data available for this year").
    8. Prefer full university names where possible but handle abbreviations naturally.
    9. Never assume data outside the context. Base everything strictly on what's given.
    10. **IMPORTANT:** Do not use introductory filler phrases from the context. Avoid directly quoting phrases like "As per the list...", "According to the document...", or "Up till...", "Up till June 30, 2022...", "As of June 30, 2022..." etc. Integrate the facts directly into your answer.        
    
        
    - If the context does NOT contain enough information to answer the question, respond EXACTLY with:
        "Could you please rephrase the question? I can't provide an answer to this one."

    CONTEXT:
    {ctx_str}

    QUESTION:
    {question}

    Now, provide a detailed and accurate answer derived strictly from the above context.
    """

    answer = call_gemini(prompt)
    return answer



@st.cache_resource
def prepare_indexes() -> dict[str, RAGIndex]:
    """Load all indexes into separate, independent objects."""
    indexes = {}

    # 1. Load/Build ORIC PDF Index
    oric_rag = RAGIndex()
    try:
        oric_rag.load(ORIC_INDEX_PATH)
        st.success(" ORIC Index loaded successfully.")
    except FileNotFoundError:
        st.warning("ORIC Index not found. Building from ORIC PDFs and JSON...")
        pdfs = list_pdfs("ORIC")
        json_path = Path("ORIC.json")
        all_docs = []
        
        # Load from PDFs
        for pdf_path in pdfs:
            all_docs.extend(extract_text_from_pdf(pdf_path))
        
        # Load from ORIC.json
        if json_path.exists():
            with open(json_path, 'r', encoding='utf-8') as f:
                oric_json_data = json.load(f)
                for item in oric_json_data:
                    item["fiscal_year"] = extract_fiscal_year_from_path(item.get("source", ""), item.get("text", ""))
                    all_docs.append(item)

        if all_docs:
            oric_rag.add_documents(all_docs)
            oric_rag.save(ORIC_INDEX_PATH) 
            st.success(" ORIC  Index built and saved.")
        else:
            st.error(" No  files found in ORIC folder to build index.")
    indexes["oric"] = oric_rag


    # 2. Load/Build BIC PDF Index
    bic_rag = RAGIndex()
    try:
        bic_rag.load(BIC_INDEX_PATH)
        st.success(" BIC Index loaded successfully.")
    except FileNotFoundError:
        st.warning("BIC Index not found. Building from BIC Files...")
        pdfs = list_pdfs("BIC")
        json_path = Path("BIC.json")
        all_docs = []
        
        # Load from PDFs
        for pdf_path in pdfs:
            all_docs.extend(extract_text_from_pdf(pdf_path))
        
        # Load from BIC.json
        if json_path.exists():
            with open(json_path, 'r', encoding='utf-8') as f:
                bic_json_data = json.load(f)
                for item in bic_json_data:
                    item["fiscal_year"] = extract_fiscal_year_from_path(item.get("source", ""), item.get("text", ""))
                    all_docs.append(item)

        if all_docs:
            bic_rag.add_documents(all_docs)
            bic_rag.save(BIC_INDEX_PATH) 
            st.success(" BIC Index built and saved.")
        else:
            st.error(" No files found in BIC folder to build index.")
    indexes["bic"] = bic_rag


    # st.info("Loading HEC Document Index...")
    try:
        hec_doc_rag = RAGIndex()
        hec_doc_rag.load(HEC_DOC_INDEX_PATH)
        indexes["hec_docs"] = hec_doc_rag
        # st.success(" HEC Document Index loaded successfully.")
    except Exception as e:
        st.error(f" Failed to load HEC Document Index: {e}")

    # st.info("Loading HEC Q&A Index...")
    try:
        hec_qa_rag = RAGIndex()
        hec_qa_rag.load(HEC_QA_INDEX_PATH)
        indexes["hec_qa"] = hec_qa_rag
        # st.success(" HEC Q&A Index loaded successfully.")
    except Exception as e:
        st.error(f" Failed to load HEC Q&A Index: {e}")

    try:
        nce_coe_doc_rag = RAGIndex()
        nce_coe_doc_rag.load(NCE_COE_DOC_INDEX_PATH)
        indexes["nce_coe_docs"] = nce_coe_doc_rag
        # st.success(" NCE/COE Document Index loaded successfully.")
    except Exception as e:
        st.error(f" Failed to load NCE/COE Document Index: {e}")

    # st.info("Loading NCE/COE Q&A Index...")
    try:
        nce_coe_qa_rag = RAGIndex()
        nce_coe_qa_rag.load(NCE_COE_QA_INDEX_PATH)
        indexes["nce_coe_qa"] = nce_coe_qa_rag
        # st.success(" NCE/COE Q&A Index loaded successfully.")
    except Exception as e:
        st.error(f" Failed to load NCE/COE Q&A Index: {e}")    


    # st.info("Loading ORIC DOC Index...")
    try:
        oric_doc_rag = RAGIndex()
        oric_doc_rag.load(ORIC_DOC_INDEX_PATH)
        indexes["oric_docs"] = oric_doc_rag
        # st.success(" ORIC Document Index loaded successfully.")
    except Exception as e:
        st.error(f" Failed to load ORIC Document Index: {e}")

    # st.info("Loading ORIC Q&A Index...")
    try:
        oric_qa_rag = RAGIndex()
        oric_qa_rag.load(ORIC_QA_INDEX_PATH)
        indexes["oric_qa"] = oric_qa_rag
        # st.success(" ORIC Q&A Index loaded successfully.")
    except Exception as e:
        st.error(f" Failed to load ORIC Q&A Index: {e}")  


    return indexes



def get_core_entity_name(full_name: str) -> str:
    """Simplifies a university name to its core components for robust matching."""
    name = full_name.lower()
    # Remove city info
    name = re.sub(r',.*', '', name)
    # Standardize ampersand
    name = name.replace('&', 'and')
    # Remove all non-alphanumeric characters (except spaces)
    name = re.sub(r'[^a-z0-9\s]', '', name)
    # Reduce to the first 4 words which is usually enough to be unique
    return " ".join(name.split()[:4])


# ------------- STREAMLIT UI -------------
st.set_page_config(page_title="HEC Chatbot", layout="centered")
col1, col2 = st.columns([0.15, 0.85])
with col1:
    st.image("hec-logo.png", use_container_width=True)
with col2:
    st.markdown("<h1 style='margin-bottom: 0px;'>HEC Chatbot</h1>", unsafe_allow_html=True)
st.markdown("---")

if "initialized" not in st.session_state:
    loading_placeholder = st.empty()
    loading_placeholder.info("⏳ Please wait, Generating conversation.....")

    indexes = prepare_indexes()

    loading_placeholder.empty()
    st.session_state.initialized = True
else:
    indexes = prepare_indexes()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Ask about HEC reports, ORIC, or BIC...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.spinner("Generating reponse..."):



        # 1. Intent Filtering
        query_lower = user_query.lower()
        target_indexes = indexes.copy()
        intent_map = {"oric": ["oric"], "bic": ["bic"], "nce": ["nce"], "coe": ["coe"]}
        
        # Determine primary intent for filtering `target_indexes`
        primary_intent_found = False
        for intent, keys in intent_map.items():
            if intent in query_lower:
                target_indexes = {k: v for k, v in indexes.items() if any(key in k for key in keys)}
                primary_intent_found = True
                break

        # If no specific intent, ensure ORIC and BIC are included for general queries
        if not primary_intent_found:
            target_indexes = {k: v for k, v in indexes.items() if k in ["oric", "bic", "hec_docs", "hec_qa", "nce_coe_docs", "nce_coe_qa", "oric_docs", "oric_qa"]}
        
        # 2. Hybrid Candidate Generation
        all_candidate_results = []
        
        # Part A: Semantic Search
        for key, index in target_indexes.items():
            if not index: continue
            semantic_hits = index.search(user_query, top_k=80)
            all_candidate_results.extend(semantic_hits)

            # Add year-sensitive booster queries
            # Expand fiscal year coverage and make sure it hits older ORIC PDFs
            for year in ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]:
                next_two = str(int(year) + 1)[-2:]
                next_full = str(int(year) + 1)

                booster_queries = [
                    # common variants
                    f"{user_query} FY {year}",
                    f"{user_query} Fiscal Year {year}-{next_two}",
                    f"{user_query} {year}-{next_two}",
                    # extra variants for full-year forms
                    f"{user_query} FY {year}-{next_full}",
                    f"{user_query} Fiscal Year {year}-{next_full}",
                    f"{user_query} {year}-{next_full}",
                    # slash and en-dash separators
                    f"{user_query} FY {year}/{next_two}",
                    f"{user_query} FY {year}/{next_full}",
                    f"{user_query} {year}/{next_two}",
                    f"{user_query} {year}/{next_full}",
                    f"{user_query} FY {year}–{next_two}",   # en-dash (U+2013)
                    f"{user_query} FY {year}–{next_full}",
                    f"{user_query} {year}–{next_two}",
                    f"{user_query} {year}–{next_full}",
                ]

                for q in booster_queries:
                    all_candidate_results.extend(index.search(q, top_k=40))



        # Identify the primary entity to use for keyword search
        primary_entity_full = None
        core_entity = None
        if all_candidate_results:
            sorted_by_score = sorted(all_candidate_results, key=lambda x: x[1], reverse=True)
            for meta, score in sorted_by_score[:5]:
         
                if isinstance(meta, list):
                    if meta and isinstance(meta[0], dict):
                        meta = meta[0]
                    else:
                        continue
                if not isinstance(meta, dict):
                    continue

                match = re.search(r"For the entry '([^']+)':", meta.get("text", ""))
                if match:
                    primary_entity_full = match.group(1).strip()
                    core_entity = get_core_entity_name(primary_entity_full)
                    break

        
        # Part B: Keyword Search (The Bridge)
        if core_entity:
            all_candidate_results = expand_fiscal_year_context(user_query, core_entity, target_indexes, all_candidate_results)

            fiscal_keywords = [
                                "fy", "fiscal year", "scorecard", "kpi", "category",
                                "research excellence", "innovation", "commercialization", "capacity building"
                            ]
            for key, index in target_indexes.items():
                if not index: continue
                for doc in index.metadatas:
                    text_lower = doc.get("text", "").lower()
                    if get_core_entity_name(core_entity) in get_core_entity_name(text_lower) and re.search(r'20\d{2}\s*[-_/-]\s*\d{2,4}', text_lower):
                        all_candidate_results.append((doc, 0.7))

        if not all_candidate_results:
            answer = "I could not find any relevant information in any of the available documents."
        else:
            # 3. Consolidate and De-duplicate before Re-ranking
            unique_candidates = {}
            for meta, score in all_candidate_results:
                if isinstance(meta, list) and meta: meta = meta[0]
                if not isinstance(meta, dict): continue
                text_key = meta.get("text", "").strip()
                if text_key not in unique_candidates or score > unique_candidates[text_key][1]:
                    unique_candidates[text_key] = (meta, score)
            
            candidate_pool = list(unique_candidates.values())

            # 4. Cross-Encoder Re-Ranking
            # --- Group by fiscal year first
            grouped = defaultdict(list)
            for meta, score in candidate_pool:
                year = meta.get("fiscal_year", "N/A")
                grouped[year].append((meta, score))

            balanced_candidates = []
            for year, metas in grouped.items():
                # Always include all years, even if few matches
                take_n = max(30, len(metas))  # don’t trim smaller year sets
                balanced_candidates.extend(metas[:take_n])

            reranker_input = [(user_query, m.get("text", "")) for m, _ in balanced_candidates]
            rerank_scores = next(iter(indexes.values())).reranker.predict(reranker_input)

            for i, score in enumerate(rerank_scores):
                balanced_candidates[i][0]['rerank_score'] = float(score)

            # Merge back and sort
            reranked_results = sorted(balanced_candidates, key=lambda x: x[0].get('rerank_score', 0.0), reverse=True)

            # 5. Diversity and Final Selection
            results_by_year = defaultdict(list)
            for meta, score in reranked_results:
                year = meta.get("fiscal_year", "N/A")
                results_by_year[year].append((meta, score))

            sorted_years = sorted(results_by_year.keys(), reverse=True)
            final_results = []
            TOTAL_CONTEXT_LIMIT = 30
            MAX_PER_YEAR = 10

            for year in sorted_years:
                year_results = sorted(results_by_year[year], key=lambda x: x[0].get('rerank_score', 0.0), reverse=True)
                added_this_year = 0
                for meta, score in year_results:
                    if len(final_results) >= TOTAL_CONTEXT_LIMIT:
                        break
                    if added_this_year >= MAX_PER_YEAR:
                        break
                    final_results.append((meta, score))
                    added_this_year += 1
                if len(final_results) >= TOTAL_CONTEXT_LIMIT:
                    break
            
            answer = gemini_answer(user_query, final_results)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
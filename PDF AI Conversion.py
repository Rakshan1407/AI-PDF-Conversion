import os
import re
import json
import time
import math
import hashlib
import logging
import zipfile
import shutil
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from xml.sax.saxutils import escape
from openai import OpenAI
import chromadb
import gradio as gr

# Configuration
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not set. Put it in environment or .env")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
RAG_MODEL = os.getenv("RAG_MODEL", "gpt-3.5-turbo")
OUTPUT_JSON = Path(os.getenv("OUTPUT_JSON", "pdf_chunks_metadata.json"))
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_store")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "pdf_chunks")
chat_history = []   # store chat history
uploaded_pdfs = []  # store uploaded PDFs

# chunking parameters (close to your original)
MIN_PARAGRAPH_WORDS = int(os.getenv("MIN_PARAGRAPH_WORDS", "10"))
MAX_WORDS_PER_CHUNK = int(os.getenv("MAX_WORDS_PER_CHUNK", "200"))
SENTENCE_SPLIT_REGEX = r"(?<=[.!?])\s+"

# embedding batch params
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))
EMBEDDING_RETRIES = int(os.getenv("EMBEDDING_RETRIES", "3"))
EMBEDDING_BACKOFF_BASE = float(os.getenv("EMBEDDING_BACKOFF_BASE", "2.0"))

# retrieval
TOP_K = int(os.getenv("TOP_K", "20"))
FINAL_K = int(os.getenv("FINAL_K", "5"))

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# Clients
client = OpenAI(api_key=OPENAI_API_KEY)

# Use chromadb PersistentClient
pc = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    collection = pc.get_collection(name=CHROMA_COLLECTION_NAME)
except Exception:
    collection = pc.create_collection(name=CHROMA_COLLECTION_NAME)

# Globals
all_chunks: List[Dict[str, Any]] = []

# Utilities
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def safe_cosine_sim(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    num = sum(x * y for x, y in zip(a, b))
    denom_a = math.sqrt(sum(x * x for x in a))
    denom_b = math.sqrt(sum(y * y for y in b))
    denom = denom_a * denom_b
    if denom == 0:
        return 0.0
    return num / denom

# add near top of file (helpers)
def file_hash(path: str) -> str:
    """Return MD5 hash of the file bytes — robust document identifier."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def clean_metadata(meta: dict) -> dict:
    """
    Remove None values and coerce unsupported types into safe types for Chroma.
    Keeps str/int/float/bool/dict. Converts lists/tuples/other objects to JSON strings.
    """
    safe = {}
    for k, v in meta.items():
        if v is None:
            # drop None fields (Chroma does not accept None)
            continue
        # allow primitives and dicts as-is
        if isinstance(v, (str, int, float, bool, dict)):
            safe[k] = v
            continue
        # convert lists/tuples to JSON-like string
        if isinstance(v, (list, tuple)):
            try:
                safe[k] = json.dumps(v, ensure_ascii=False)
            except Exception:
                safe[k] = str(v)
            continue
        # fallback: convert any other type to string
        safe[k] = str(v)
    return safe

# Embeddings
def batch_get_embeddings(texts: List[str], model: str = EMBEDDING_MODEL) -> List[Optional[List[float]]]:
    results: List[Optional[List[float]]] = [None] * len(texts)
    if not texts:
        return results
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        end = min(start + EMBED_BATCH_SIZE, len(texts))
        batch = texts[start:end]
        for attempt in range(1, EMBEDDING_RETRIES + 1):
            try:
                resp = client.embeddings.create(model=model, input=batch)
                for i, item in enumerate(resp.data):
                    results[start + i] = item.embedding
                break
            except Exception as e:
                wait = EMBEDDING_BACKOFF_BASE ** (attempt - 1)
                log.warning("Embedding batch attempt %s failed: %s. Retrying in %s sec...", attempt, e, wait)
                time.sleep(wait)
        else:
            log.error("Failed to embed batch %d-%d after %d attempts.", start, end, EMBEDDING_RETRIES)
    return results

# Text extraction & chunking
def extract_toc(reader: PdfReader, max_pages: int = 10) -> str:
    toc_text = ""
    pages_to_scan = min(max_pages, len(reader.pages))
    for i in range(pages_to_scan):
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            text = ""
        toc_text += text + "\n"
    return toc_text.replace("|", " ").replace("  ", " ")

def split_into_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

def chunk_paragraph(paragraph: str) -> List[str]:
    sentences = re.split(SENTENCE_SPLIT_REGEX, paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [paragraph.strip()]

    chunks = []
    start = 0
    overlap_ratio = 0.15
    max_len = MAX_WORDS_PER_CHUNK

    while start < len(sentences):
        current_chunk = []
        current_len = 0
        i = start
        while i < len(sentences) and current_len + len(sentences[i].split()) <= max_len:
            current_chunk.append(sentences[i])
            current_len += len(sentences[i].split())
            i += 1
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        step = max(1, int(len(current_chunk) * (1 - overlap_ratio)))
        start += step

    return [c for c in chunks if len(c.split()) >= MIN_PARAGRAPH_WORDS]

def generate_chunks_from_text(raw_text: str) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    paras = split_into_paragraphs(raw_text)
    for para in paras:
        if len(para.split()) < MIN_PARAGRAPH_WORDS:
            continue
        para_chunks = chunk_paragraph(para)
        for ch_text in para_chunks:
            wc = len(ch_text.split())
            cc = len(ch_text)
            chash = text_hash(ch_text)
            preview = " ".join(ch_text.split()[:12]) + ("..." if wc > 12 else "")
            result.append({
                "text": ch_text,
                "preview": preview,
                "word_count": wc,
                "char_count": cc,
                "chunk_hash": chash
            })
    return result

def parse_section_title(title: str) -> Tuple[Optional[str], str]:
    match = re.match(r"^(\d+(\.\d+)*) (.+)?$", title.strip())
    if match:
        number = match.group(1)
        name = match.group(3).strip() if match.group(3) else ""
        return number, name
    return None, title.strip()

# Pipeline: build and index
def build_pipeline(pdf_path: str) -> str:
    global all_chunks
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    document_name = Path(pdf_path).stem
    pdf_hash = file_hash(pdf_path)
    processed_at = now_iso()  # ⬅️ timestamp for this run

    # --- 1) Fast check: is this exact PDF already in Chroma? ---
    try:
        existing = collection.get(where={"document_hash": pdf_hash}, include=["metadatas", "documents"])
        metas = existing.get("metadatas", []) or []
        docs = existing.get("documents", []) or []
        if metas and docs:
            log.info("📄 PDF %s already embedded (%d chunks) — loading from Chroma", pdf_path, len(metas))
            all_chunks = []
            for i, meta in enumerate(metas):
                chunk_meta = dict(meta)
                chunk_meta["text"] = docs[i] if i < len(docs) else ""
                all_chunks.append(chunk_meta)
            return f"📄 {Path(pdf_path).name} already processed at {metas[0].get('processed_at','?')}, loaded from Chroma"
    except Exception as e:
        log.warning("⚠️ Failed to query Chroma by document_hash for %s: %s", pdf_path, e)

    log.info("📄 Loading PDF: %s (%d pages)", Path(pdf_path).name, num_pages)

    # --- TOC detection (first N pages) ---
    toc_text = extract_toc(reader, max_pages=10)
    chapter_pattern = re.compile(r"^(Chapter\s+\d+:\s+.*)\.{3,}\s*(\d+)$", re.MULTILINE)
    subheading_pattern = re.compile(r"^([A-Z0-9][A-Za-z0-9 ./-]+.*?)\.{3,}\s*(\d+)$", re.MULTILINE)

    chapters = []
    for match in chapter_pattern.finditer(toc_text):
        title, page = match.group(1), int(match.group(2))
        chapters.append({"chapter_title": title.strip(), "page": page, "subsections": []})

    for sub, page in subheading_pattern.findall(toc_text):
        page = int(page)
        for i, ch in enumerate(chapters):
            next_page = chapters[i + 1]["page"] if i + 1 < len(chapters) else num_pages
            if ch["page"] <= page < next_page:
                ch["subsections"].append({"title": sub.strip(), "page": page})
                break

    if not chapters:
        chapters = [{"chapter_title": "Document", "page": 1, "subsections": []}]

    # --- Gather raw text for each chapter ---
    for i, ch in enumerate(chapters):
        ch_start = max(ch["page"] - 1, 0)
        ch_end = (chapters[i + 1]["page"] - 1) if i + 1 < len(chapters) else num_pages
        chapter_text = ""
        for p in range(ch_start, ch_end):
            try:
                chapter_text += (reader.pages[p].extract_text() or "") + "\n"
            except Exception:
                continue
        ch["raw_text"] = chapter_text.strip()
        ch["page_start"] = ch["page"]
        ch["page_end"] = ch_end

    if not any(c.get("raw_text") for c in chapters):
        full_text = ""
        for p in range(num_pages):
            try:
                full_text += (reader.pages[p].extract_text() or "") + "\n"
            except Exception:
                continue
        chapters = [{
            "chapter_title": "Document",
            "page": 1,
            "subsections": [],
            "raw_text": full_text.strip(),
            "page_start": 1,
            "page_end": num_pages
        }]
        log.warning("⚠️ No TOC/sections detected, using full-document fallback for %s", pdf_path)

    # --- Generate chunks from chapters ---
    all_chunks = []
    next_chunk_id = 1

    for ch in chapters:
        parent_heading = ch["chapter_title"]
        if ch.get("subsections"):
            for sub in ch["subsections"]:
                generated = generate_chunks_from_text(ch.get("raw_text", ""))
                for idx, g in enumerate(generated, start=1):
                    chunk = {
                        "document_name": document_name,
                        "document_hash": pdf_hash,
                        "processed_at": processed_at,  # ⬅️ add timestamp
                        "chunk_id": next_chunk_id,
                        "global_order": next_chunk_id,
                        "chunk_order": idx,
                        "hierarchy_path": f"{document_name} → {parent_heading}",
                        "chapter": parent_heading,
                        "section_number": None,
                        "subsection": sub.get("title"),
                        "parent_heading": parent_heading,
                        "child_heading": sub.get("title"),
                        "page_start": sub.get("page", ch.get("page_start")),
                        "page_end": sub.get("page", ch.get("page_end")),
                        "preview": g["preview"],
                        "text": g["text"],
                        "word_count": g["word_count"],
                        "char_count": g["char_count"],
                        "chunk_hash": g["chunk_hash"],
                        "extracted_at": processed_at,
                        "prev_chunk_id": next_chunk_id - 1 if next_chunk_id > 1 else None,
                        "next_chunk_id": None
                    }
                    all_chunks.append(chunk)
                    if len(all_chunks) > 1:
                        all_chunks[-2]["next_chunk_id"] = next_chunk_id
                    next_chunk_id += 1
        else:
            generated = generate_chunks_from_text(ch.get("raw_text", ""))
            for idx, g in enumerate(generated, start=1):
                chunk = {
                    "document_name": document_name,
                    "document_hash": pdf_hash,
                    "processed_at": processed_at,  # ⬅️ add timestamp
                    "chunk_id": next_chunk_id,
                    "global_order": next_chunk_id,
                    "chunk_order": idx,
                    "hierarchy_path": f"{document_name} → {parent_heading}",
                    "chapter": parent_heading,
                    "section_number": None,
                    "subsection": None,
                    "parent_heading": parent_heading,
                    "child_heading": None,
                    "page_start": ch.get("page_start", ch.get("page")),
                    "page_end": ch.get("page_end", ch.get("page")),
                    "preview": g["preview"],
                    "text": g["text"],
                    "word_count": g["word_count"],
                    "char_count": g["char_count"],
                    "chunk_hash": g["chunk_hash"],
                    "extracted_at": processed_at,
                    "prev_chunk_id": next_chunk_id - 1 if next_chunk_id > 1 else None,
                    "next_chunk_id": None
                }
                all_chunks.append(chunk)
                if len(all_chunks) > 1:
                    all_chunks[-2]["next_chunk_id"] = next_chunk_id
                next_chunk_id += 1

    # --- Deduplication / Embedding logic (unchanged except metas include processed_at) ---
    all_hashes = [c["chunk_hash"] for c in all_chunks]
    unique_hashes = list(dict.fromkeys(all_hashes))

    existing_hashes = set()
    try:
        resp = collection.get(ids=unique_hashes, include=["metadatas"])
        if resp.get("ids"):
            existing_hashes = set(resp["ids"])
        else:
            for md in resp.get("metadatas", []) or []:
                if isinstance(md, dict) and md.get("chunk_hash"):
                    existing_hashes.add(md["chunk_hash"])
    except Exception as e:
        log.warning("⚠️ collection.get(ids=...) failed — fallback to embedding all (error: %s)", e)
        existing_hashes = set()

    texts_to_embed, texts_to_embed_indices = [], []
    seen_for_embedding = set()
    for idx, c in enumerate(all_chunks):
        chash = c["chunk_hash"]
        if chash in existing_hashes or chash in seen_for_embedding:
            continue
        seen_for_embedding.add(chash)
        texts_to_embed.append(c["text"])
        texts_to_embed_indices.append(idx)

    log.info("Need embeddings for %d new (unique) chunks (out of %d)", len(texts_to_embed), len(all_chunks))

    new_embeddings = batch_get_embeddings(texts_to_embed)

    add_ids, add_docs, add_embs, add_metas = [], [], [], []
    add_ids_set = set()

    for local_i, chunk_idx in enumerate(texts_to_embed_indices):
        emb = new_embeddings[local_i]
        if emb is None:
            log.warning("Skipping chunk %s due to failed embedding", all_chunks[chunk_idx].get("chunk_hash"))
            continue
        chunk = all_chunks[chunk_idx]
        cid = chunk["chunk_hash"]
        if cid in add_ids_set:
            continue
        add_ids.append(cid)
        add_ids_set.add(cid)
        add_docs.append(chunk["text"])
        add_embs.append(emb)
        meta = {k: v for k, v in chunk.items() if k != "text"}
        meta["document_hash"] = meta.get("document_hash", pdf_hash)
        meta["processed_at"] = processed_at   # ⬅️ store timestamp in Chroma
        meta = clean_metadata(meta)           # remove/convert None and unsafe types
        add_metas.append(meta)

    if add_ids:
        try:
            collection.add(ids=add_ids, documents=add_docs, embeddings=add_embs, metadatas=add_metas)
            log.info("Added %d new chunks to Chroma", len(add_ids))
        except Exception as e:
            log.error("Failed to add new chunks to Chroma: %s", e)

    try:
        metadata_only = [{k: v for k, v in c.items() if k != "text"} for c in all_chunks]
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(metadata_only, f, ensure_ascii=False, indent=2)
        log.info("Wrote metadata JSON to %s", OUTPUT_JSON)
    except Exception as e:
        log.warning("Failed to write metadata JSON: %s", e)

    return f"📄 Loaded {Path(pdf_path).name} ({num_pages} pages, {len(all_chunks)} chunks) at {processed_at}"

# Retrieval & Rerank
def retrieve_and_rerank(query: str, top_k: int = TOP_K, final_k: int = FINAL_K):
    """
    Retrieve top_k from Chroma using query embedding, then (optionally) rerank using cosine with stored embedding in memory.
    Since we do not store embeddings in metadata JSON, we'll rely on the Chroma returned documents/metadatas for context.
    """
    q_emb = batch_get_embeddings([query])[0]
    if q_emb is None:
        log.error("Failed to embed query.")
        return []

    try:
        res = collection.query(query_embeddings=[q_emb], n_results=top_k, include=["documents", "metadatas", "distances"])
    except Exception as e:
        log.error("Chroma query failed: %s", e)
        return []

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0] if "distances" in res else [None] * len(docs)

    # Build scored list using distance if available (Chroma returns similarity/distance depending on backend)
    scored = []
    for doc_text, meta, dist in zip(docs, metas, dists):
        # we can't easily re-calc cosine without vectors here (unless we fetch them), so use distance as provided.
        score = 0.0
        if isinstance(dist, (int, float)):
            # convert to similarity-like score (smaller distance -> larger score)
            score = -float(dist)
        scored.append((doc_text, meta, score))

    # sort and take final_k
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:final_k]

# RAG Query (LLM)
def rag_query(query: str) -> Tuple[str, str]:
    if not query.strip():
        return "Please enter a question.", ""

    results = retrieve_and_rerank(query)
    if not results:
        return f"No relevant information found for: {query}", ""

    # Build numbered context for the model (so the model can cite [1], [2], ...)
    context_parts = []
    for i, (d, m, score) in enumerate(results, start=1):
        if not d.strip():
            continue
        context_parts.append(
            f"[{i}] Source: {m.get('document_name')} | Pages {m.get('page_start')}–{m.get('page_end')}\n{d}"
        )

    if not context_parts:
        return f"No usable context found for: {query}", ""

    context = "\n\n".join(context_parts)

    # Instruct model to use only provided context and to cite inline with numbers.
    rag_prompt = f"""You are a document assistant.
Answer the question using ONLY the provided CONTEXT. Cite sources inline using the numbering from CONTEXT like [1], [2], etc.
At the end of your answer append a single line summarizing which sources you used in this exact format:
REFERENCES_USED: [1,2]

If the context does not contain enough information, respond exactly:
"I could not find relevant information in the documents."

QUESTION:
{query}
CONTEXT:
{context}
"""

    try:
        chat_resp = client.chat.completions.create(
            model=RAG_MODEL,
            messages=[{"role": "user", "content": rag_prompt}],
            temperature=0.0
        )
        answer = chat_resp.choices[0].message.content.strip()
    except Exception as e:
        answer = f"(failed to generate answer: {e})"

    # Parse which numbered sources the model actually cited (or used)
    cited_indices = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", answer) if x.isdigit()))
    references = []
    for idx in cited_indices:
        if 1 <= idx <= len(results):
            _, meta, _ = results[idx - 1]
            src = meta.get("document_name", "unknown")
            pages = f"{meta.get('page_start')}–{meta.get('page_end')}"
            references.append(f"- [{idx}] {src} (Pages {pages})")

    # Build the Answer box content (answer + the references used)
    if references:
        answer_text = f"Q: {query}\n\nA: {answer}\n\n### References (from answer)\n" + "\n".join(references)
    else:
        answer_text = f"Q: {query}\n\nA: {answer}\n\n### References\n(No explicit references cited in the answer.)"

    # Build the Sources box content: show top 5 relevant chunk previews (metadata + small preview)
    sources_list = []
    for i, (doc_text, meta, score) in enumerate(results, start=1):
        src = meta.get("document_name", "unknown")
        chapter = meta.get("chapter", "")
        subsection = meta.get("subsection", "")
        pages = f"{meta.get('page_start')}–{meta.get('page_end')}"
        chunk_order = meta.get("chunk_order", "N/A")
        global_order = meta.get("global_order", "N/A")
        preview = (doc_text[:300] + "...") if len(doc_text) > 300 else doc_text
        sources_list.append(
            f"**{i}. {src} → {chapter} → {subsection}**\n"
            f"Pages: {pages} | Chunk {chunk_order} (Global {global_order}) | Score={score:.3f}\n"
            f"Preview: {preview}\n"
        )

    sources_text = "### Source\n" + "\n".join(sources_list)

    return answer_text, sources_text

# Export extracted chunks to PDF(s)
def export_chunks_pdf(original_pdf_path: str, out_dir: Optional[str] = None) -> str:
    if out_dir is None:
        out_dir = "."
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    original_pdf = Path(original_pdf_path)
    out_name = f"extracted_chunks_{original_pdf.stem}.pdf"
    out_path = out_dir / out_name

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4)
    story = []
    story.append(Paragraph(f"Extracted chunks from: {original_pdf.name}", styles["Heading1"]))
    story.append(Paragraph(f"Generated at: {now_iso()}", styles["Normal"]))
    story.append(Spacer(1, 12))

    if not all_chunks:
        story.append(Paragraph("⚠️ No text could be extracted from this PDF.", styles["Normal"]))
    else:
        for c in all_chunks:
            doc_name = c.get("document_name", "")
            chapter = c.get("chapter", "")
            sec = c.get("section_number")
            sub = c.get("subsection")
            page_start = c.get("page_start")
            page_end = c.get("page_end")
            chunk_order = c.get("chunk_order")
            global_order = c.get("global_order")

            pages_str = f"{page_start}–{page_end}" if page_start and page_end else "Unknown pages"
            header = f"CHUNK {c.get('chunk_id')} - {doc_name} → {chapter}"
            if sec:
                header += f" → Section {sec}"
            if sub:
                header += f" → Subsection: {sub}"
            header += f" | Pages: {pages_str} | Chunk {chunk_order} (Global {global_order})"

            meta_line = f"Words: {c.get('word_count')}, chars: {c.get('char_count')}, hash: {c.get('chunk_hash')}"
            story.append(Paragraph(header, styles["Heading3"]))
            story.append(Paragraph(meta_line, styles["Normal"]))
            story.append(Paragraph(escape(c.get('text', '')), styles["Normal"]))
            story.append(Spacer(1, 12))

    try:
        doc.build(story)
        log.info("Wrote extracted-chunks PDF to %s", out_path)
    except Exception as e:
        log.error("Failed to build extracted-chunks PDF: %s", e)
        raise

    return str(out_path.resolve())

# Process multiple PDFs (Gradio entry)
def process_new_pdfs(pdf_files: List[str]) -> Tuple[str, Optional[str]]:
    """
    pdf_files: list of file paths (strings) as provided by Gradio's File component (type='filepath')
    Returns: (status_message, zip_file_path_or_none)
    """
    if not pdf_files:
        return "⚠️ Please upload PDFs.", None

    results = []
    generated_pdf_paths: List[str] = []

    for pdf_file in pdf_files:
        try:
            status_summary = build_pipeline(pdf_file)
            results.append(f"{status_summary}\n✅ Processed: {os.path.basename(pdf_file)}")
            # export chunks into a pdf
            exported_pdf = export_chunks_pdf(pdf_file, out_dir="extracted_pdfs")
            generated_pdf_paths.append(exported_pdf)
        except Exception as e:
            log.exception("Error processing %s: %s", pdf_file, e)
            results.append(f"⚠️ Processed but failed for {pdf_file}: {e}")

    # If multiple exported PDFs, zip them and return single path for Gradio File
    if generated_pdf_paths:
        if len(generated_pdf_paths) == 1:
            return "\n\n".join(results), generated_pdf_paths[0]
        else:
            zip_name = f"extracted_chunks_{int(time.time())}.zip"
            zip_path = Path("extracted_pdfs") / zip_name
            try:
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for p in generated_pdf_paths:
                        zf.write(p, arcname=Path(p).name)
                log.info("Created ZIP of extracted PDFs at %s", zip_path)
                return "\n\n".join(results), str(zip_path.resolve())
            except Exception as e:
                log.exception("Failed to create ZIP: %s", e)
                return "\n\n".join(results), None

    return "\n\n".join(results), None

def add_chat_to_history(query, answer):
    if query.strip():
        chat_history.append(query)
    return "\n".join([f"- {q}" for q in chat_history]), answer

def add_uploaded_pdfs(pdf_files):
    if pdf_files:
        for f in pdf_files:
            uploaded_pdfs.append(f)
    return "\n".join([os.path.basename(f) for f in uploaded_pdfs])

def chat_flow(user_message, history):
    if not user_message.strip():
        return history, ""  # ignore empty messages

    # Step 1: Add user message
    history = history + [(user_message, None)]

    # Step 2: Get answer from RAG pipeline
    answer, sources = rag_query(user_message)

    # Step 3: Add assistant response (answer + sources below)
    bot_reply = f"{answer}\n\n---\n\n**Sources:**\n{sources}"
    history[-1] = (user_message, bot_reply)

    return history, ""  # clear input box

uploaded_files_list: List[str] = []  # keep track of files in Library

def safe_basename(p: str) -> str:
    return Path(p).name if p else ""

def get_library_items():
    """Return list of basenames currently in the library."""
    return [safe_basename(p) for p in uploaded_files_list]

def ui_add_to_library(files):
    """Add uploaded files into library list."""
    if not files:
        return "⚠️ Please choose PDF(s) to upload.", get_library_items()
    added = []
    for f in files:
        if f not in uploaded_files_list:
            uploaded_files_list.append(f)
            added.append(safe_basename(f))
    return f"✅ Added {len(added)} file(s).", get_library_items()

# keep dynamic chat history
chat_history = {}  # { "Chat 1": (question, answer, sources), ... }
chat_counter = 0   # for naming chats

# --- Gradio UI ---
def launch_gradio():
    with gr.Blocks(title="Infomind.AI", css="""
    /* Keep minimal CSS - removed modal hacks */
    """) as demo:
        # server-side canonical list of absolute file paths
        uploaded_files_state = gr.State([])

        # use existing globals
        global chat_history, chat_counter
        if not isinstance(chat_history, dict):
            chat_history = {}
        if not isinstance(chat_counter, int):
            chat_counter = 0

        with gr.Row():
            # Left sidebar
            with gr.Column(scale=1, min_width=220):
                new_chat_btn = gr.Button("➕ New chat")
                search_btn = gr.Button("🔍 Search chats")
                search_input = gr.Textbox(label="Search chats (press Enter)", visible=False)
                search_results = gr.Markdown("No results yet.", visible=False)
                clear_search_btn = gr.Button("Clear search", visible=False)
                open_library_btn = gr.Button("📂 Open Library")
                gr.Markdown("## 💬 Chats")
                history_radio = gr.Radio(choices=[], interactive=True, label="")

            # Center Q/A area
            with gr.Column(scale=3):
                gr.Markdown("### 🤖 Infomind.AI")
                query_box = gr.Textbox(label="Enter your question", placeholder="Ask something about the uploaded PDFs...", lines=1)
                answer_box = gr.Textbox(label="Answer", lines=8)
                view_sources_btn = gr.Button("View Sources", visible=False)
                # hidden storage for sources (unchanged)
                sources_box = gr.Textbox(visible=False)

            # Right: Library panel (hidden by default)
            with gr.Column(scale=1, visible=False) as library_panel:
                gr.Markdown("## Library")
                library_items = gr.CheckboxGroup(label="Library files (select to process/view):", choices=[], value=[])
                uploader = gr.File(label="Upload PDF(s) to Library", type="filepath", file_count="multiple", file_types=[".pdf"])
                add_btn = gr.Button("➕ Add to Library")
                add_status = gr.Textbox(value="", label="Library status", interactive=False)
                process_btn = gr.Button("⚙️ Process PDFs")
                download_btn = gr.File(label="⬇️ Download Extracted Chunks", interactive=False)
                close_panel_btn = gr.Button("Close Library")

        # ------------------ Sources Panel (new, not modal) ------------------
        # It's a persistent right-hand panel which we toggle visible/invisible.
        with gr.Row():
            # keep an invisible placeholder for layout balance
            spacer = gr.Column(scale=1)
            with gr.Column(scale=1, visible=False) as sources_panel:
                gr.Markdown("### 📑 Sources")
                sources_content = gr.Markdown("No sources yet")
                close_sources_btn = gr.Button("Close")

        # ------------------ Library handlers ------------------
        def basenames_from_state(state_list):
            state = list(state_list) if state_list else []
            return [Path(p).name for p in state]

        def open_library(state_list):
            return gr.update(choices=basenames_from_state(state_list), value=[]), gr.update(visible=True)

        open_library_btn.click(fn=open_library, inputs=[uploaded_files_state], outputs=[library_items, library_panel])
        close_panel_btn.click(fn=lambda: gr.update(visible=False), inputs=None, outputs=[library_panel])

        def ui_add_to_library(files, state_list):
            state = list(state_list) if state_list else []
            added_count = 0
            persistent_dir = Path("library_files")
            persistent_dir.mkdir(parents=True, exist_ok=True)

            if not files:
                return "⚠️ Please choose PDF(s) to upload.", gr.update(choices=[Path(p).name for p in state], value=[]), state, gr.update(value=None)

            for temp_path in files:
                p = Path(temp_path).resolve()
                dest = persistent_dir / p.name
                try:
                    if not dest.exists():
                        shutil.copy2(p, dest)
                    stored_path = str(dest.resolve())
                except Exception:
                    stored_path = str(p)

                if stored_path not in state:
                    state.append(stored_path)
                    added_count += 1

            choices = [Path(p).name for p in state]
            return (
                f"✅ Added {added_count} file(s). Total in library: {len(state)}",
                gr.update(choices=choices, value=[]),
                state,
                gr.update(value=None)
            )

        add_btn.click(fn=ui_add_to_library, inputs=[uploader, uploaded_files_state], outputs=[add_status, library_items, uploaded_files_state, uploader])

        def handle_process(selected_basenames, state_list):
            state = list(state_list) if state_list else []
            if not selected_basenames:
                return "⚠️ Please select PDF(s) from the library.", None
            filepaths = [p for p in state if Path(p).name in selected_basenames]
            if not filepaths:
                return "⚠️ Selected files not found in the library.", None
            return process_new_pdfs(filepaths)

        process_btn.click(fn=handle_process, inputs=[library_items, uploaded_files_state], outputs=[add_status, download_btn])

        # ------------------ Chat / RAG handlers ------------------
        def _build_question_choices():
            return [q for (q, _, _) in chat_history.values()]

        def handle_question(query):
            global chat_counter
            if not query or not query.strip():
                return "Please ask a question.", ""
            ans, srcs = rag_query(query)
            chat_counter += 1
            chat_id = f"Chat {chat_counter}"
            chat_history[chat_id] = (query, ans, srcs)
            q_choices = _build_question_choices()
            # ensure the View Sources button becomes visible for new chat
            return ans, srcs, gr.update(visible=True), gr.update(choices=q_choices, value=q_choices[-1] if q_choices else None)

        query_box.submit(fn=handle_question, inputs=[query_box], outputs=[answer_box, sources_box, view_sources_btn, history_radio])

        def load_chat(selected_question):
            if not selected_question:
                return "", "", "No sources", gr.update(visible=False)
            for _, (q, ans, srcs) in chat_history.items():
                if q == selected_question:
                    return q, ans, srcs, gr.update(visible=True)
            return "", "", "No sources", gr.update(visible=False)

        history_radio.change(fn=load_chat, inputs=[history_radio], outputs=[query_box, answer_box, sources_box, view_sources_btn])
        new_chat_btn.click(fn=lambda: ("", "", "", gr.update(visible=False)), inputs=None, outputs=[query_box, answer_box, sources_box, view_sources_btn])

        # ------------------ Search handlers ------------------
        def open_search_ui():
            return gr.update(visible=True), gr.update(visible=True), gr.update(visible=True)

        def perform_search(query):
            q = (query or "").strip().lower()
            if not q:
                return "⚠️ Enter search text.", gr.update(choices=[q for (q,_,_) in chat_history.values()], value=None)
            matches, matched_questions = [], []
            for _, (user_q, ans, srcs) in chat_history.items():
                hay = f"{user_q}\n{ans}".lower()
                if q in hay:
                    preview = (ans.strip()[:120] + "...") if len(ans.strip()) > 120 else ans.strip()
                    matches.append(f"**Q:** {user_q}\n\nA preview: {preview}\n")
                    matched_questions.append(user_q)
            if not matches:
                return f"🔍 No matching chats for: **{query}**", gr.update(choices=[q for (q,_,_) in chat_history.values()], value=None)
            md = "### Search results\n\n" + "\n---\n".join(matches)
            return md, gr.update(choices=matched_questions, value=matched_questions[0] if matched_questions else None)

        def clear_search():
            return gr.update(value=""), gr.update(visible=False), gr.update(visible=False), gr.update(choices=[q for (q,_,_) in chat_history.values()], value=None)

        search_btn.click(fn=open_search_ui, inputs=None, outputs=[search_input, search_results, clear_search_btn])
        search_input.submit(fn=perform_search, inputs=[search_input], outputs=[search_results, history_radio])
        search_input.change(fn=perform_search, inputs=[search_input], outputs=[search_results, history_radio])
        clear_search_btn.click(fn=clear_search, inputs=None, outputs=[search_input, search_results, clear_search_btn, history_radio])

        # ------------------ Sources Panel Handlers ------------------
        def open_sources(srcs):
            if not srcs:
                srcs = "No sources available."
            # return the content for the Markdown component and make the panel visible
            return srcs, gr.update(visible=True)

        def close_sources():
            return gr.update(visible=False)

        # When clicking View Sources, update the panel content and show the panel
        view_sources_btn.click(fn=open_sources, inputs=[sources_box], outputs=[sources_content, sources_panel])
        close_sources_btn.click(fn=close_sources, inputs=None, outputs=[sources_panel])

        demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, share=False)
#Add 

# Run
if __name__ == "__main__":
    launch_gradio()
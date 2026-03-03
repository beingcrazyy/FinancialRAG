from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from financial_rag.evaluation.metadata_extraction_agent import extract_metadata
from pathlib import Path
from financial_rag.ingestion.pdf_loader import PDFLoader
import pprint
import os

#----------------------------------------------------------
# GETTING THE CHUNKS OF THE DOCUMENT 
#----------------------------------------------------------

def get_text(docs):
    text = []
    for d in docs[:8]:
        if d.page_content.strip():
            text.append(d.page_content)
        if sum(len(i) for i in text) >= 3000:
            break
    return "\n".join(text)
         

def load_and_chunk_document(doc_path : str):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 3000,
        chunk_overlap = 200
    )

    loader = PDFLoader()
    docs = loader.load(doc_path)

    # NOTE:
    # RecursiveCharacterTextSplitter expects LangChain Document objects.
    # Our PDFLoader now returns internal RAGDocument models.
    # This will be refactored into a proper Chunker later.
    # For now, we simply return raw documents.
    chunks = docs

    return chunks

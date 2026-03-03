from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyMuPDFLoader

from financial_rag.models.document import Document as RAGDocument


# ==========================================================
# Base Loader Interface
# ==========================================================

class BaseLoader(ABC):
    """
    All loaders must return internal RAGDocument objects.
    External library objects must never leak outside this layer.
    """

    @abstractmethod
    def load(self, source: str) -> List[RAGDocument]:
        pass


# ==========================================================
# PDF Loader Implementation
# ==========================================================

class PDFLoader(BaseLoader):
    """
    Loads a PDF file and converts it into internal RAGDocument objects.
    """

    def load(self, source: str) -> List[RAGDocument]:
        file_path = Path(source)
        loader = PyMuPDFLoader(file_path)
        external_docs = loader.load()

        rag_documents: List[RAGDocument] = []

        for d in external_docs:
            rag_documents.append(
                RAGDocument(
                    page_content=d.page_content,
                    metadata={
                        "source": str(file_path),
                        "page_number": d.metadata.get("page", None),
                        **d.metadata,
                    },
                    source_type="pdf",
                )
            )

        return rag_documents
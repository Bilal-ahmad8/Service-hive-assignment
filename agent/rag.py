"""
RAG (Retrieval-Augmented Generation) pipeline for the AutoStream AI Agent.
Loads the knowledge base, creates vector embeddings, and provides
similarity-based retrieval for answering product queries.
"""

import os
# [LIMIT EXHAUSTED] Google Gemini API limit exhausted — switched to HuggingFace local embeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class KnowledgeBase:
    """
    Manages the AutoStream knowledge base using FAISS vector store
    and HuggingFace embeddings for semantic search.
    """

    def __init__(self):
        self.vectorstore = None
        self._build_index()

    def _build_index(self):
        """Load the knowledge base markdown file, chunk it, and build a FAISS index."""
        kb_path = os.path.join(
            os.path.dirname(__file__), "..", "knowledge_base", "autostream_kb.md"
        )
        kb_path = os.path.abspath(kb_path)

        with open(kb_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Split the document into semantically meaningful chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=80,
            separators=["\n## ", "\n### ", "\n\n", "\n", " "],
        )
        chunks = splitter.split_text(content)
        docs = [Document(page_content=chunk, metadata={"source": "autostream_kb"}) for chunk in chunks]

        # [LIMIT EXHAUSTED] Google embedding API limit exhausted — switched to HuggingFace local embeddings
        # embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = FAISS.from_documents(docs, embeddings)

        print(f"[RAG] Knowledge base loaded: {len(docs)} chunks indexed.")

    def retrieve(self, query: str, k: int = 3) -> str:
        """
        Retrieve the most relevant knowledge base chunks for a given query.

        Args:
            query: The user's question or search query.
            k: Number of top results to return.

        Returns:
            A concatenated string of the most relevant document chunks.
        """
        if self.vectorstore is None:
            return "Knowledge base not available."

        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n---\n\n".join([doc.page_content for doc in docs])

from typing import List, Dict, Any, Optional
import numpy as np
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from src.config import Config

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:
    TfidfVectorizer = None

class EmbeddingManager:
    """
    Handles vector data creation and search using LangChain tools.
    Uses SentenceTransformer for vectors and FAISS for storage.
    """
    def __init__(self):
        # Delay vector model loading to avoid heavy imports at startup
        self.vector_model: Optional[Any] = None
        self.vector_store = None
        self.retriever = None

    def _init_vector_model(self):
        """
        Load the vector model on demand. Try SentenceTransformer first,
        fall back to TF-IDF if that fails.
        """
        if self.vector_model is not None:
            return

        try:
            self.vector_model = SentenceTransformerEmbeddings(
                model_name=Config.VECTOR_MODEL,
                model_kwargs={"device": "cpu"}
            )
            return
        except Exception as e:
            print(f"SentenceTransformer failed, using TF-IDF: {e}")

        if TfidfVectorizer is None:
            raise RuntimeError(
                "No vector backend available and scikit-learn not found."
            )

        class TfidfEmbeddings:
            """Simple embedding wrapper using TF-IDF."""
            def __init__(self):
                self.vectorizer = TfidfVectorizer()
                self._fitted = False

            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                if not self._fitted:
                    X = self.vectorizer.fit_transform(texts)
                    self._fitted = True
                else:
                    X = self.vectorizer.transform(texts)
                return [row.toarray().ravel().tolist() for row in X]

            def embed_query(self, text: str) -> List[float]:
                if not self._fitted:
                    X = self.vectorizer.fit_transform([text])
                    self._fitted = True
                else:
                    X = self.vectorizer.transform([text])
                return X.toarray().ravel().tolist()

        self.vector_model = TfidfEmbeddings()

    def create_embeddings(self, documents: List[Document]):
        """
        Generate vectors for documents and store in FAISS.
        
        Args:
            documents: List of LangChain Document objects
        """
        try:
            if not documents:
                print("No documents to process.")
                return False
            # Load vector model if needed
            self._init_vector_model()
            # Build FAISS index from documents
            self.vector_store = FAISS.from_documents(
                documents, 
                self.vector_model
            )
            
            # Set up search retriever
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": Config.TOP_K}
            )
            
            return True
        except Exception as e:
            print(f"Vector generation failed: {str(e)}")
            return False

    def search(self, userQuestion: str, k: int = None) -> List[Document]:
        """
        Find relevant documents based on the user's question.
        
        Args:
            userQuestion: The search query
            k: Number of documents to return (defaults to Config.TOP_K)
            
        Returns:
            List[Document]: Matching Document objects
        """
        if not k:
            k = Config.TOP_K
        if not self.vector_store:
            return []

        try:
            # Use the retriever to find relevant content
            if not self.retriever and self.vector_store:
                self.retriever = self.vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": k or Config.TOP_K}
                )

            relevant_docs = self.retriever.get_relevant_documents(userQuestion)
            return relevant_docs
        except Exception as e:
            print(f"Search failed: {str(e)}")
            return []

    def clear_embeddings(self):
        """Reset the vector store and retriever."""
        self.vector_store = None
        self.retriever = None
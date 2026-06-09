from __future__ import annotations

from pathlib import Path
from typing import Any
import chromadb

from rag.parser import parse_policy_markdown


class ChromaPolicyStore:
    """Student scaffold for the real Chroma-backed policy index."""

    def __init__(
        self,
        persist_directory: Path,
        embedding_model: Any,
        collection_name: str = "policy_chunks",
    ) -> None:
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        
        # Đảm bảo thư mục lưu trữ DB tồn tại
        self.persist_directory.parent.mkdir(parents=True, exist_ok=True)
        
        # Khởi tạo PersistentClient cho Chroma DB
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        
        # Lấy hoặc tạo collection lưu trữ
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def ensure_index(self, markdown_path: Path) -> None:
        # Nếu collection rỗng, tự động build index từ file markdown
        if self.collection.count() == 0:
            self.rebuild(markdown_path)

    def rebuild(self, markdown_path: Path) -> None:
        # Kiểm tra file markdown tồn tại
        if not markdown_path.exists():
            raise FileNotFoundError(f"Markdown policy file not found at {markdown_path}")
            
        with open(markdown_path, "r", encoding="utf-8") as f:
            markdown_text = f.read()
            
        # Parse nội dung thành các chunk có cấu trúc
        chunks = parse_policy_markdown(markdown_text)
        if not chunks:
            return
            
        # Xóa collection cũ nếu tồn tại để tránh trùng ID
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        
        # Tạo dữ liệu đưa vào vector store
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        documents = [c["rendered_text"] for c in chunks]
        metadatas = [{
            "section_h2": c["section_h2"],
            "section_h3": c["section_h3"],
            "citation": c["citation"],
        } for c in chunks]
        
        # Sử dụng model SentenceTransformer để embed tất cả các văn bản
        embeddings = self.embedding_model.embed_documents(documents)
        
        # Đưa dữ liệu vào collection
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        # Sinh vector đặc trưng cho câu truy vấn
        query_embedding = self.embedding_model.embed_query(query)
        
        # Query Chroma DB để lấy top-k kết quả gần nhất
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        
        hits = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if "metadatas" in results and results["metadatas"] else [None] * len(docs)
            dists = results["distances"][0] if "distances" in results and results["distances"] else [0.0] * len(docs)
            for doc, meta, dist in zip(docs, metas, dists):
                hits.append({
                    "citation": meta.get("citation", "") if meta else "",
                    "content": doc,
                    "distance": float(dist),
                })
                
        return hits

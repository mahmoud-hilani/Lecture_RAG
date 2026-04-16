import os
import sys
import glob
from typing import List, Dict, Tuple
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from groq import Groq
from tqdm import tqdm
import gradio as gr

# Data Structures
@dataclass
class Chunk:
    text: str 
    source: str
    page: int
    chunk_id: str

@dataclass
class RetrievedContext:
    text: str
    source: str
    page: int
    similarity_score: float

# Components
class DocumentProcessor:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_pdf(self, pdf_path: str) -> List[Tuple[str, int]]:
        print(f"# Reading PDF File: {pdf_path}")
        reader = PdfReader(pdf_path)
        pages_content = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip(): 
                pages_content.append((text, page_num))
        return pages_content
    
    def chunk_text(self, text: str, source: str, page: int) -> List[Chunk]:
        chunks = []
        text_length = len(text)
        start = 0
        chunk_counter = 0
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk_id = f"{source}_page{page}_chunk{chunk_counter}"
                chunks.append(Chunk(
                    text=chunk_text,
                    source=source,
                    page=page,
                    chunk_id=chunk_id
                ))
                chunk_counter += 1
            
            start = end - self.chunk_overlap
            if start >= text_length - self.chunk_overlap:
                break
        return chunks 
    
    def process_pdf(self, pdf_path: str) -> List[Chunk]:
        filename = os.path.basename(pdf_path)
        pages = self.load_pdf(pdf_path)
        all_chunks = []
        for text, page_num in tqdm(pages, desc=f"Processing {filename}", file=sys.stdout):
            chunks = self.chunk_text(text, filename, page_num)
            all_chunks.extend(chunks)
        return all_chunks

class VectorDatabase:
    def __init__(self, collection_name: str = "lecture_notes"):
        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True
        ))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "University Lecture Notes"}
        )
        print("# Loading the Embedding Model...")
        self.embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        print("# Embedding Model Loaded.")
    
    def add_chunks(self, chunks: List[Chunk]):
        if not chunks: return
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [
            {
                "source": chunk.source,
                "page": chunk.page,
                "text_preview": chunk.text[:100] + "..."
            } for chunk in chunks
        ]
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )
    
    def search(self, query: str, top_k: int = 3) -> List[RetrievedContext]:
        query_embedding = self.embedding_model.encode([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        contexts = []
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                contexts.append(RetrievedContext(
                    text=results['documents'][0][i],
                    source=results['metadatas'][0][i]['source'],
                    page=results['metadatas'][0][i]['page'],
                    similarity_score=1 - results['distances'][0][i]
                ))
        return contexts
    
    def get_stats(self) -> Dict:
        return {
            "total_chunks": self.collection.count(),
            "collection_name": self.collection.name
        }

class LLMHandler:
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=api_key)
        self.model = model
    
    def generate_answer(self, question: str, contexts: List[RetrievedContext]) -> str:
        system_prompt = """أنت مساعد أكاديمي ذكي متخصص في مساعدة الطلاب الجامعيين.
مهمتك:
1. الإجابة على أسئلة الطالب باستخدام المواد الدراسية المقدمة فقط
2. إذا لم تجد الإجابة في المواد، قل ذلك بوضوح
3. كن دقيقاً ومحدداً في إجاباتك
4. استخدم لغة واضحة وأكاديمية

قواعد مهمة:
- لا تخترع معلومات غير موجودة في المواد
- إذا كانت المعلومات غير كافية، اطلب توضيحاً
- أجب بالعربية أو الإنجليزية حسب لغة السؤال
"""
        context_text = "\n\n---\n\n".join([
            f"[من {ctx.source} - صفحة {ctx.page}]\n{ctx.text}" for ctx in contexts
        ])
        user_message = f"السياق من المحاضرات:\n\n{context_text}\n\n---\n\nسؤال الطالب: {question}\n\nالرجاء الإجابة بناءً على المعلومات الموجودة في السياق أعلاه فقط."
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.2,
            max_tokens=1024
        )
        return response.choices[0].message.content

class LectureSaver3000:
    def __init__(self, groq_api_key: str, chunk_size: int = 800, chunk_overlap: int = 100, top_k: int = 3):
        self.processor = DocumentProcessor(chunk_size, chunk_overlap)
        self.vector_db = VectorDatabase()
        self.llm = LLMHandler(groq_api_key)
        self.top_k = top_k
        self.is_loaded = False
    
    def ingest_lectures(self, pdf_paths: List[str]):
        all_chunks = []
        for pdf_path in pdf_paths:
            if not os.path.exists(pdf_path):
                print(f"File not found: {pdf_path}")
                continue
            chunks = self.processor.process_pdf(pdf_path)
            all_chunks.extend(chunks)
            
        if all_chunks:
            self.vector_db.add_chunks(all_chunks)
            self.is_loaded = True
            print(f"Loaded {self.vector_db.get_stats()['total_chunks']} chunks into VDB.")
        else:
            print("No text data found.")
    
    def ask(self, question: str) -> str:
        if not self.is_loaded:
            return "❌ No lectures are currently loaded to answer the question."
        
        contexts = self.vector_db.search(question, self.top_k)
        if not contexts:
            return "There is no relatable information in the provided lectures."
        
        answer = self.llm.generate_answer(question, contexts)
        
        # Append sources
        sources_text = "\n\n**Sources:**\n"
        seen_sources = set()
        for i, ctx in enumerate(contexts, 1):
            source_key = (ctx.source, ctx.page)
            if source_key not in seen_sources:
                sources_text += f"{i}) {ctx.source} [Page = {ctx.page}]\n"
                seen_sources.add(source_key)
        
        return answer + sources_text

# System Initialization
print("Initializing Environment...")
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    # Fallback to empty key to permit interface rendering, though queries will fail without it.
    api_key = "PLEASE_SET_GROQ_API_KEY_IN_SPACE_SECRETS"

print("Creating LectureSaver3000 instance...")
rag_system = LectureSaver3000(groq_api_key=api_key)

print("Ingesting VR_Lectures...")
# Get PDFs from 'VR_Lectures' folder
pdf_files = glob.glob("VR_Lectures/*.pdf")
if pdf_files:
    rag_system.ingest_lectures(pdf_files)
else:
    print("WARNING: No PDFs found in the VR_Lectures directory.")

def chat_interface(user_message, history):
    if api_key == "PLEASE_SET_GROQ_API_KEY_IN_SPACE_SECRETS":
        return "⚠️ Error: The Groq API Key has not been configured in the Hugging Face Space secrets."
    return rag_system.ask(user_message)

# Gradio App
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎓 Lecture Saver 3000")
    gr.Markdown("Ask questions based on your course slides. The system will retrieve context from uploaded lectures and cite its sources.")
    
    chatbot = gr.ChatInterface(
        fn=chat_interface,
        examples=[
            "عرّف ال convex hull ؟",
            "What relies on the Z-Buffer algorithm?"
        ],
        title="Chat with your Lectures"
    )

if __name__ == "__main__":
    demo.launch()

# Build vector database for customer support documents
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

VECTOR_DB = "support_vector_db"

files = [
    "documents/company_policy.txt",
    "documents/pricing_guide.txt",
    "documents/technical_manual.txt",
    "documents/faq.txt"
]

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

if os.path.exists(VECTOR_DB):
    print("Vector DB already exists")
    exit()

documents = []

for file in files:
    loader = TextLoader(file)
    documents.extend(loader.load())

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local(VECTOR_DB)

print(f"Created vector DB with {len(chunks)} chunks")
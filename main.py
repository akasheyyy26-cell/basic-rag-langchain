from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import FAISS


loader = TextLoader("data.txt")
documents = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10
)

chunks = splitter.split_documents(documents)

print(f"Chunks: {len(chunks)}")

# Embedding Model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector = embeddings.embed_query(
    "Machine Learning is a subset of AI"
)

print("\nVector Length:", len(vector))
print("First 5 Values:", vector[:5])

# Create Vector Database
vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

print("\nFAISS Vector Store Created Successfully!")

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

query = "What is Machine Learning?"

results = vectorstore.similarity_search(query, k=2)

print("\nRetrieved Results:")
for i, doc in enumerate(results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)
import os
from llama_index.core import (
    VectorStoreIndex, 
    SimpleDirectoryReader, 
    StorageContext, 
    load_index_from_storage, 
    Settings
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

# 1. DEFINE LOCAL SETTINGS (Must match for both saving and loading)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = OpenAILike(
    model="local-model", 
    api_base="http://localhost:1234/v1", 
    api_key="not-needed",
    is_chat_model=True
)

PERSIST_DIR = "./storage"

# 2. CHECK FOR PERSISTENT STORAGE
if not os.path.exists(PERSIST_DIR):
    print("No existing index found. Creating new index from ./data...")
    # Load documents and create index
    documents = SimpleDirectoryReader("./data").load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # Store it for next time
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Index created and saved to {PERSIST_DIR}")
else:
    print(f"Loading existing index from {PERSIST_DIR}...")
    # Rebuild storage context
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    # Load index
    index = load_index_from_storage(storage_context)
    print("Index loaded successfully.")

# 3. QUERY AS USUAL
query_engine = index.as_query_engine()
response = query_engine.query("What is the taxability of Long term capital gains?")
print("\nAI Response:\n", response)
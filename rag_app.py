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

# 1. LOCAL SETTINGS
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = OpenAILike(model="local-model", api_base="http://localhost:1234/v1", api_key="not-needed", is_chat_model=True)

PERSIST_DIR = "./storage"

# 2. LOAD OR CREATE THE INDEX
if not os.path.exists(PERSIST_DIR):
    print("Initial setup: Indexing all documents...")
    documents = SimpleDirectoryReader("./data").load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
else:
    print("Loading existing index...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
    
    # --- INCREMENTAL REFRESH LOGIC ---
    print("Checking for new or modified documents in ./data...")
    # Refresh only picks up what's new/changed
    new_docs = SimpleDirectoryReader("./data").load_data()
    refreshed_docs = index.refresh_ref_docs(new_docs)
    
    # Check if anything actually changed
    if any(refreshed_docs):
        print("Updates detected. Saving changes to storage...")
        index.storage_context.persist(persist_dir=PERSIST_DIR)
    else:
        print("No changes detected. Using existing embeddings.")

# 3. QUERY
query_engine = index.as_query_engine()
response = query_engine.query("What's the latest info added?")
print("\nAI Response:\n", response)
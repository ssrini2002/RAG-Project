import os
from llama_index.core import (
    VectorStoreIndex, 
    SimpleDirectoryReader, 
    StorageContext, 
    load_index_from_storage, 
    Settings
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# We only need the Embedding model to update the index (no LLM needed)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

PERSIST_DIR = "./storage"
DATA_DIR = "./data"

def update_vector_store():
    if not os.path.exists(PERSIST_DIR):
        print("📥 Initializing storage... indexing everything.")
        documents = SimpleDirectoryReader(DATA_DIR).load_data()
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        print("✅ Done! Storage created.")
    else:
        print("🔍 Checking for updates in /data...")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
        
        # Incremental check
        new_docs = SimpleDirectoryReader(DATA_DIR).load_data()
        refreshed_docs = index.refresh_ref_docs(new_docs)
        
        if any(refreshed_docs):
            print(f"✨ Found changes in {sum(refreshed_docs)} documents. Updating...")
            index.storage_context.persist(persist_dir=PERSIST_DIR)
            print("✅ Storage updated.")
        else:
            print("🙌 No changes found. Your index is already up to date.")

if __name__ == "__main__":
    update_vector_store()
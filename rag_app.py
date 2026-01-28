import os
import sys
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

# 1. SETTINGS
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = OpenAILike(model="local-model", api_base="http://localhost:1234/v1", api_key="not-needed", is_chat_model=True)

PERSIST_DIR = "./storage"

# 2. LOAD ONLY (Fast)
if not os.path.exists(PERSIST_DIR):
    print("Error: No index found. Please run 'python update_index.py' first.")
    sys.exit()

storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
index = load_index_from_storage(storage_context)
query_engine = index.as_query_engine()

# 3. INTERACTIVE CHAT
print("\n Local RAG System Ready. Type 'exit' to quit.")
while True:
    user_input = input("\nAsk a question: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    
    response = query_engine.query(user_input)
    print(f"\nAI: {response}")
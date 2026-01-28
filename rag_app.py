from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

# 1. Local Embeddings (The part that turns text into numbers)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 2. Local LLM via OpenAILike (The "Universal Remote")
Settings.llm = OpenAILike(
    model="local-model", 
    api_base="http://localhost:1234/v1", 
    api_key="not-needed",
    is_chat_model=True
)

# 3. Load documents from your folder
print("Indexing your data...")
documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)

# 4. Query the index
query_engine = index.as_query_engine()
response = query_engine.query("Which section talks about salary to an employee?")
print("\nAI Response:\n", response)
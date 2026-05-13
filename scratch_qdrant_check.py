import sys
from pathlib import Path
sys.path.append('c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')

from dotenv import load_dotenv
load_dotenv()

from backend.rag.vector_runtime import vector_store_needs_rebuild

print("Checking vector_store_needs_rebuild()...")
result = vector_store_needs_rebuild()
print(f"Result: {result}")

import os
from qdrant_client import QdrantClient
try:
    print(f"QDRANT_URL: {os.getenv('QDRANT_URL')}")
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=10
    )
    from backend.rag import config
    collection_name = os.getenv("QDRANT_COLLECTION_NAME", config.VECTOR_COLLECTION_NAME)
    print(f"Collection Name: {collection_name}")
    exists = client.collection_exists(collection_name)
    print(f"Exists: {exists}")
    if exists:
        count = client.count(collection_name=collection_name)
        print(f"Count: {count}")
except Exception as e:
    import traceback
    traceback.print_exc()

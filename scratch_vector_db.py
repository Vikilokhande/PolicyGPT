import sys
from pathlib import Path
sys.path.append('c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')

from dotenv import load_dotenv
load_dotenv()

from backend.rag.vector_runtime import get_retrieval_vector_db

print("Calling get_retrieval_vector_db...")
try:
    db = get_retrieval_vector_db()
    print(f"Type: {type(db)}")
    print(f"Value: {db}")
    print(f"Is None? {db is None}")
except Exception as e:
    import traceback
    traceback.print_exc()


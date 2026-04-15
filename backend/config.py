import os

DEFAULT_SUPABASE_URL = "https://xqgyncqmbhnsyircawkg.supabase.co"
DEFAULT_SUPABASE_SERVICE_ROLE_KEY = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InhxZ3luY3FtYmhuc3lpcmNhd2tnIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIs"
    "ImlhdCI6MTc3NTA0Njc0NiwiZXhwIjoyMDkwNjIyNzQ2fQ."
    "Vamdxxh7k9oUmgPPutqnVgq3tBHiVIOTh7gzB3p5Geo"
)

SUPABASE_URL = os.getenv("SUPABASE_URL", DEFAULT_SUPABASE_URL).strip()
SUPABASE_SERVICE_ROLE_KEY = (
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or os.getenv("SUPABASE_KEY")
    or DEFAULT_SUPABASE_SERVICE_ROLE_KEY
).strip()
SUPABASE_KEY = SUPABASE_SERVICE_ROLE_KEY
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "policy-documents").strip()

TEMP_FOLDER = os.getenv("TEMP_FOLDER", "backend/temp").strip()

LOCAL_MIGRATION_SOURCE = os.getenv("LOCAL_MIGRATION_SOURCE", "policies").strip()

MAX_PDF_SIZE_BYTES = int(os.getenv("MAX_PDF_SIZE_BYTES", str(50 * 1024 * 1024)))

# Re-export the RAG config module for retrieval components that share a common
# `from backend.config import config` import path.
from backend.rag import config as config  # noqa: E402

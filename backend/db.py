import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker

from backend.services.document_status import DOCUMENT_STATUS_INDEXING

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)

    try:
        return int(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _normalize_database_url(url: str) -> str:
    normalized = str(url or "").strip()

    if normalized.startswith("mysql://"):
        return normalized.replace("mysql://", "mysql+pymysql://", 1)

    return normalized


def _build_database_url() -> str:
    configured_url = _normalize_database_url(
        os.getenv("DATABASE_URL") or os.getenv("MYSQL_DATABASE_URL") or ""
    )

    if configured_url:
        return configured_url

    host = (os.getenv("DB_HOST") or "127.0.0.1").strip()
    port = (os.getenv("DB_PORT") or "3307").strip()
    name = (os.getenv("DB_NAME") or "policy_ai").strip()
    user = (os.getenv("DB_USER") or "root").strip()
    password = os.getenv("DB_PASSWORD")

    if password is None:
        raise RuntimeError(
            "Database configuration missing. Set DATABASE_URL or DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD."
        )

    return (
        f"mysql+pymysql://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{name}"
    )


def _build_connect_args() -> dict:
    connect_args = {
        "connect_timeout": _env_int("DB_CONNECT_TIMEOUT", 10),
        "charset": (os.getenv("DB_CHARSET") or "utf8mb4").strip(),
    }

    read_timeout = _env_int("DB_READ_TIMEOUT", 30)
    write_timeout = _env_int("DB_WRITE_TIMEOUT", 30)

    if read_timeout > 0:
        connect_args["read_timeout"] = read_timeout

    if write_timeout > 0:
        connect_args["write_timeout"] = write_timeout

    if _env_bool("DB_SSL_DISABLED", False):
        return connect_args

    ssl_mode = (os.getenv("DB_SSL_MODE") or "").strip().lower()
    ssl_options = {}

    for env_name, ssl_key in (
        ("DB_SSL_CA", "ca"),
        ("DB_SSL_CERT", "cert"),
        ("DB_SSL_KEY", "key"),
    ):
        value = (os.getenv(env_name) or "").strip()

        if value:
            ssl_options[ssl_key] = value

    if ssl_mode in {"require", "required", "verify_ca", "verify_identity"} or ssl_options:
        connect_args["ssl"] = ssl_options

    return connect_args


DATABASE_URL = _build_database_url()

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    # Recycle connections every 10 minutes to avoid MySQL's wait_timeout
    # killing idle connections (default 8 hours is too aggressive for
    # connection pools that sit idle between test runs).
    pool_recycle=_env_int("DB_POOL_RECYCLE", 600),
    # Doubled from 5→10 to handle concurrent /ask requests without
    # exhausting the pool during sequential LLM calls.
    pool_size=_env_int("DB_POOL_SIZE", 10),
    # Doubled from 10→20 to provide burst headroom.  These overflow
    # connections are closed immediately after use.
    max_overflow=_env_int("DB_MAX_OVERFLOW", 20),
    # Reduced from 30→15 seconds.  If we can't get a connection in 15s
    # the pool is saturated and we should fail fast with a clear error
    # instead of making the client wait.
    pool_timeout=_env_int("DB_POOL_TIMEOUT", 15),
    pool_use_lifo=_env_bool("DB_POOL_USE_LIFO", True),
    connect_args=_build_connect_args(),
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def ensure_policy_documents_schema():
    from backend.models import HrReply, HrRequest
    inspector=inspect(engine)

    if inspector.has_table("users"):
        with engine.begin() as connection:
            user_columns={column["name"] for column in inspect(connection).get_columns("users")}

            if "portal_role" not in user_columns:
                connection.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN portal_role VARCHAR(50) NOT NULL DEFAULT 'employee'"
                    )
                )

            if "tenant_id" not in user_columns:
                connection.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"
                    )
                )

            refreshed_user_columns={column["name"] for column in inspect(connection).get_columns("users")}
            if "portal_role" in refreshed_user_columns and "role" in refreshed_user_columns:
                connection.execute(
                    text(
                        "UPDATE users "
                        "SET portal_role = CASE "
                        "WHEN portal_role IS NULL OR portal_role = '' THEN LOWER(CAST(role AS CHAR)) "
                        "WHEN LOWER(CAST(role AS CHAR)) = 'management' AND LOWER(portal_role) = 'employee' THEN 'management' "
                        "WHEN LOWER(portal_role) NOT IN ('employee', 'admin', 'management', 'hr') THEN LOWER(CAST(role AS CHAR)) "
                        "ELSE portal_role END"
                    )
                )

    if inspector.has_table("chat_history"):
        with engine.begin() as connection:
            chat_columns={column["name"] for column in inspect(connection).get_columns("chat_history")}

            if "conversation_id" not in chat_columns:
                connection.execute(
                    text(
                        "ALTER TABLE chat_history ADD COLUMN conversation_id VARCHAR(120) NULL"
                    )
                )

            if "conversation_title" not in chat_columns:
                connection.execute(
                    text(
                        "ALTER TABLE chat_history ADD COLUMN conversation_title VARCHAR(255) NULL"
                    )
                )

            if "tenant_id" not in chat_columns:
                connection.execute(
                    text(
                        "ALTER TABLE chat_history ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"
                    )
                )

            refreshed_chat_columns={column["name"] for column in inspect(connection).get_columns("chat_history")}

            if "conversation_id" in refreshed_chat_columns:
                connection.execute(
                    text(
                        "UPDATE chat_history "
                        "SET conversation_id = CONCAT('legacy:', CAST(id AS CHAR)) "
                        "WHERE conversation_id IS NULL OR conversation_id = ''"
                    )
                )

            if "conversation_title" in refreshed_chat_columns:
                connection.execute(
                    text(
                        "UPDATE chat_history "
                        "SET conversation_title = LEFT(question, 255) "
                        "WHERE conversation_title IS NULL OR conversation_title = ''"
                    )
                )

    if not inspector.has_table("policy_documents"):
        return
    with engine.begin() as connection:

        current_columns={column["name"] for column in inspect(connection).get_columns("policy_documents")}

        if "original_filename" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN original_filename VARCHAR(255) NULL"))

        if "supabase_url" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN supabase_url TEXT NULL"))

        if "storage_backend" not in current_columns:
            connection.execute(
                text(
                    "ALTER TABLE policy_documents ADD COLUMN storage_backend VARCHAR(50) NOT NULL DEFAULT 'supabase'"
                )
            )

        if "tenant_id" not in current_columns:
            connection.execute(
                text(
                    "ALTER TABLE policy_documents ADD COLUMN tenant_id VARCHAR(255) NOT NULL DEFAULT 'default'"
                )
            )

        if "local_source_path" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN local_source_path VARCHAR(1024) NULL"))

        if "uploaded_by" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN uploaded_by INTEGER NULL"))

        if "document_type" not in current_columns:
            connection.execute(
                text(
                    "ALTER TABLE policy_documents ADD COLUMN document_type VARCHAR(50) NOT NULL DEFAULT 'policy'"
                )
            )

        if "file_size" not in current_columns:
            connection.execute(
                text(
                    "ALTER TABLE policy_documents ADD COLUMN file_size INTEGER NOT NULL DEFAULT 0"
                )
            )

        if "embedding_status" not in current_columns:
            connection.execute(
                text(
                    f"ALTER TABLE policy_documents ADD COLUMN embedding_status VARCHAR(50) NOT NULL DEFAULT '{DOCUMENT_STATUS_INDEXING}'"
                )
            )
        else:
            embedding_status_column = connection.execute(
                text(
                    "SELECT DATA_TYPE, COLUMN_TYPE "
                    "FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA = DATABASE() "
                    "AND TABLE_NAME = 'policy_documents' "
                    "AND COLUMN_NAME = 'embedding_status'"
                )
            ).mappings().first()

            if embedding_status_column and str(embedding_status_column.get("DATA_TYPE") or "").lower() == "enum":
                connection.execute(
                    text(
                        "ALTER TABLE policy_documents "
                        "MODIFY COLUMN embedding_status "
                        "VARCHAR(50) NOT NULL DEFAULT 'INDEXING'"
                    )
                )

        if "chunk_count" not in current_columns:
            connection.execute(
                text(
                    "ALTER TABLE policy_documents ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0"
                )
            )

        if "embedding_model" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN embedding_model VARCHAR(255) NULL"))

        if "vector_collection" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN vector_collection VARCHAR(255) NULL"))

        if "last_processed" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN last_processed DATETIME NULL"))

        if "document_hash" not in current_columns:
            connection.execute(text("ALTER TABLE policy_documents ADD COLUMN document_hash VARCHAR(64) NULL"))

        refreshed_columns={column["name"] for column in inspect(connection).get_columns("policy_documents")}

        if "original_filename" in refreshed_columns:
            connection.execute(
                text(
                    "UPDATE policy_documents SET original_filename = filename "
                    "WHERE original_filename IS NULL OR original_filename = ''"
                )
            )

        if "status" in current_columns and "embedding_status" in refreshed_columns:
            connection.execute(
                text(
                    "UPDATE policy_documents SET embedding_status = status "
                    "WHERE embedding_status IS NULL OR embedding_status = '' OR LOWER(embedding_status) = 'pending'"
                )
            )

        if "embedding_status" in refreshed_columns:
            connection.execute(
                text(
                    "UPDATE policy_documents "
                    "SET embedding_status = CASE "
                    "WHEN LOWER(COALESCE(embedding_status, '')) IN ('active', 'completed', 'embedded', 'ready') THEN 'ACTIVE' "
                    "WHEN LOWER(COALESCE(embedding_status, '')) IN ('indexing', 'pending', 'processing') THEN 'INDEXING' "
                    "WHEN LOWER(COALESCE(embedding_status, '')) = 'deleting' THEN 'DELETING' "
                    "WHEN LOWER(COALESCE(embedding_status, '')) = 'deleted' THEN 'DELETED' "
                    "WHEN LOWER(COALESCE(embedding_status, '')) = 'failed' THEN 'FAILED' "
                    "WHEN COALESCE(chunk_count, 0) > 0 THEN 'ACTIVE' "
                    "ELSE 'INDEXING' END"
                )
            )

        if "storage_backend" in refreshed_columns:
            connection.execute(
                text(
                    "UPDATE policy_documents "
                    "SET storage_backend = CASE "
                    "WHEN supabase_url IS NULL OR supabase_url = '' THEN 'local_fallback' "
                    "ELSE 'supabase' END "
                    "WHERE storage_backend IS NULL OR storage_backend = ''"
                )
            )

        if "document_type" in refreshed_columns:
            connection.execute(
                text(
                    "UPDATE policy_documents "
                    "SET document_type = CASE "
                    "WHEN document_type IS NULL OR document_type = '' THEN 'policy' "
                    "ELSE document_type END"
                )
            )

        if "vector_collection" in refreshed_columns:
            connection.execute(
                text(
                    "UPDATE policy_documents "
                    "SET vector_collection = :coll "
                    "WHERE vector_collection IS NULL OR vector_collection = ''"
                ),
                {"coll": __import__('os').getenv("QDRANT_COLLECTION_NAME", "documents")},
            )

    try:
        Base.metadata.create_all(bind=engine, tables=[HrRequest.__table__, HrReply.__table__])
    except Exception:
        with engine.begin() as connection:
            if not inspect(connection).has_table("hr_requests"):
                connection.execute(
                    text(
                        "CREATE TABLE hr_requests ("
                        "id INTEGER NOT NULL AUTO_INCREMENT PRIMARY KEY, "
                        "requester_id INTEGER NOT NULL, "
                        "requester_name VARCHAR(255) NOT NULL DEFAULT '', "
                        "requester_email VARCHAR(255) NULL, "
                        "subject VARCHAR(500) NOT NULL, "
                        "description TEXT NULL, "
                        "priority VARCHAR(50) NOT NULL DEFAULT 'medium', "
                        "status VARCHAR(50) NOT NULL DEFAULT 'open', "
                        "created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "
                        "updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP, "
                        "tenant_id VARCHAR(255) NOT NULL DEFAULT 'default', "
                        "INDEX ix_hr_requests_requester_id (requester_id), "
                        "INDEX ix_hr_requests_status (status), "
                        "INDEX ix_hr_requests_tenant_id (tenant_id), "
                        "CONSTRAINT fk_hr_requests_requester_id FOREIGN KEY (requester_id) REFERENCES users (id)"
                        ")"
                    )
                )

            if not inspect(connection).has_table("hr_replies"):
                connection.execute(
                    text(
                        "CREATE TABLE hr_replies ("
                        "id INTEGER NOT NULL AUTO_INCREMENT PRIMARY KEY, "
                        "request_id INTEGER NOT NULL, "
                        "user_id INTEGER NOT NULL, "
                        "user_name VARCHAR(255) NOT NULL DEFAULT '', "
                        "user_role VARCHAR(50) NOT NULL DEFAULT 'hr', "
                        "message TEXT NOT NULL, "
                        "created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "
                        "INDEX ix_hr_replies_request_id (request_id), "
                        "CONSTRAINT fk_hr_replies_request_id FOREIGN KEY (request_id) REFERENCES hr_requests (id), "
                        "CONSTRAINT fk_hr_replies_user_id FOREIGN KEY (user_id) REFERENCES users (id)"
                        ")"
                    )
                )


def get_db():

    db=SessionLocal()

    try:

        yield db

    finally:

        db.close()

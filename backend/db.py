from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL="mysql+pymysql://root:Manohar%4045@127.0.0.1:3307/policy_ai"

engine=create_engine(

DATABASE_URL,

pool_pre_ping=True

)

SessionLocal=sessionmaker(

autocommit=False,

autoflush=False,

bind=engine

)

Base=declarative_base()


def ensure_policy_documents_schema():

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
                    "ALTER TABLE policy_documents ADD COLUMN embedding_status VARCHAR(50) NOT NULL DEFAULT 'pending'"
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
                    "WHERE embedding_status IS NULL OR embedding_status = '' OR embedding_status = 'pending'"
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
                    "SET vector_collection = 'docktalk_assistant' "
                    "WHERE vector_collection IS NULL OR vector_collection = ''"
                )
            )


def get_db():

    db=SessionLocal()

    try:

        yield db

    finally:

        db.close()

import os
import time
from pathlib import Path

from backend.config import TEMP_FOLDER
from backend.services.supabase_storage import (
    SupabaseStorageError,
    delete_pdf as supabase_delete_pdf,
    list_pdfs as supabase_list_pdfs,
    upload_pdf as supabase_upload_pdf,
)


class StorageAdapterError(RuntimeError):
    """Raised when the configured storage adapter cannot complete an operation."""


class BaseStorageAdapter:
    backend_name = "base"

    def upload_pdf(self, file_bytes: bytes, file_name: str):
        raise StorageAdapterError(f"{self.backend_name} upload is not implemented.")

    def delete_document(self, *, file_name: str = "", local_source_path: str = ""):
        raise StorageAdapterError(f"{self.backend_name} delete is not implemented.")

    def list_pdfs(self, *, force_refresh: bool = False):
        raise StorageAdapterError(f"{self.backend_name} list is not implemented.")


class LocalStorageAdapter(BaseStorageAdapter):
    backend_name = "local"

    def upload_pdf(self, file_bytes: bytes, file_name: str):
        normalized_name = Path(file_name or "document.pdf").name
        if not normalized_name.lower().endswith(".pdf"):
            normalized_name = f"{Path(normalized_name).stem or 'document'}.pdf"

        target_dir = Path(TEMP_FOLDER)
        target_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{int(time.time() * 1000)}_{normalized_name}"
        target_path = target_dir / stored_name
        target_path.write_bytes(file_bytes)
        return {
            "original_filename": normalized_name,
            "filename": stored_name,
            "public_url": "",
            "local_path": str(target_path),
        }

    def delete_document(self, *, file_name: str = "", local_source_path: str = ""):
        if local_source_path:
            Path(local_source_path).unlink(missing_ok=True)
            return

        if file_name:
            (Path(TEMP_FOLDER) / Path(file_name).name).unlink(missing_ok=True)

    def list_pdfs(self, *, force_refresh: bool = False):
        _ = force_refresh
        target_dir = Path(TEMP_FOLDER)
        if not target_dir.exists():
            return []
        return [{"name": path.name} for path in target_dir.glob("*.pdf")]


class SupabaseStorageAdapter(BaseStorageAdapter):
    backend_name = "supabase"

    def upload_pdf(self, file_bytes: bytes, file_name: str):
        try:
            return supabase_upload_pdf(file_bytes, file_name)
        except SupabaseStorageError as exc:
            raise StorageAdapterError(str(exc)) from exc

    def delete_document(self, *, file_name: str = "", local_source_path: str = ""):
        if file_name:
            try:
                supabase_delete_pdf(file_name)
            except SupabaseStorageError as exc:
                raise StorageAdapterError(str(exc)) from exc

        if local_source_path:
            Path(local_source_path).unlink(missing_ok=True)

    def list_pdfs(self, *, force_refresh: bool = False):
        try:
            return supabase_list_pdfs(force_refresh=force_refresh)
        except SupabaseStorageError as exc:
            raise StorageAdapterError(str(exc)) from exc


class S3StorageAdapter(BaseStorageAdapter):
    backend_name = "s3"

    def _client(self):
        try:
            import boto3
        except Exception as exc:  # pragma: no cover - optional dependency path
            raise StorageAdapterError("boto3 is required for the S3 storage adapter.") from exc

        bucket_name = str(os.getenv("AWS_S3_BUCKET", "")).strip()
        if not bucket_name:
            raise StorageAdapterError("AWS_S3_BUCKET is not configured.")

        return boto3.client("s3"), bucket_name

    def upload_pdf(self, file_bytes: bytes, file_name: str):
        client, bucket_name = self._client()
        normalized_name = Path(file_name or "document.pdf").name
        stored_name = f"{int(time.time() * 1000)}_{normalized_name}"
        client.put_object(
            Bucket=bucket_name,
            Key=stored_name,
            Body=file_bytes,
            ContentType="application/pdf",
        )
        region = str(os.getenv("AWS_DEFAULT_REGION", "us-east-1")).strip() or "us-east-1"
        public_url = f"https://{bucket_name}.s3.{region}.amazonaws.com/{stored_name}"
        return {
            "original_filename": normalized_name,
            "filename": stored_name,
            "public_url": public_url,
            "local_path": "",
        }

    def delete_document(self, *, file_name: str = "", local_source_path: str = ""):
        client, bucket_name = self._client()
        if file_name:
            client.delete_object(Bucket=bucket_name, Key=Path(file_name).name)
        if local_source_path:
            Path(local_source_path).unlink(missing_ok=True)

    def list_pdfs(self, *, force_refresh: bool = False):
        _ = force_refresh
        client, bucket_name = self._client()
        response = client.list_objects_v2(Bucket=bucket_name)
        return [
            {"name": item.get("Key", "")}
            for item in response.get("Contents", []) or []
            if str(item.get("Key", "")).lower().endswith(".pdf")
        ]


def get_storage_adapter(storage_backend: str = "supabase"):
    normalized_backend = str(storage_backend or "supabase").strip().lower()
    if normalized_backend in {"local", "local_fallback", "local_temp"}:
        return LocalStorageAdapter()
    if normalized_backend in {"s3", "aws", "aws_s3"}:
        return S3StorageAdapter()
    return SupabaseStorageAdapter()


def delete_document_asset(*, storage_backend: str, file_name: str = "", local_source_path: str = ""):
    get_storage_adapter(storage_backend).delete_document(
        file_name=file_name,
        local_source_path=local_source_path,
    )

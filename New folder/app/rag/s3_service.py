import os
import json
import logging
from pathlib import Path
from datetime import datetime
import boto3
from botocore.exceptions import ClientError
from app.config import settings

logger = logging.getLogger(__name__)

class S3Service:
    def __init__(self):
        kwargs = {"region_name": settings.AWS_REGION}
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID
            kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY
        self.s3 = boto3.client("s3", **kwargs)
        self.bucket = settings.S3_BUCKET_NAME

    def download_rfp_docs(self, target_dir: str = None, prefix: str = "temp_docs/") -> list[str]:
        """
        Downloads all PDFs from S3 prefix into target_dir (temp_docs).
        Falls back to reading local files from target_dir if S3 is unavailable or empty.
        """
        # Default to settings.LOCAL_TEMP_DIR if target_dir is not provided
        if target_dir is None:
            target_dir = getattr(settings, "LOCAL_TEMP_DIR", "./data/temp_docs")

        target_path = Path(target_dir).resolve()
        target_path.mkdir(parents=True, exist_ok=True)

        downloaded_files = []

        # 1. Attempt to download from AWS S3 if credentials are provided
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            try:
                paginator = self.s3.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                    for obj in page.get("Contents", []):
                        key = obj["Key"]
                        if key.lower().endswith(".pdf"):
                            filename = os.path.basename(key)
                            if filename:
                                dest_path = str(target_path / filename)
                                self.s3.download_file(self.bucket, key, dest_path)
                                downloaded_files.append(dest_path)
            except ClientError as e:
                logger.warning(f"S3 access failed or bucket not found: {e}. Falling back to local files.")

        # 2. Local Fallback: Scan target_dir (temp_docs) if no files were downloaded from S3
        if not downloaded_files:
            for item in target_path.iterdir():
                if item.is_file() and item.suffix.lower() == ".pdf":
                    downloaded_files.append(str(item))

        print(f"Total PDF files detected for indexing: {len(downloaded_files)} in {target_path}")
        return downloaded_files

    # Alias to maintain compatibility if your code calls sync_from_s3
    def sync_from_s3(self, target_dir: str = None, prefix: str = "rfp-docs/") -> list[str]:
        return self.download_rfp_docs(target_dir=target_dir, prefix=prefix)

    def log_chat_audit(self, session_id: str, query: str, answer: str, citations: list):
        """Asynchronously writes query audit logs to S3 for monitoring."""
        if not (settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY):
            return  # Skip logging to S3 if running purely locally without AWS keys

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        key = f"chat-logs/{session_id}/{timestamp}.json"
        data = {
            "session_id": session_id,
            "timestamp": timestamp,
            "query": query,
            "answer": answer,
            "citations": citations
        }
        try:
            self.s3.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=json.dumps(data),
                ContentType="application/json"
            )
        except Exception as e:
            logger.error(f"Failed to log audit to S3: {e}")
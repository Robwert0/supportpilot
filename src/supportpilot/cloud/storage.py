from pathlib import Path
from typing import TYPE_CHECKING

import boto3

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


def upload_file(source: Path, bucket: str, key: str, client: S3Client | None = None) -> str:
    if client is None:
        client = boto3.client("s3")

    client.upload_file(Filename=str(source), Bucket=bucket, Key=key)
    return f"s3://{bucket}/{key}"


def download_file(bucket: str, key: str, target: Path, client: S3Client | None = None) -> Path:
    if client is None:
        client = boto3.client("s3")

    client.download_file(Bucket=bucket, Key=key, Filename=str(target))
    return target

from pathlib import Path

import boto3
import pytest
from boto3.exceptions import S3UploadFailedError
from moto import mock_aws

from supportpilot.cloud.storage import download_file, upload_file


@mock_aws
def test_upload_then_download_file(tmp_path: Path) -> None:
    client = boto3.client("s3", region_name="eu-central-1")
    client.create_bucket(
        Bucket="test-bucket",
        CreateBucketConfiguration={"LocationConstraint": "eu-central-1"},
    )
    source = tmp_path / "a.json"
    source.write_text('{"ok": true}')

    uri = upload_file(source, "test-bucket", "runs/a.json", client=client)
    target = download_file("test-bucket", "runs/a.json", tmp_path / "b.json", client=client)

    assert uri == "s3://test-bucket/runs/a.json"
    assert target.read_text() == '{"ok": true}'


@mock_aws
def test_upload_to_missing_bucket_raises(tmp_path: Path) -> None:
    s3 = boto3.client("s3", region_name="eu-central-1")
    source = tmp_path / "a.json"
    source.write_text('{"ok": true}')
    with pytest.raises(S3UploadFailedError, match="NoSuchBucket"):
        upload_file(source, "test-bucket", "runs/a.json", client=s3)


"""
s3_sync.py
Uploads alert logs, snapshot frames, and video clips to an S3 bucket
for centralized monitoring/storage.

Usage:
    python deploy/aws/s3_sync.py --bucket my-campus-watch-bucket
"""

import argparse
import os
import boto3
from botocore.exceptions import NoCredentialsError


def upload_directory(local_dir: str, bucket: str, s3_prefix: str, s3_client):
    if not os.path.exists(local_dir):
        print(f"⚠️  Skipping {local_dir} (does not exist)")
        return

    for root, _, files in os.walk(local_dir):
        for file in files:
            local_path = os.path.join(root, file)
            relative_path = os.path.relpath(local_path, local_dir)
            s3_key = f"{s3_prefix}/{relative_path}".replace("\\", "/")

            try:
                s3_client.upload_file(local_path, bucket, s3_key)
                print(f"✅ Uploaded {local_path} -> s3://{bucket}/{s3_key}")
            except NoCredentialsError:
                print("❌ AWS credentials not found. Configure with `aws configure`.")
                return
            except Exception as e:
                print(f"❌ Failed to upload {local_path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Sync Smart Campus Watch outputs to S3")
    parser.add_argument("--bucket", type=str, required=True, help="S3 bucket name")
    parser.add_argument("--prefix", type=str, default="smart-campus-watch", help="S3 key prefix")
    args = parser.parse_args()

    s3 = boto3.client("s3")

    upload_directory("outputs/logs", args.bucket, f"{args.prefix}/logs", s3)
    upload_directory("outputs/alerts", args.bucket, f"{args.prefix}/alerts", s3)
    upload_directory("outputs/clips", args.bucket, f"{args.prefix}/clips", s3)

    print("\n✅ S3 sync complete.")


if __name__ == "__main__":
    main()

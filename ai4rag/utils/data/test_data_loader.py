# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
import json
import logging
import random
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from ai4rag import handler
from ai4rag.core.experiment.benchmark_data import BenchmarkData, BenchmarkDataValueError
from ai4rag.utils.clients.s3 import create_s3_client

_logger = logging.getLogger("test-data-loader")
_logger.addHandler(handler)

BENCHMARK_RECORD_KEYS: frozenset[str] = frozenset({"question", "correct_answers", "correct_answer_document_keys"})
BENCHMARK_SAMPLE_SIZE: int = 25


class TestDataLoaderError(Exception):
    """Raised when test data cannot be loaded or validated."""


@dataclass(frozen=True)
class TestDataResult:
    """Outcome of loading (and optionally sampling) benchmark test data.

    Attributes
    ----------
    data : list[dict]
        Benchmark records, each containing *question*,
        *correct_answers*, and *correct_answer_document_keys*.
    record_count : int
        Number of records in ``data``.
    sampled : bool
        ``True`` if the data was randomly sampled down.
    """

    data: list[dict]
    record_count: int
    sampled: bool


def load_test_data(
    bucket_name: str,
    key: str,
    benchmark_sample_size: int | None = None,
    s3_client: Any | None = None,
    *,
    mode: Literal["document", "custom"] = "document",
) -> TestDataResult:
    """Download benchmark test data from S3 and optionally sample it.

    Parameters
    ----------
    bucket_name : str
        S3-compatible bucket containing the test data file.
    key : str
        Full S3 object key to the JSON test data file.
    benchmark_sample_size : int | None, default=None
        Maximum number of records to keep.  When the dataset exceeds this
        limit a reproducible random sample is drawn (seed 42).  Set to
        ``0`` to keep all records. Defaults to 25 for document benchmarks and
        all records for custom benchmarks.
    s3_client : Any | None, default=None
        Pre-configured ``boto3`` S3 client.  When ``None``, one is created
        via :func:`ai4rag.utils.clients.s3.create_s3_client`.

    mode : {"document", "custom"}
        Custom benchmarks accept optional document keys and discard them.

    Returns
    -------
    TestDataResult
        Loaded (and optionally sampled) benchmark data.

    Raises
    ------
    FileNotFoundError
        If the object does not exist in S3.
    TestDataLoaderError
        If the file is not valid JSON or the records have an unexpected
        structure.
    """
    if not bucket_name:
        raise TypeError("bucket_name must be a non-empty string")

    if s3_client is None:
        s3_client = create_s3_client()

    raw_data = _download_object(s3_client, bucket_name, key)
    benchmark_data = _parse_and_validate(raw_data, mode)

    if benchmark_sample_size is None:
        benchmark_sample_size = 0 if mode == "custom" else BENCHMARK_SAMPLE_SIZE
    sampled = False
    if 0 < benchmark_sample_size < len(benchmark_data):
        original_count = len(benchmark_data)
        rng = random.Random(42)
        benchmark_data = rng.sample(benchmark_data, benchmark_sample_size)
        sampled = True
        _logger.info("Sampled %d records from %d total.", benchmark_sample_size, original_count)
    else:
        _logger.info("No sampling applied; record count: %d.", len(benchmark_data))

    return TestDataResult(data=benchmark_data, record_count=len(benchmark_data), sampled=sampled)


def _download_object(s3_client: Any, bucket_name: str, key: str) -> str:
    """Download an S3 object and return its UTF-8 body."""
    from botocore.exceptions import ClientError, SSLError

    _logger.info("Fetching test data from S3: bucket=%r, key=%r.", bucket_name, key)
    try:
        response = s3_client.get_object(Bucket=bucket_name, Key=key)
    except SSLError as exc:
        raise TestDataLoaderError(
            f"TLS certificate verification failed while fetching {key}: {exc}. If this S3 endpoint "
            "uses a private or self-signed CA, set AWS_CA_BUNDLE to that CA's PEM bundle. ai4rag "
            "does not fall back to unverified TLS."
        ) from exc
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
            raise FileNotFoundError(
                f"Test data object not found in S3. bucket={bucket_name!r}, key={key!r}. "
                "Check that the key points to an existing JSON file."
            ) from exc
        raise TestDataLoaderError(f"Failed to fetch {key}: {exc}") from exc
    except Exception as exc:
        raise TestDataLoaderError(f"Failed to fetch {key}: {exc}") from exc

    return response["Body"].read().decode("utf-8")


def _parse_and_validate(raw: str, mode: str = "document") -> list[dict]:
    """Parse JSON and validate benchmark record structure."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TestDataLoaderError("Test data must be a valid JSON file.") from exc

    if not isinstance(data, list):
        raise TestDataLoaderError("Test data file content must be a list of benchmark records.")

    if mode not in ("custom", "document"):
        raise TestDataLoaderError("Unknown benchmark mode.")
    required = BENCHMARK_RECORD_KEYS - {"correct_answer_document_keys"} if mode == "custom" else BENCHMARK_RECORD_KEYS
    for idx, record in enumerate(data):
        if not isinstance(record, dict):
            raise TestDataLoaderError(f"Expected a dict at index {idx}, got {type(record).__name__}: {record!r}")
        record_keys = set(record.keys())
        if not required <= record_keys <= BENCHMARK_RECORD_KEYS:
            raise TestDataLoaderError(
                f"Incorrect or incomplete keys in test data record at index {idx}. "
                f"Required fields: {sorted(required)}."
            )

    if mode == "custom":
        for record in data:
            record.pop("correct_answer_document_keys", None)
        try:
            BenchmarkData(pd.DataFrame(data), mode="custom")
        except BenchmarkDataValueError:
            raise TestDataLoaderError("Custom benchmark requires nonblank questions and reference answers.") from None
    return data

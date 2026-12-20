import io

import boto3
import pandas as pd
import pytest

from common import FEATURES, MAX_PRICE, TARGET, prepare_data, read_s3_csv


def test_prepare_data_filters_outliers_and_preserves_input(sample_raw_df):
    original = sample_raw_df.copy(deep=True)

    X, y = prepare_data(sample_raw_df)

    pd.testing.assert_frame_equal(sample_raw_df, original)
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == len(sample_raw_df) - 2
    assert (y <= MAX_PRICE).all()


@pytest.mark.parametrize("missing_column", [TARGET, "latitude", "room_type"])
def test_prepare_data_raises_on_missing_column(sample_raw_df, missing_column):
    broken = sample_raw_df.drop(columns=[missing_column])

    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_data(broken)


def test_read_s3_csv_with_mocked_boto3(monkeypatch, sample_raw_df):
    csv_bytes = sample_raw_df.to_csv(index=False).encode("utf-8")
    captured = {}

    class FakeS3Client:
        def get_object(self, Bucket, Key):
            captured["bucket"] = Bucket
            captured["key"] = Key
            return {"Body": io.BytesIO(csv_bytes)}

    def fake_client(service_name, **kwargs):
        captured["service_name"] = service_name
        captured["kwargs"] = kwargs
        return FakeS3Client()

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "data/listings.csv")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://storage.example.local")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setattr(boto3, "client", fake_client)

    loaded = read_s3_csv()

    assert captured["service_name"] == "s3"
    assert captured["bucket"] == "test-bucket"
    assert captured["key"] == "data/listings.csv"
    assert len(loaded) == len(sample_raw_df)
    assert list(loaded.columns) == list(sample_raw_df.columns)


def test_read_s3_csv_raises_when_env_vars_missing(monkeypatch):
    for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]:
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValueError, match="Missing required S3 environment variables"):
        read_s3_csv()


def test_read_s3_csv_raises_on_placeholder_env_var(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "REPLACE_ME")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "data/listings.csv")

    with pytest.raises(ValueError, match="AWS_ACCESS_KEY_ID"):
        read_s3_csv()

import os
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"
MAX_PRICE = 1000.0
MODEL_VERSION = "airbnb-rf-1"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/artifacts/model.pkl"))


def read_s3_csv():
    import boto3
    from botocore.config import Config

    required = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]
    missing = [key for key in required if not os.getenv(key) or os.environ[key] == "REPLACE_ME"]
    if missing:
        raise ValueError("Missing required S3 environment variables: " + ", ".join(missing))
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}),
    )
    response = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as body:
        return pd.read_csv(body)


def prepare_data(df):
    required_columns = [TARGET] + FEATURES
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    filtered = df[df[TARGET] <= MAX_PRICE]
    X = filtered[FEATURES].copy()
    y = filtered[TARGET].copy()
    return X, y


def build_pipeline(n_estimators=100, max_depth=15, random_state=42):
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return Pipeline(
        [
            (
                "prepare",
                ColumnTransformer(
                    [
                        ("numbers", numeric_pipeline, NUMERIC_FEATURES),
                        ("category", categorical_pipeline, CATEGORICAL_FEATURES),
                    ],
                    remainder="drop",
                ),
            ),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def to_frame(rows):
    return pd.DataFrame(rows, columns=FEATURES)

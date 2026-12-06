import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from common import build_pipeline, prepare_data, read_s3_csv

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


def main():
    if load_dotenv is not None:
        load_dotenv()

    parser = argparse.ArgumentParser(description="Train Airbnb price prediction model")
    parser.add_argument("--input", help="Optional local CSV file path instead of S3")
    parser.add_argument("--output-dir", default="/artifacts")
    args = parser.parse_args()

    data = pd.read_csv(args.input) if args.input else read_s3_csv()
    X, y = prepare_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_file = output / "model.pkl"
    with model_file.open("wb") as file:
        pickle.dump(pipeline, file)

    report = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    print(f"Saved model: {model_file}")


if __name__ == "__main__":
    main()

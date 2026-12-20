import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from common import build_pipeline, prepare_data


@pytest.fixture
def sample_raw_df():
    neighbourhoods = ["Center", "North", "South", "East"]
    property_types = ["Entire rental unit", "Private room in home", "Entire condo"]
    room_types = ["Entire home/apt", "Private room", "Shared room"]

    rows = []
    for index in range(24):
        accommodates = (index % 5) + 1
        bathrooms = float((index % 3) + 1)
        bedrooms = float((index % 3) + 1)
        beds = float((index % 4) + 1)
        minimum_nights = float((index % 5) + 1)
        price = 75.0 + accommodates * 28.5 + (index % 4) * 15.0

        if index == 2:
            bathrooms = np.nan
        if index == 5:
            bedrooms = np.nan
        if index == 9:
            beds = np.nan
        if index == 13:
            minimum_nights = np.nan
        if index == 22:
            price = 1500.0
        if index == 23:
            price = 2500.0

        rows.append(
            {
                "listing_id": 1000 + index,
                "snapshot_date": "2025-01-15",
                "latitude": 52.35 + index * 0.002,
                "longitude": 4.85 + index * 0.003,
                "accommodates": accommodates,
                "bathrooms": bathrooms,
                "bedrooms": bedrooms,
                "beds": beds,
                "minimum_nights": minimum_nights,
                "neighbourhood_cleansed": neighbourhoods[index % len(neighbourhoods)],
                "property_type": property_types[index % len(property_types)],
                "room_type": room_types[index % len(room_types)],
                "price": price,
            }
        )

    return pd.DataFrame(rows)


@pytest.fixture
def prepared_split(sample_raw_df):
    X, y = prepare_data(sample_raw_df)
    return train_test_split(X, y, test_size=0.25, random_state=42)


@pytest.fixture
def trained_pipeline(prepared_split):
    X_train, _, y_train, _ = prepared_split
    pipeline = build_pipeline(n_estimators=10, max_depth=5, random_state=42)
    pipeline.fit(X_train, y_train)
    return pipeline


@pytest.fixture
def saved_model_path(tmp_path, trained_pipeline):
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(trained_pipeline, file)
    return model_path

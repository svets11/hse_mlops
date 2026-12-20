import pickle

import numpy as np
import pandas as pd

from common import FEATURES, to_frame


def test_pipeline_preprocessor_handles_nans_and_unseen_categories(trained_pipeline, prepared_split):
    _, X_test, _, _ = prepared_split
    probe = X_test.iloc[:2].copy()
    probe.iloc[0, probe.columns.get_loc("bathrooms")] = np.nan
    probe.iloc[0, probe.columns.get_loc("bedrooms")] = np.nan
    probe.iloc[1, probe.columns.get_loc("neighbourhood_cleansed")] = "Unseen District"
    probe.iloc[1, probe.columns.get_loc("property_type")] = "Floating houseboat"

    transformed = trained_pipeline.named_steps["prepare"].transform(probe)
    matrix = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)

    assert matrix.shape[0] == 2
    assert matrix.shape[1] > 0
    assert np.all(np.isfinite(matrix))
    assert not np.isnan(matrix).any()


def test_trained_pipeline_predict_outputs_finite_positive_values(trained_pipeline, prepared_split):
    _, X_test, _, _ = prepared_split

    predictions = trained_pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions > 0)

    unseen_row = pd.DataFrame(
        [
            {
                "latitude": 52.37,
                "longitude": 4.89,
                "accommodates": 2,
                "bathrooms": np.nan,
                "bedrooms": np.nan,
                "beds": 1.0,
                "minimum_nights": np.nan,
                "neighbourhood_cleansed": "Unknown Area",
                "property_type": "Unknown Type",
                "room_type": "Entire home/apt",
            }
        ],
        columns=FEATURES,
    )
    unseen_prediction = trained_pipeline.predict(unseen_row)
    assert len(unseen_prediction) == 1
    assert np.isfinite(unseen_prediction[0])
    assert unseen_prediction[0] > 0


def test_pipeline_pickle_roundtrip_matches_predictions(tmp_path, trained_pipeline, prepared_split):
    _, X_test, _, _ = prepared_split
    expected = trained_pipeline.predict(X_test)

    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as file:
        pickle.dump(trained_pipeline, file)

    with model_file.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_allclose(restored.predict(X_test), expected, rtol=0, atol=1e-12)


def test_to_frame_preserves_feature_order():
    shuffled_row = {
        "room_type": "Entire home/apt",
        "price": 120.0,
        "longitude": 4.9,
        "latitude": 52.37,
        "beds": 2.0,
        "bedrooms": 1.0,
        "bathrooms": 1.0,
        "accommodates": 3,
        "minimum_nights": 2.0,
        "property_type": "Entire condo",
        "neighbourhood_cleansed": "Center",
    }

    frame = to_frame([shuffled_row])

    assert list(frame.columns) == FEATURES
    assert len(frame) == 1

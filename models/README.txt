This folder is empty on purpose.

On the first run of shelvr, the app will automatically download the 
required ML model files (.joblib) from the official Kaggle dataset.

If you are offline, you can manually download the following files from:
https://www.kaggle.com/datasets/ethioel/shelvr-ensemble-model

- shelvr_stacker.joblib
- shelvr_scaler.joblib
- shelvr_kmeans.joblib
- shelvr_label_encoder.joblib
- selected_feature_indices.npy

Place them directly inside this "models" folder.

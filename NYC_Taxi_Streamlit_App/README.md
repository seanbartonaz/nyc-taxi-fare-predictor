# NYC Yellow Taxi Fare Predictor

## Deploy on Streamlit Community Cloud
1. Extract this ZIP. Create a new GitHub repository at https://github.com/new (for example `nyc-taxi-fare-predictor`).
2. Upload the contents of this folder to the repository root: app.py, predictor.py, requirements.txt, taxi_model.ubj, README.md, and optionally .streamlit/config.toml. Commit the files. If the browser skips hidden folders, create `.streamlit/config.toml` using GitHub's Add file > Create new file.
3. For full zone names, download https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv and upload it as `taxi_zone_lookup.csv`. The app also attempts to retrieve this automatically and falls back to numeric IDs if unavailable.
4. Go to https://share.streamlit.io/ and sign in with GitHub. Choose Create app / Deploy a public app from GitHub. Select the repository, branch (usually main), and main file path `app.py`. Choose Python 3.12 in advanced settings if available. Deploy.
5. Open the generated streamlit.app URL and add it to slide 12. No secrets or API keys are needed.

## Local test (VS Code terminal)
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Model notes
The supplied joblib was loaded and exported to XGBoost's native UBJ format without retraining. It expects six features, including month, and categorical zone IDs with int16 category values. Monday=0, Sunday=6; weekend is derived automatically. The app uses the model's saved best iteration. The presentation's expanded May/December metrics are shown as reported, not independently validated against the original test dataset. Demo predictions may differ from the five-feature model shown on slide 12. The full TLC lookup could not be fetched in the creation environment; download it before deployment for reliable full names. No live rideshare API is used.

# econ3916-final-project

# Predicting Used-Car Auction Prices

This ECON 3916 project predicts the final auction price of a used car from
information available to a dealer before bidding. It uses historical sales
from 2014–2015.

- [Live Streamlit dashboard](https://econ3916-final-project-jfcxkurdfcm2qubcnvm79h.streamlit.app/)
- [Three-minute project video](https://drive.google.com/file/d/1cgdfisg91HMUDfi_-Yi1Cw-dxp3Q2E4I/view?usp=sharing)
- [Kaggle Vehicle Sales Data](https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data)

## Reproduce the model comparison

Open `ECON_3916_Milestone_3_Final.ipynb` in Google Colab and run the modeling
cells from top to bottom. The notebook downloads the source data and reports
test MAE for Ridge and gradient boosting on the June–July 2015 holdout.
The exploratory analysis is in `ECON_3916_Final_Project.ipynb`.

## Run the dashboard locally

Use Python 3.12. From the repository root, run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The app loads `auction_model.joblib` and `dashboard_metrics.json`. Change the
mileage to see the estimate and historical prediction interval update.
Validate the model on recent comparable sales before using it for current bids.

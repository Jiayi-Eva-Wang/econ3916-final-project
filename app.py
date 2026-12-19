from pathlib import Path
import json
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(root / "auction_model.joblib")
    metrics = json.loads((root / "dashboard_metrics.json").read_text())
    return model, metrics

st.title("Used-Car Auction Prices")
st.caption("Historical estimates from U.S. auction sales in 2014–2015")
model, metrics = load_artifacts()
left, right = st.columns(2)
with left:
    make = st.selectbox("Make", sorted(metrics["options"]))
    vehicle = st.selectbox("Model", sorted(metrics["options"][make]))
    state = st.selectbox("Auction state", metrics["states"])
with right:
    age = st.number_input("Vehicle age at sale", -1, 33, 5)
    mileage = st.slider("Odometer (miles)", 0, 250_000, 75_000, step=1_000)
    has_condition = st.checkbox("Use recorded auction condition")
    score = st.number_input("Condition on the original data scale", 1, 49, 35,
                            disabled=not has_condition)

grid = np.unique(np.r_[np.linspace(0, 250_000, 51), mileage])
inputs = pd.DataFrame({
    "age": age, "mileage": grid, "condition": score if has_condition else np.nan,
    "make": make, "model": vehicle, "state": state,
})
with threadpool_limits(limits=2):
    estimate = model.predict(inputs)

lo, hi = metrics["offsets"]
curve = pd.DataFrame({
    "Mileage": grid, "Estimate": estimate,
    "Lower": np.maximum(0, estimate + lo), "Upper": np.maximum(0, estimate + hi),
})
selected = curve.loc[curve.Mileage.eq(mileage)].iloc[0]
a, b = st.columns(2)
a.metric("Estimated sale price", f"\${selected.Estimate:,.0f}")
b.metric("90% historical prediction interval",
         f"\${selected.Lower:,.0f} – \${selected.Upper:,.0f}")
base = alt.Chart(curve).encode(x=alt.X("Mileage:Q", title="Odometer (miles)"))
band = base.mark_area(color="#73c0ba", opacity=.4).encode(
    y=alt.Y("Lower:Q", title="Sale price (USD)"), y2="Upper:Q"
)
line = base.mark_line(color="#166864").encode(y="Estimate:Q")
point = alt.Chart(pd.DataFrame([selected])).mark_circle(size=90).encode(
    x="Mileage:Q", y="Estimate:Q"
)
st.altair_chart((band + line + point).properties(height=320), width="stretch")
st.caption(f"Observed coverage: {metrics['coverage']:.1%} on {metrics['n_test']:,} June–July 2015 sales.")
st.info("Use Manheim MMR first when available. Validate the model on recent comparable auctions before using it for current bids.")

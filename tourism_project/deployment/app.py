"""
app.py - Streamlit front end for the Wellness Tourism Package purchase predictor.

Loads the model that the GitHub Actions pipeline trained and committed into
tourism_project/deployment/, collects one customer's details, assembles them into a
single-row DataFrame with exactly the training column names, and returns a
purchase probability plus a call / no-call recommendation.
"""
import os
import joblib
import pandas as pd
import streamlit as st

# ---- Page set-up ----
st.set_page_config(page_title="Visit with Us - Wellness Package Predictor", layout="centered")


# ---- Load the pipeline-committed model ----
# cache_resource loads the model once per server process instead of on every widget click.
# The path is relative to this file, so it works no matter where Streamlit is launched from.
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
    return joblib.load(model_path)


model = load_model()

# Must match CLASSIFICATION_THRESHOLD in train.py - a different value here would make the
# app disagree with the metrics logged in MLflow.
CLASSIFICATION_THRESHOLD = 0.45

st.title("Wellness Tourism Package - Purchase Predictor")
st.write(
    "Internal tool for the **Visit with Us** sales team. Enter a customer's profile and "
    "pitch details to estimate how likely they are to buy the new Wellness Tourism Package."
)

# ---- Collect inputs (grouped the same way as the data dictionary) ----
st.subheader("Customer details")
col1, col2 = st.columns(2)
with col1:
    Age = st.number_input("Age", min_value=18, max_value=100, value=36)
    Gender = st.selectbox("Gender", ["Male", "Female"])
    MaritalStatus = st.selectbox("Marital status", ["Married", "Single", "Divorced"])
    Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    MonthlyIncome = st.number_input("Monthly income", min_value=0.0, value=22000.0, step=500.0)
    CityTier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
with col2:
    NumberOfPersonVisiting = st.number_input("People on the trip", min_value=1, max_value=10, value=3)
    NumberOfChildrenVisiting = st.number_input("Children under 5 on the trip", min_value=0, max_value=5, value=1)
    PreferredPropertyStar = st.selectbox("Preferred hotel star rating", [3, 4, 5])
    NumberOfTrips = st.number_input("Average trips per year", min_value=0, max_value=30, value=3)
    Passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
    OwnCar = st.selectbox("Owns a car?", ["Yes", "No"])

st.subheader("Interaction details")
col3, col4 = st.columns(2)
with col3:
    TypeofContact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    ProductPitched = st.selectbox("Product pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    DurationOfPitch = st.number_input("Pitch duration (minutes)", min_value=0, max_value=180, value=14)
with col4:
    NumberOfFollowups = st.number_input("Number of follow-ups", min_value=0, max_value=10, value=4)
    PitchSatisfactionScore = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)

# ---- Assemble inputs into a DataFrame with the exact training schema ----
# Binary Yes/No answers are mapped back to the 0/1 encoding used in the dataset.
input_data = pd.DataFrame([{
    "Age": Age,
    "TypeofContact": TypeofContact,
    "CityTier": CityTier,
    "DurationOfPitch": DurationOfPitch,
    "Occupation": Occupation,
    "Gender": Gender,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfFollowups": NumberOfFollowups,
    "ProductPitched": ProductPitched,
    "PreferredPropertyStar": PreferredPropertyStar,
    "MaritalStatus": MaritalStatus,
    "NumberOfTrips": NumberOfTrips,
    "Passport": 1 if Passport == "Yes" else 0,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "OwnCar": 1 if OwnCar == "Yes" else 0,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "Designation": Designation,
    "MonthlyIncome": MonthlyIncome,
}])

with st.expander("Review the inputs sent to the model"):
    # Cast to str for display only: a transposed row mixes text and numbers in one column
    st.dataframe(input_data.T.astype(str).rename(columns={0: "value"}))

# ---- Predict ----
if st.button("Predict purchase likelihood"):
    proba = float(model.predict_proba(input_data)[0, 1])
    will_buy = proba >= CLASSIFICATION_THRESHOLD
    st.metric("Purchase probability", f"{proba:.1%}")
    if will_buy:
        st.success("Likely to purchase - prioritise this customer for the Wellness Package campaign.")
    else:
        st.info("Unlikely to purchase - deprioritise for this campaign.")
    st.caption(f"Decision threshold: {CLASSIFICATION_THRESHOLD:.2f} (set to favour recall of likely buyers).")

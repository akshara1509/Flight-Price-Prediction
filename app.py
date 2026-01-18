import streamlit as st #frontend
import pandas as pd    #data manipulation
from sklearn.ensemble import RandomForestRegressor #machine learning model used for price prediction

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Flight Price Prediction", layout="centered")
st.title("✈️ Flight Price Prediction")

# ================= LOAD DATA =================
@st.cache_data  #improves performance by caching the dataset
def load_data():
    return pd.read_csv("flight_dataset.csv")

df = load_data() #holds the flight data

# ================= TRAIN MODEL =================
@st.cache_resource
def train_model(data):
    data = pd.get_dummies(data, drop_first=True)
    X = data.drop("Price", axis=1)  #feature selection
    y = data["Price"]
    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)
    return model, X.columns

model, model_columns = train_model(df)

# ================= USER INPUTS =================
st.subheader("Predict Flight Price")

airline = st.selectbox("Airline", sorted(df["Airline"].unique()))
source = st.selectbox("Source", sorted(df["Source"].unique()))
destination = st.selectbox("Destination", sorted(df["Destination"].unique()))

total_stops = st.selectbox("Total Stops", sorted(df["Total_Stops"].unique()))
duration = st.number_input("Duration (minutes)", min_value=30, max_value=2000, value=120)

# ================= PREPARE INPUT =================
input_dict = {
    "Total_Stops": total_stops,
    "Duration": duration
}

# One-hot encoding
for col in model_columns:
    input_dict[col] = 0

input_dict[f"Airline_{airline}"] = 1
input_dict[f"Source_{source}"] = 1
input_dict[f"Destination_{destination}"] = 1

input_df = pd.DataFrame([input_dict])[model_columns]

# ================= PREDICTION =================
if st.button("Predict Price"):   #prediction logic
    price = model.predict(input_df)[0]
    st.success(f"💰 Estimated Flight Price: ₹ {int(price)}")

# ================= INSIGHTS =================
st.markdown("### 📌 Key Insights")
st.markdown("""
- Airline choice strongly affects ticket price  
- More stops usually reduce cost  
- Duration and route matter a lot  
- Tree-based models perform well for this problem  
""")

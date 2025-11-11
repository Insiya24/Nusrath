import streamlit as st
import pandas as pd
import joblib
import folium
from streamlit_folium import st_folium
from folium.plugins import MarkerCluster
import requests

# ------------------------------
# PAGE CONFIG & STYLE
# ------------------------------
st.set_page_config(page_title="Falcon Real Estate Visualizer", page_icon="falcon-icon.jpeg", layout="wide")

st.markdown("""
    <style>
    * { font-family: 'Garamond', serif !important; }
    .footer {
        text-align: center;
        padding: 10px 0;
        color: #777;
        font-size: 15px;
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------
# HEADER
# ------------------------------
col1, col2 = st.columns([2, 8])
with col1:
    st.logo("falcon-logo.jpeg", size="large")

with col2:
    st.markdown(
        """
        <h1 style='margin-top: 25px;'>Real Estate Price Prediction & Nearby Amenities</h1>
        """,
        unsafe_allow_html=True
    )

st.markdown("---")

# ------------------------------
# CONFIG
# ------------------------------
MODEL_PATH = "Makaan_RF_Model.joblib"
DATA_PATH = "Makaan_cleaned_final.csv"
CITY_COL = "City_name"
LAT_COL = "Latitude"
LON_COL = "Longitude"
PRICE_COL = "Price"

# ------------------------------
# LOAD DATA & MODEL
# ------------------------------
try:
    data = pd.read_csv(DATA_PATH, encoding='windows-1252', low_memory=False)
except Exception as e:
    st.error(f"❌ Failed to load data: {e}")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    st.success("✅ Model loaded successfully")
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# ------------------------------
# STATE → CITY → LOCALITY MAPPING
# ------------------------------
state_city_map = {
    "Gujarat": ["Ahmedabad"],
    "Karnataka": ["Bangalore"],
    "Tamil Nadu": ["Chennai"],
    "Delhi NCR": ["Delhi"],
    "Telangana": ["Hyderabad"],
    "West Bengal": ["Kolkata"],
    "Uttar Pradesh": ["Lucknow"],
    "Maharashtra": ["Mumbai"]
}

# --- State selection ---
state = st.selectbox("Select State", list(state_city_map.keys()))
cities = state_city_map[state]
city = st.selectbox("Select City", cities)

# --- Filter by selected city ---
city_data = data[data[CITY_COL] == city].reset_index(drop=True)

# --- Locality selection ---
if "Locality_Name" in city_data.columns:
    localities = sorted(city_data["Locality_Name"].dropna().unique())
    locality = st.selectbox("Select Locality", localities)
    selected_data = city_data[city_data["Locality_Name"] == locality].reset_index(drop=True)
else:
    st.warning("⚠️ No 'Locality_Name' column found in data.")
    selected_data = city_data.copy()

# ------------------------------
# PROPERTY DETAILS (CUSTOMER-FRIENDLY)
# ------------------------------
st.markdown("### 🏘️ Property Details")

display_cols = {
    "City_name": "City",
    "Locality_Name": "Locality",
    "Property_type": "Property Type",
    "Property_status": "Property Status",
    "No_of_BHK": "No. of BHK",
    "Size": "Size (sqft)",
    "Price": "Listed Price (₹)",
    "Price_per_unit_area": "Price per Sqft (₹)",
    "is_ready_to_move": "Ready to Move",
    "is_furnished": "Furnished",
    "Builder_name": "Builder Name",
    "Posted_On": "Posted On"
}

if not selected_data.empty:
    clean_df = selected_data[list(display_cols.keys())].rename(columns=display_cols)
    st.dataframe(clean_df.head(10), use_container_width=True)
else:
    st.warning("No properties found for the selected locality.")

# ------------------------------
# PREDICTION SECTION
# ------------------------------
st.markdown("### 💰 Predicted Price")

try:
    sample_row = selected_data.iloc[[0]].copy()
    pred_price = model.predict(sample_row.drop(columns=[PRICE_COL], errors="ignore"))[0]
    formatted_price = f"₹ {pred_price:,.2f}"

    st.markdown(
        f"<h3 style='color:#1f3c88; text-align:center;'>Predicted Property Price: {formatted_price}</h3>",
        unsafe_allow_html=True
    )
except Exception as e:
    st.error(f"Prediction failed: {e}")

# ------------------------------
# AMENITY FETCH FUNCTION
# ------------------------------
def fetch_amenities(lat, lon, radius=800):
    overpass_url = "http://overpass-api.de/api/interpreter"
    query = f"""
    [out:json];
    (
      node(around:{radius},{lat},{lon})[amenity];
    );
    out;
    """
    try:
        response = requests.get(overpass_url, params={"data": query}, timeout=60)
        data = response.json()
        return data.get("elements", [])
    except Exception as e:
        st.warning(f"⚠️ Overpass API request failed: {e}")
        return []

# ------------------------------
# MAP VISUALIZATION (CENTERED)
# ------------------------------
st.markdown("### 🌍 Amenities Around Selected Property")

if LAT_COL in selected_data.columns and LON_COL in selected_data.columns:
    lat, lon = float(selected_data[LAT_COL].iloc[0]), float(selected_data[LON_COL].iloc[0])
    amenities = fetch_amenities(lat, lon)

    # Centered map
    st.markdown("<div style='display:flex; justify-content:center;'>", unsafe_allow_html=True)
    m = folium.Map(location=[lat, lon], zoom_start=14)
    folium.Marker([lat, lon], popup="Selected Property", icon=folium.Icon(color="red")).add_to(m)

    marker_cluster = MarkerCluster().add_to(m)
    for a in amenities:
        if "lat" in a and "lon" in a and "tags" in a:
            name = a["tags"].get("name", "Unnamed")
            amenity_type = a["tags"].get("amenity", "Amenity")
            popup = f"{amenity_type.title()}: {name}"
            folium.Marker(
                [a["lat"], a["lon"]],
                popup=popup,
                icon=folium.Icon(color="blue", icon="info-sign")
            ).add_to(marker_cluster)

    st_folium(m, width=750, height=500)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f"🧭 Found **{len(amenities)}** amenities nearby.")

    # ------------------------------
    # AMENITIES LIST (Scrollable)
    # ------------------------------
    if len(amenities) > 0:
        amenity_data = []
        for a in amenities:
            if "tags" in a:
                name = a["tags"].get("name", "Unnamed")
                amenity_type = a["tags"].get("amenity", "General")
                amenity_data.append([amenity_type.title(), name])

        amenity_df = pd.DataFrame(amenity_data, columns=["Amenity Type", "Name"])
        st.markdown("#### 🏙️ Nearby Amenities List")
        st.dataframe(amenity_df, use_container_width=True)
else:
    st.warning(f"Missing latitude/longitude columns: please verify column names.")

# ------------------------------
# FOOTER
# ------------------------------
st.markdown("""
    <div class='footer'>
        © Falcon Informatics 2025 | Powered by Streamlit & Folium
    </div>
""", unsafe_allow_html=True)

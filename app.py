import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🚀 Food Delivery Analytics",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: #0f1117; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d2e 0%, #16182a 100%);
        border-right: 1px solid #2d2f45;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e2138 0%, #252844 100%);
        border: 1px solid #3d4065;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4);
    }
    [data-testid="metric-container"] label {
        color: #8b8fa8 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #e8eaf6 !important;
        font-size: 1.9rem !important;
        font-weight: 700 !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricDelta"] {
        font-size: 0.82rem !important;
    }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #6c63ff 0%, #48cae4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #1a1d2e;
        border-radius: 12px;
        padding: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #8b8fa8;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6c63ff, #48cae4) !important;
        color: white !important;
    }

    /* Divider */
    hr { border-color: #2d2f45; }

    /* Prediction card */
    .pred-card {
        background: linear-gradient(135deg, #1e2138, #252844);
        border: 1px solid #3d4065;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(108,99,255,0.15);
    }
    .pred-value {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6c63ff 0%, #48cae4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
    }
    .pred-label {
        color: #8b8fa8;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-top: 6px;
    }

    /* Info box */
    .info-box {
        background: #1a1d2e;
        border-left: 3px solid #6c63ff;
        border-radius: 0 10px 10px 0;
        padding: 12px 16px;
        margin: 8px 0;
        color: #c5c7d8;
        font-size: 0.85rem;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #1a1d2e; }
    ::-webkit-scrollbar-thumb { background: #3d4065; border-radius: 3px; }

    /* Plotly charts background override */
    .js-plotly-plot { border-radius: 14px; overflow: hidden; }

    /* Slider */
    .stSlider [data-baseweb="slider"] { padding: 0; }
</style>
""", unsafe_allow_html=True)

# ─── PLOTLY THEME ────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(26,29,46,0.8)",
    font=dict(family="Inter", color="#c5c7d8", size=12),
    margin=dict(l=20, r=20, t=40, b=20),
    xaxis=dict(gridcolor="#2d2f45", zerolinecolor="#2d2f45"),
    yaxis=dict(gridcolor="#2d2f45", zerolinecolor="#2d2f45"),
    hoverlabel=dict(bgcolor="#252844", bordercolor="#3d4065", font_family="Inter"),
    colorway=["#6c63ff","#48cae4","#f72585","#4cc9f0","#7bdff2","#b2ff9e","#ffca3a"],
)
GRAD_COLORS = px.colors.sequential.Plasma

# ─── LOAD DATA ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Food_Delivery_Times.csv")
    return df

@st.cache_resource
def load_model():
    try:
        with open("Linear.pkl", "rb") as f:
            return pickle.load(f)
    except:
        return None

@st.cache_data
def prepare_model_data(df):
    df2 = df.dropna().copy()
    cat_cols = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df2[c] = le.fit_transform(df2[c])
        encoders[c] = le
    features = ["Distance_km","Weather","Traffic_Level","Time_of_Day",
                "Vehicle_Type","Preparation_Time_min","Courier_Experience_yrs"]
    X = df2[features]
    y = df2["Delivery_Time_min"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
    }
    return model, encoders, X_test, y_test, y_pred, metrics, features

df = load_data()
model_pkl = load_model()
model_lr, encoders, X_test, y_test, y_pred, metrics, feature_cols = prepare_model_data(df)

# ─── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍕 DeliveryIQ")
    st.markdown("<div class='info-box'>Food delivery analytics & prediction dashboard</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🔧 Filters")

    weather_opts = ["All"] + sorted(df["Weather"].dropna().unique().tolist())
    sel_weather = st.selectbox("🌤 Weather", weather_opts)

    traffic_opts = ["All"] + sorted(df["Traffic_Level"].dropna().unique().tolist())
    sel_traffic = st.selectbox("🚦 Traffic Level", traffic_opts)

    vehicle_opts = ["All"] + sorted(df["Vehicle_Type"].dropna().unique().tolist())
    sel_vehicle = st.selectbox("🛵 Vehicle Type", vehicle_opts)

    time_opts = ["All"] + sorted(df["Time_of_Day"].dropna().unique().tolist())
    sel_time = st.selectbox("🕐 Time of Day", time_opts)

    dist_min, dist_max = float(df["Distance_km"].min()), float(df["Distance_km"].max())
    sel_dist = st.slider("📍 Distance (km)", dist_min, dist_max, (dist_min, dist_max), step=0.5)

    st.markdown("---")
    st.markdown(f"<div class='info-box'>📦 Dataset: <b>{len(df):,}</b> orders<br>📐 Features: <b>{df.shape[1]-1}</b></div>", unsafe_allow_html=True)

# ─── APPLY FILTERS ──────────────────────────────────────────────────────────────
dff = df.copy()
if sel_weather != "All":    dff = dff[dff["Weather"] == sel_weather]
if sel_traffic != "All":    dff = dff[dff["Traffic_Level"] == sel_traffic]
if sel_vehicle != "All":    dff = dff[dff["Vehicle_Type"] == sel_vehicle]
if sel_time    != "All":    dff = dff[dff["Time_of_Day"] == sel_time]
dff = dff[(dff["Distance_km"] >= sel_dist[0]) & (dff["Distance_km"] <= sel_dist[1])]

# ─── HEADER ─────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='background:linear-gradient(90deg,#6c63ff,#48cae4);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:2.2rem;font-weight:800;margin-bottom:0'>🚀 Food Delivery Intelligence</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#8b8fa8;margin-top:4px;font-size:0.9rem'>Real-time analytics • ML predictions • Operational insights</p>", unsafe_allow_html=True)
st.markdown("---")

# ─── KPI CARDS ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
avg_time = dff["Delivery_Time_min"].mean()
all_avg  = df["Delivery_Time_min"].mean()
k1.metric("⏱ Avg Delivery", f"{avg_time:.1f} min", f"{avg_time - all_avg:+.1f} vs all")
k2.metric("📦 Orders",       f"{len(dff):,}",       f"{len(dff)/len(df)*100:.1f}% of total")
k3.metric("📍 Avg Distance", f"{dff['Distance_km'].mean():.1f} km")
k4.metric("🏆 Model R²",     f"{metrics['r2']:.3f}")
k5.metric("📉 MAE",          f"{metrics['mae']:.1f} min")

st.markdown("<br>", unsafe_allow_html=True)

# ─── TABS ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Deep Dive", "🤖 ML Model", "🎯 Predictor"])

# ══════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ══════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='section-header'>Delivery Time Distribution</div>", unsafe_allow_html=True)
        fig = px.histogram(dff, x="Delivery_Time_min", nbins=40,
                           color_discrete_sequence=["#6c63ff"],
                           labels={"Delivery_Time_min": "Delivery Time (min)"})
        fig.update_layout(**PLOTLY_LAYOUT, title="")
        fig.update_traces(marker_line_width=0, opacity=0.85)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("<div class='section-header'>Orders by Vehicle Type</div>", unsafe_allow_html=True)
        vc = dff["Vehicle_Type"].value_counts().reset_index()
        fig = px.pie(vc, names="Vehicle_Type", values="count",
                     color_discrete_sequence=["#6c63ff","#48cae4","#f72585"],
                     hole=0.55)
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=True,
                          legend=dict(orientation="h", y=-0.1))
        fig.update_traces(textinfo="percent+label", textfont_size=12)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("<div class='section-header'>Avg Delivery Time by Weather</div>", unsafe_allow_html=True)
        wt = dff.groupby("Weather")["Delivery_Time_min"].mean().sort_values(ascending=True).reset_index()
        fig = px.bar(wt, x="Delivery_Time_min", y="Weather", orientation="h",
                     color="Delivery_Time_min", color_continuous_scale="Viridis",
                     labels={"Delivery_Time_min": "Avg Time (min)"})
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.markdown("<div class='section-header'>Traffic vs Avg Delivery Time</div>", unsafe_allow_html=True)
        traf_order = ["Low","Medium","High"]
        traf = dff[dff["Traffic_Level"].isin(traf_order)].groupby("Traffic_Level")["Delivery_Time_min"].mean().reindex(traf_order).reset_index()
        fig = px.bar(traf, x="Traffic_Level", y="Delivery_Time_min",
                     color="Traffic_Level",
                     color_discrete_map={"Low":"#48cae4","Medium":"#ffca3a","High":"#f72585"},
                     labels={"Delivery_Time_min":"Avg Time (min)","Traffic_Level":"Traffic"})
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════
# TAB 2 – DEEP DIVE
# ══════════════════════════════════════════════════════
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='section-header'>Distance vs Delivery Time</div>", unsafe_allow_html=True)
        samp = dff.sample(min(600,len(dff))).dropna(subset=["Distance_km","Delivery_Time_min"])
        fig = px.scatter(samp, x="Distance_km", y="Delivery_Time_min",
                         color="Traffic_Level", size="Preparation_Time_min",
                         color_discrete_sequence=["#48cae4","#ffca3a","#f72585"],
                         opacity=0.7,
                         labels={"Distance_km":"Distance (km)","Delivery_Time_min":"Time (min)"})
        z = np.polyfit(samp["Distance_km"], samp["Delivery_Time_min"], 1)
        x_line = np.linspace(samp["Distance_km"].min(), samp["Distance_km"].max(), 100)
        fig.add_trace(go.Scatter(x=x_line, y=np.polyval(z, x_line),
                                 mode="lines", name="Trend",
                                 line=dict(color="#ffffff", width=1.5, dash="dash")))
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("<div class='section-header'>Courier Experience vs Time</div>", unsafe_allow_html=True)
        exp = dff.dropna(subset=["Courier_Experience_yrs"])
        samp2 = exp.sample(min(600,len(exp)))
        fig = px.scatter(samp2, x="Courier_Experience_yrs", y="Delivery_Time_min",
                         color="Vehicle_Type",
                         color_discrete_sequence=["#6c63ff","#48cae4","#f72585"],
                         opacity=0.7,
                         labels={"Courier_Experience_yrs":"Experience (yrs)","Delivery_Time_min":"Time (min)"})
        z2 = np.polyfit(samp2["Courier_Experience_yrs"], samp2["Delivery_Time_min"], 1)
        x2 = np.linspace(samp2["Courier_Experience_yrs"].min(), samp2["Courier_Experience_yrs"].max(), 100)
        fig.add_trace(go.Scatter(x=x2, y=np.polyval(z2, x2),
                                 mode="lines", name="Trend",
                                 line=dict(color="#ffffff", width=1.5, dash="dash")))
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("<div class='section-header'>Delivery Time by Time of Day</div>", unsafe_allow_html=True)
        tod_order = ["Morning","Afternoon","Evening","Night"]
        tod = dff[dff["Time_of_Day"].isin(tod_order)].copy()
        fig = px.box(tod, x="Time_of_Day", y="Delivery_Time_min",
                     color="Time_of_Day", category_orders={"Time_of_Day": tod_order},
                     color_discrete_sequence=["#6c63ff","#48cae4","#f72585","#ffca3a"],
                     labels={"Delivery_Time_min":"Delivery Time (min)","Time_of_Day":""})
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.markdown("<div class='section-header'>Heatmap: Weather × Traffic</div>", unsafe_allow_html=True)
        hm = dff.groupby(["Weather","Traffic_Level"])["Delivery_Time_min"].mean().reset_index()
        hm_pivot = hm.pivot(index="Weather", columns="Traffic_Level", values="Delivery_Time_min")
        fig = px.imshow(hm_pivot, text_auto=".1f", color_continuous_scale="Plasma",
                        labels=dict(color="Avg Min"))
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Correlation Matrix</div>", unsafe_allow_html=True)
    num_cols = ["Distance_km","Preparation_Time_min","Courier_Experience_yrs","Delivery_Time_min"]
    corr = dff[num_cols].dropna().corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto",
                    labels=dict(color="Correlation"))
    fig.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════
# TAB 3 – ML MODEL
# ══════════════════════════════════════════════════════
with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score",  f"{metrics['r2']:.4f}",  "Variance explained")
    c2.metric("MAE",       f"{metrics['mae']:.2f} min", "Mean Absolute Error")
    c3.metric("RMSE",      f"{metrics['rmse']:.2f} min", "Root Mean Sq Error")

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Actual vs Predicted</div>", unsafe_allow_html=True)
        ap_df = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
        fig = px.scatter(ap_df, x="Actual", y="Predicted",
                         opacity=0.55, color_discrete_sequence=["#6c63ff"])
        min_v, max_v = ap_df.min().min(), ap_df.max().max()
        fig.add_shape(type="line", x0=min_v, y0=min_v, x1=max_v, y1=max_v,
                      line=dict(color="#f72585", dash="dash", width=1.5))
        fig.update_layout(**PLOTLY_LAYOUT,
                          xaxis_title="Actual (min)", yaxis_title="Predicted (min)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Residuals Distribution</div>", unsafe_allow_html=True)
        residuals = y_test.values - y_pred
        fig = px.histogram(x=residuals, nbins=40,
                           color_discrete_sequence=["#48cae4"],
                           labels={"x": "Residual (min)"})
        fig.add_vline(x=0, line_dash="dash", line_color="#f72585", line_width=1.5)
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Feature Importances (Coefficients)</div>", unsafe_allow_html=True)
    coef_df = pd.DataFrame({"Feature": feature_cols, "Coefficient": model_lr.coef_})
    coef_df["Abs"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values("Abs", ascending=True)
    fig = px.bar(coef_df, x="Coefficient", y="Feature", orientation="h",
                 color="Coefficient", color_continuous_scale="RdBu_r",
                 color_continuous_midpoint=0)
    fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=320)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════
# TAB 4 – PREDICTOR
# ══════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>🎯 Predict Delivery Time</div>", unsafe_allow_html=True)
    st.markdown("<div class='info-box'>Adjust the inputs below and get an instant ML-powered delivery time estimate.</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        p_dist   = st.slider("📍 Distance (km)",           0.5, 20.0, 10.0, 0.1)
        p_prep   = st.slider("🍳 Preparation Time (min)",  1,   60,   15)
        p_exp    = st.slider("👨‍💼 Courier Experience (yrs)", 0.0, 9.0,  3.0, 0.5)
    with p2:
        p_weather  = st.selectbox("🌤 Weather",      ["Clear","Cloudy","Rainy","Foggy","Windy","Snowy"])
        p_traffic  = st.selectbox("🚦 Traffic Level",["Low","Medium","High"])
    with p3:
        p_tod      = st.selectbox("🕐 Time of Day",  ["Morning","Afternoon","Evening","Night"])
        p_vehicle  = st.selectbox("🛵 Vehicle Type", ["Bike","Scooter","Car"])

    # encode
    def safe_encode(enc, val):
        if val in enc.classes_:
            return enc.transform([val])[0]
        return 0

    input_vec = np.array([[
        p_dist,
        safe_encode(encoders["Weather"],       p_weather),
        safe_encode(encoders["Traffic_Level"], p_traffic),
        safe_encode(encoders["Time_of_Day"],   p_tod),
        safe_encode(encoders["Vehicle_Type"],  p_vehicle),
        p_prep,
        p_exp,
    ]])

    prediction = model_lr.predict(input_vec)[0]

    st.markdown("<br>", unsafe_allow_html=True)
    rc1, rc2, rc3 = st.columns([1,2,1])
    with rc2:
        st.markdown(f"""
        <div class='pred-card'>
            <div style='font-size:2.5rem'>🚚</div>
            <div class='pred-value'>{prediction:.0f} min</div>
            <div class='pred-label'>Estimated Delivery Time</div>
            <div style='margin-top:16px;color:#8b8fa8;font-size:0.8rem'>
                ± {metrics['mae']:.1f} min (model MAE)
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # feature contribution breakdown
    st.markdown("<div class='section-header'>Feature Contribution Breakdown</div>", unsafe_allow_html=True)
    contribs  = model_lr.coef_ * input_vec[0]
    contrib_df = pd.DataFrame({"Feature": feature_cols, "Contribution": contribs})
    contrib_df = contrib_df.sort_values("Contribution", ascending=True)
    fig = px.bar(contrib_df, x="Contribution", y="Feature", orientation="h",
                 color="Contribution", color_continuous_scale="RdBu_r",
                 color_continuous_midpoint=0,
                 labels={"Contribution":"Impact on Delivery Time (min)"})
    fig.add_vline(x=0, line_color="rgba(255,255,255,0.2)", line_width=1)
    fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=320)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Intercept: {model_lr.intercept_:.2f} min | Model R²: {metrics['r2']:.4f}")
# E-Commerce-Conversion-Rate
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. DATA GENERATION / LOADING
# ==========================================
# Replace this block with `df = pd.read_csv("online_shoppers_intention.csv")` if using a Kaggle CSV.
np.random.seed(42)
n_sessions = 5000

channels = ["Organic Search", "Paid Search", "Social Media", "Email", "Direct"]
devices = ["Mobile", "Desktop", "Tablet"]
visitor_types = ["Returning_Visitor", "New_Visitor"]

df = pd.DataFrame({
    "Session_ID": [f"SESS_{i:05d}" for i in range(1, n_sessions + 1)],
    "Traffic_Channel": np.random.choice(channels, size=n_sessions, p=[0.35, 0.25, 0.20, 0.12, 0.08]),
    "Device_Type": np.random.choice(devices, size=n_sessions, p=[0.58, 0.35, 0.07]),
    "Visitor_Type": np.random.choice(visitor_types, size=n_sessions, p=[0.65, 0.35]),
    "Pages_Viewed": np.random.poisson(lam=5.5, size=n_sessions) + 1,
    "Product_Page_Duration_Sec": np.round(np.random.exponential(scale=110, size=n_sessions), 1),
    "Bounce_Rate_Pct": np.round(np.random.uniform(0.0, 0.45, size=n_sessions), 3),
    "Exit_Rate_Pct": np.round(np.random.uniform(0.02, 0.50, size=n_sessions), 3),
    "Special_Day_Proximity": np.random.choice([0.0, 0.4, 0.8, 1.0], size=n_sessions, p=[0.75, 0.1, 0.1, 0.05]),
})

# Simulate realistic funnel progression: View -> Add to Cart -> Checkout -> Purchase
atc_prob = np.clip(
    0.08
    + 0.025 * df["Pages_Viewed"]
    + 0.0008 * df["Product_Page_Duration_Sec"]
    + np.where(df["Visitor_Type"] == "Returning_Visitor", 0.08, 0.0)
    + np.where(df["Traffic_Channel"] == "Email", 0.09, 0.0)
    - 0.35 * df["Bounce_Rate_Pct"],
    0.02,
    0.85,
)
df["Added_to_Cart"] = np.random.binomial(1, atc_prob)

# Checkout initiation (subset of Add to Cart)
checkout_prob = np.where(
    df["Added_to_Cart"] == 1,
    np.where(df["Device_Type"] == "Desktop", 0.65, 0.48),
    0.0,
)
df["Initiated_Checkout"] = np.random.binomial(1, checkout_prob)

# Final Purchase conversion (subset of Initiated Checkout)
purchase_prob = np.where(
    df["Initiated_Checkout"] == 1,
    np.clip(
        0.42
        + np.where(df["Device_Type"] == "Desktop", 0.12, -0.05)
        + np.where(df["Visitor_Type"] == "Returning_Visitor", 0.10, 0.0)
        + 0.15 * df["Special_Day_Proximity"],
        0.1,
        0.9,
    ),
    0.0,
)
df["Converted"] = np.random.binomial(1, purchase_prob)

# Simulate Order Value ($) for converted sessions
df["Order_Value"] = np.where(
    df["Converted"] == 1,
    np.round(np.random.lognormal(mean=4.2, sigma=0.5, size=n_sessions), 2),
    0.0,
)

# ==========================================
# 2. FUNNEL KPI & SEGMENTATION SUMMARY
# ==========================================
total_sessions = len(df)
atc_sessions = df["Added_to_Cart"].sum()
checkout_sessions = df["Initiated_Checkout"].sum()
purchased_sessions = df["Converted"].sum()

overall_cvr = (purchased_sessions / total_sessions) * 100
cart_abandonment = ((atc_sessions - purchased_sessions) / atc_sessions) * 100
aov = df.loc[df["Converted"] == 1, "Order_Value"].mean()

print("--- E-Commerce Funnel KPIs ---")
print(f"Total Sessions:        {total_sessions:,}")
print(f"Add-to-Cart Rate:      {(atc_sessions / total_sessions) * 100:.2f}%")
print(f"Checkout Rate:         {(checkout_sessions / total_sessions) * 100:.2f}%")
print(f"Overall Conversion:    {overall_cvr:.2f}%")
print(f"Cart Abandonment Rate: {cart_abandonment:.2f}%")
print

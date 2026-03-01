import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.config import DATA_PATHS

st.title("📊 Environmental Insights Dashboard")

# --------------------------------------------------
# TRAFFIC ANALYSIS
# --------------------------------------------------

traffic_df = pd.read_csv(DATA_PATHS["traffic"])
traffic_df["date_time"] = pd.to_datetime(traffic_df["date_time"])

st.subheader("Traffic Trend Over Time")

traffic_daily = traffic_df.resample("D", on="date_time")["traffic_volume"].mean()

fig1, ax1 = plt.subplots(figsize=(10,4))
ax1.plot(traffic_daily)
ax1.set_title("Daily Average Traffic Volume")
ax1.set_xlabel("Date")
ax1.set_ylabel("Vehicles/Hour")
st.pyplot(fig1)

st.subheader("Traffic by Weekday")

traffic_df["weekday"] = traffic_df["date_time"].dt.day_name()
weekday_avg = traffic_df.groupby("weekday")["traffic_volume"].mean()

fig2, ax2 = plt.subplots()
weekday_avg.plot(kind="bar", ax=ax2)
ax2.set_title("Average Traffic by Weekday")
ax2.set_ylabel("Vehicles/Hour")
st.pyplot(fig2)

# --------------------------------------------------
# AQI ANALYSIS
# --------------------------------------------------

aqi_df = pd.read_csv(DATA_PATHS["aqi"], encoding="latin1")
aqi_df["date"] = pd.to_datetime(aqi_df["date"], errors="coerce")

st.subheader("AQI Trend Over Time")

aqi_daily = aqi_df.groupby("date")["pm2_5"].mean()

fig3, ax3 = plt.subplots(figsize=(10,4))
ax3.plot(aqi_daily)
ax3.set_title("PM2.5 Trend Over Time")
ax3.set_xlabel("Date")
ax3.set_ylabel("PM2.5")
st.pyplot(fig3)

st.subheader("Pollutant Contribution Comparison")

pollutants = ["pm2_5", "no2", "so2", "rspm"]
pollutant_avg = aqi_df[pollutants].mean()

fig4, ax4 = plt.subplots()
pollutant_avg.plot(kind="bar", ax=ax4)
ax4.set_title("Average Pollutant Levels")
ax4.set_ylabel("Concentration")
st.pyplot(fig4)
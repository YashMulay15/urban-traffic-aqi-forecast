from src.config import DATA_PATHS
from src.emission.pipeline import EmissionPipeline
from src.emission.train import train_emission_model

from src.traffic.pipeline import TrafficPipeline
from src.traffic.train import train_traffic_model

from src.aqi.pipeline import AQIPipeline
from src.aqi.train import train_aqi_model

from src.emission.evaluate import evaluate_emission_model
from src.aqi.visualize import plot_category_distribution

# ================= EMISSION =================
emission_pipe = EmissionPipeline(DATA_PATHS["emission"])
df_em = emission_pipe.load_data()
X_train, X_test, y_train, y_test = emission_pipe.preprocess(df_em)
model = train_emission_model(X_train, y_train, X_test, y_test, emission_pipe)
evaluate_emission_model(model, X_test, y_test)

# ================= TRAFFIC =================
traffic_pipe = TrafficPipeline(DATA_PATHS["traffic"])
df_tr = traffic_pipe.load_data()
traffic_scaled = traffic_pipe.preprocess(df_tr)
X_tr, y_tr = traffic_pipe.create_sequences(traffic_scaled)
train_traffic_model(X_tr, y_tr, traffic_pipe)

# ================= AQI =================
aqi_pipe = AQIPipeline(DATA_PATHS["aqi"])

df_aqi = aqi_pipe.load_data()
df_aqi = aqi_pipe.compute_aqi(df_aqi)

df_aqi = aqi_pipe.categorize_aqi(df_aqi)

print("\nAQI Category Distribution:")
print(df_aqi["AQI_Category"].value_counts())
plot_category_distribution(df_aqi)

aqi_scaled = aqi_pipe.preprocess(df_aqi)
X_aqi, y_aqi = aqi_pipe.create_sequences(aqi_scaled)

train_aqi_model(X_aqi, y_aqi, aqi_pipe)
import matplotlib.pyplot as plt

def plot_category_distribution(df):

    category_counts = df["AQI_Category"].value_counts()

    plt.figure(figsize=(8,4))
    category_counts.plot(kind="bar")
    plt.title("AQI Category Distribution")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.show()
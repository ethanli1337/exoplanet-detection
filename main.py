import lightkurve as lk 
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/raw/exoTrain.csv")

print(data.head())
print(data.shape)
print(data.columns)

# plt.figure(figsize=(12, 6))

# for i in range(5):
#     flux = data.iloc[i, 1:].to_numpy()
#     plt.plot(flux, label=f"Star {i + 1}")

# plt.xlabel("Measurement Index")
# plt.ylabel("Flux")
# plt.title("Light Curves of 5 Stars")
# plt.legend()
# plt.show()

# Search for Kepler-10
# search = lk.search_lightcurve(
#     "Kepler-10",
#     mission="Kepler"
# )

# print(search)

# # lc_collection = search.download_all()


# lc = search[0].download()

# lc.remove_nans().flatten()

# # lc.plot()

# df = lc.to_table().to_pandas()

# df["time"] = lc.time.value 

# df.to_csv("data/raw/kepler10.csv", index=False)

# lc.to_table().to_pandas().to_csv(
#     "data/raw/kepler10.csv",
#     index=False
# )

# print("Data downloaded and saved!")

# lc = pd.read_csv("data/raw/kepler10.csv")

# print(lc.head())

# # time = lc["time"].to_numpy()
# print(lc.columns.to_list())
# flux = lc["flux"].to_numpy()

# plt.figure(figsize=(12, 5))
# plt.plot(lc["time"], lc["flux"])

# plt.xlabel("Time (BJD - 2454833)")
# plt.ylabel("Flux")
# plt.title("Kepler-10 Light Curve")

# plt.show()

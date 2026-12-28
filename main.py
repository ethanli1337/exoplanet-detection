import lightkurve as lk 
import pandas as pd

# Search for Kepler-10
# search = lk.search_lightcurve(
#     "Kepler-10",
#     mission="Kepler"
# )

# print(search)

# lc_collection = search.download_all()

# lc = search[0].download()

# lc.remove_nans().flatten()

# lc.plot()

# lc.to_table().to_pandas().to_csv(
#     "data/raw/kepler10.csv",
#     index=False
# )

# print("Data downloaded and saved!")

lc = pd.read_csv("data/raw/kepler10.csv")

print(lc.head())

# time = lc["time"].to_numpy()
print(lc.columns.to_list())
flux = lc["flux"].to_numpy()
print(lc.time[:5])
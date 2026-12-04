"""Row 2, exploratory visualization, for the Pricing question.

Shows the distributions and pairwise views of the variables the question uses,
before any summary or model. Reads the build snapshot only. Run: python src/eda.py
Writes PNG files to reports/eda/.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RAW = Path("data/raw/2026-06-15_listings.csv.gz")
OUT = Path("reports/eda")
OUT.mkdir(parents=True, exist_ok=True)

listings = pd.read_csv(RAW, low_memory=False)

# strip the $ and the comma, then make it a number
listings["price"] = (
    listings["price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
)
print(len(listings), "listings,", int(listings["price"].isna().sum()), "with no price")

# the model uses log price, >0
priced = listings[listings["price"] > 0].copy()
priced["log_price"] = np.log(priced["price"])
print(len(priced), "listings with a price above 0 are plotted")


fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].hist(priced["price"], bins=60)
ax[0].set_title("nightly price")
ax[0].set_xlabel("price ($)")
ax[0].set_ylabel("number of listings")
ax[1].hist(priced["log_price"], bins=60)
ax[1].set_title("log of nightly price")
ax[1].set_xlabel("log price")
ax[1].set_ylabel("number of listings")
plt.tight_layout()
plt.savefig(OUT / "1_price_distribution.png", dpi=150)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].hist(listings["accommodates"], bins=40)
ax[0].set_title("accommodates")
ax[0].set_xlabel("guests")
ax[0].set_ylabel("number of listings")
ax[1].hist(listings["bedrooms"].dropna(), bins=40)
ax[1].set_title("bedrooms (missing values left out)")
ax[1].set_xlabel("bedrooms")
ax[1].set_ylabel("number of listings")
plt.tight_layout()
plt.savefig(OUT / "2_size_features.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 3))
sns.countplot(data=listings, y="room_type", order=listings["room_type"].value_counts().index)
plt.title("Number of Listings by Room Type")
plt.xlabel("Number of Listings")
plt.ylabel("Room Type")
plt.tight_layout()
plt.savefig(OUT / "3_room_type_counts.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 8))
sns.countplot(
    data=listings, y="neighbourhood_cleansed", order=listings["neighbourhood_cleansed"].value_counts().index
)
plt.title("Number of Listings by Neighbourhood")
plt.xlabel("Number of Listings")
plt.ylabel("Neighbourhood")
plt.tight_layout()
plt.savefig(OUT / "4_neighbourhood_counts.png", dpi=150)
plt.close()

entire = priced["room_type"] == "Entire home/apt"
fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
ax[0].hist(priced[entire]["log_price"], bins=40)
ax[0].set_title("entire homes")
ax[0].set_xlabel("log price")
ax[0].set_ylabel("number of listings")
ax[1].hist(priced[~entire]["log_price"], bins=40)
ax[1].set_title("all other room types")
ax[1].set_xlabel("log price")
ax[1].set_ylabel("number of listings")
plt.tight_layout()
plt.savefig(OUT / "5_price_by_room_type.png", dpi=150)
plt.close()

# Room type vs neighbourhood
listings["is_entire"] = listings["room_type"] == "Entire home/apt"
entire_share = listings.groupby("neighbourhood_cleansed")["is_entire"].mean()
entire_share.plot.hist(bins=15, title="Share of entire homes in each neighbourhood")
plt.xlabel("share of entire homes")
plt.ylabel("number of neighbourhoods")
plt.tight_layout()
plt.savefig(OUT / "6_entire_home_share.png", dpi=150)
plt.close()

# Numbers behind the pairwise views
print(priced.groupby("room_type")["log_price"].mean())
print(priced.groupby("accommodates")["log_price"].mean())
print(entire_share.sort_values())

print(len(list(OUT.glob("*.png"))), "figures written to", OUT)
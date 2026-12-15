# Boston short-term rentals: what drives nightly price?

DS 5110 final project: Pricing track. 
Team: Ehsanul, Padma, Sandeep.

## One finding

Where a listing is matters much less than what it is. Neighbourhood on its own explains only about 5% of the variation in nightly price, and latitude and longitude alone about 6%. Room type alone explains 32%, and size and other listing features (with no location at all) explain 76%. Once those are in the model, neighbourhood adds only about 3 percentage points more.

![How much of the variation in price each set of predictors explains](figures/2_model_r2.png)

These percentages come from models that never saw the listing's host, and the bars show a 95% interval. They describe association, not what causes prices. The model does worst on long-stay listings (minimum stay of 29 nights or more), and it explains less (about 60%) when tested on the September snapshot.

## One limit

These are public Boston listings that appear in the Inside Airbnb snapshots. Listings that Airbnb hides, removes or never shows are not in the data, so what we find describes listings in the snapshots, not every short-term rental in Boston. The price is the host's listed daily price, not what guests paid.

## One figure

![Nightly price and log nightly price of Boston listings](figures/1_price_distribution.png)

Nightly prices are strongly right-skewed. A few listings cost thousands of dollars, so we model the log of the price.

## Data

Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Boston, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cleaned and transformed the 2026-06-15 and 2026-09-19 snapshots. Inside Airbnb does not endorse this project.
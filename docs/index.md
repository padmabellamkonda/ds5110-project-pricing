# Boston short-term rentals: what drives nightly price?

DS 5110 final project: Pricing track. 
Team: Ehsanul, Padma, Sandeep.

## One finding

Where a listing is matters less than what it is. Neighbourhood on its own explains about 13% of the variation in nightly price, and latitude and longitude alone explain about 9%. Room type alone explains 33%, and size and other listing features (with no location at all) explain 78%. Once those are in the model, neighbourhood adds only about 3 percentage points more (95% interval 1.9 to 4.1 points, from a bootstrap that resamples hosts; see [the interval page](interval.md)).

![How much of the variation in price each set of predictors explains](figures/2_model_r2.png)

These percentages are out-of-sample R² on June 2026 listings. They describe association, not what causes prices. The model does worst on long-stay listings (minimum stay of 29 nights or more), and it explains less (about 60%) when tested on the September snapshot.

## One limit

These are public Boston listings that appear in the Inside Airbnb snapshots. Listings that Airbnb hides, removes or never shows are not in the data, so what we find describes listings in the snapshots, not every short-term rental in Boston. The price is the host's listed daily price, not what guests paid.

## One figure

![Nightly price and log nightly price of Boston listings](figures/1_price_distribution.png)

Nightly prices are strongly right-skewed. A few listings cost thousands of dollars, so we model the log of the price.

## Data

Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Boston, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cleaned and transformed the 2026-06-15 and 2026-09-19 snapshots. Inside Airbnb does not endorse this project.
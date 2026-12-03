# Boston short-term rentals: what drives nightly price?

DS 5110 final project: Pricing track. 
Team: Ehsanul, Padma, Sandeep.

## One finding

*Final milestone*

## One limit

These are public Boston listings that appear in the Inside Airbnb snapshots. Listings that Airbnb hides, removes or never shows are not in the data, so what we find describes listings in the snapshots, not every short-term rental in Boston. The price is the host's listed daily price, not what guests paid.

## One figure

![Nightly price and log nightly price of Boston listings](figures/1_price_distribution.png)

Nightly prices are strongly right-skewed. A few listings cost thousands of dollars, so we model the log of the price.

## Data

Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Boston, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cleaned and transformed the 2026-06-15 and 2026-09-19 snapshots. Inside Airbnb does not endorse this project.
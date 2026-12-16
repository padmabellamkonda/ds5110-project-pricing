# sql

`schema.sql` defines the SQLite database that `src/load_sqlite.py` builds in `data/processed/airbnb_boston.sqlite`.

| Table | One row per |
|---|---|
| `hosts` | host per snapshot (a host owns many listings, so host facts are stored once) |
| `listings` | listing per snapshot |
| `calendar` | listing per day per snapshot |
| `reviews` | review per snapshot |

Run `make sqlite` to build it.

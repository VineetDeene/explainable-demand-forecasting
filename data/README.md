# Data directory
Place the three files from https://www.kaggle.com/competitions/m5-forecasting-accuracy/data here:

    data/raw/sales_train_validation.csv
    data/raw/calendar.csv
    data/raw/sell_prices.csv

Then run `python scripts/validate_data.py`. Raw files are git-ignored and never modified.
`data/sample/` holds SYNTHETIC M5-schema files (`python scripts/make_sample_data.py`); they are not real M5 data.

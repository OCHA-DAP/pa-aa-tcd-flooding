import os
import sys
from datetime import datetime

import ocha_stratus as stratus
import pandas as pd
from dotenv import load_dotenv

from src.datasources import glofas
from src.constants import DATA_STAGE
from src.monitoring import etl

load_dotenv()

if __name__ == "__main__":
    update_date_formatted = os.getenv("MONITORING_DATE", "")
    if not update_date_formatted:
        update_date_formatted = datetime.today().strftime("%Y-%m-%d")
    update_date = datetime.strptime(update_date_formatted, "%Y-%m-%d")

    print(f"Retrieving flood forecast for date: {update_date_formatted}")
    station_name = "ndjamena"
    overwrite = True

    coords = glofas.get_coords(station_name)

    # --- 1. Saving raw GloFAS data: the newest v4 issue EWDS lists, at
    # most GLOFAS_FORECAST_MAX_AGE_DAYS old (the legacy v4 series is
    # published a few days late; see src/constants.py). Fails the run if
    # there is none.
    forecast_issue, forecast_blob_name = etl.fetch_latest_v4_forecast(
        station_name, coords, update_date, overwrite=overwrite
    )
    print(f"Using the GloFAS v4 forecast issued {forecast_issue}")

    # --- 2. Get the Glofas dataframe...
    df_forecast = etl.process_glofas(
        forecast_blob_name, "glofas_forecast", station_name
    )

    # --- 3. Combine and save to database...
    df_all = pd.concat([df_forecast])
    df_all["monitoring_date"] = update_date
    # A rerun may use a newer issue: drop the earlier run's forecast rows
    etl.delete_forecast_rows(update_date, station_name)
    print("Dataframe to be saved to database:")
    print(df_all)
    engine = stratus.get_engine(stage=DATA_STAGE, write=True)
    df_all.to_sql(
        etl.DB_TABLE,  # This table was created manually
        schema=etl.DB_SCHEMA,
        con=engine,
        if_exists="append",
        index=False,
        method=stratus.postgres_upsert,
    )
    print(f"{len(df_all)} rows saved to {etl.DB_SCHEMA}.{etl.DB_TABLE}!")

    # With eccodes >= 2.47 (eccodeslib wheels), eccodes/cfgrib can segfault
    # at interpreter teardown on Linux, turning a successful run into exit
    # code 139 (seen in ds-aa-nga-flooding after the same upgrade). All work
    # is done here, so skip teardown. Real failures above still raise and
    # exit non-zero.
    sys.stdout.flush()
    os._exit(0)

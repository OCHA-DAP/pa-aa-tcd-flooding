import ocha_stratus as stratus
import pandas as pd
import xarray as xr
from dotenv import load_dotenv
from sqlalchemy import text

from src import cds_utils
from src.constants import (
    DATA_STAGE,
    GLOFAS_THRESH,
    GLOFAS_V4_PROCESS_ID,
    GLOFAS_WARNING_THRESH,
    PROJECT_PREFIX,
)

load_dotenv()

DB_SCHEMA = "projects"
DB_TABLE = "pa_aa_tcd_flooding_monitoring"


def get_blob_name(data_type, station_name, date):
    filename = (
        f"glofas_{station_name}_{data_type}_{date.strftime('%Y-%m-%d')}.grib"
    )
    return f"{PROJECT_PREFIX}/raw/glofas/monitoring/{filename}"


def get_glofas_forecast(
    forecast_blob_name,
    coords,
    issued_date,
    keep_local_copy=True,
    overwrite=False,
):
    container = stratus.get_container_client("projects", DATA_STAGE)
    if (
        container.get_blob_client(forecast_blob_name).exists()
        and not overwrite
    ):
        print(f"File already exists: {forecast_blob_name}. Skipping download")
        return
    forecast_dataset = "cems-glofas-forecast"
    max_days = 14
    # EWDS form since the GloFAS v5 release (Dec 2026): system_version is
    # version_4_0 / version_5_0 ("operational" is gone), hydrological_model
    # is gone, forcing and timespan are required, and the variable is
    # renamed. Pinned to v4, but EWDS may still answer with v5 data:
    # process_glofas checks the version in the file (see
    # GLOFAS_V4_PROCESS_ID in src/constants.py).
    forecast_request = {
        "system_version": ["version_4_0"],
        "forcing": ["ecmwf_ifs"],
        "product_type": ["ensemble_perturbed_forecasts"],
        "timespan": ["time_mean"],
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "year": [str(issued_date.year)],
        "month": [str(issued_date.month).zfill(2)],
        "day": [str(issued_date.day).zfill(2)],
        "leadtime_hour": [str(24 * x) for x in range(1, max_days + 1)],
        "data_format": "grib2",
        "download_format": "unarchived",
        "area": coords,
    }

    cds_utils.download_raw_cds_api_to_blob(
        forecast_dataset,
        forecast_request,
        forecast_blob_name,
        keep_local_copy=keep_local_copy,
        prod_dev=DATA_STAGE,
    )


class GlofasVersionError(ValueError):
    """The GRIB file holds a GloFAS version other than v4."""


def process_glofas(blob_name, data_type, station_name):
    ds = xr.open_dataset(
        f"temp/{blob_name}",
        engine="cfgrib",
        decode_timedelta=True,
        backend_kwargs={
            "indexpath": "",
            "read_keys": ["generatingProcessIdentifier"],
        },
    )
    # The discharge variable's GRIB name has changed between request forms
    # (dis24 in the old form, avg_dis in the current one), so take the
    # single data variable generically
    var_name = list(ds.data_vars)[0]
    process_id = ds[var_name].attrs.get("GRIB_generatingProcessIdentifier")
    if process_id != GLOFAS_V4_PROCESS_ID:
        raise GlofasVersionError(
            f"{blob_name}: GRIB generatingProcessIdentifier is {process_id}, "
            f"not {GLOFAS_V4_PROCESS_ID} (GloFAS v4). The trigger thresholds "
            "are calibrated on v4; see GLOFAS_V4_PROCESS_ID in "
            "src/constants.py"
        )
    # Take the ensemble mean if forecast
    if data_type == "glofas_forecast":
        ds = ds[var_name].mean(dim="number")
    df = (
        # we are keeping the GloFAS convention as valid time being the next day
        # because this is how the historical analysis was done
        ds.assign_coords(valid_time=ds["valid_time"] - pd.Timedelta(hours=0))
        .to_dataframe()
        .reset_index()
    )
    df["valid_date"] = pd.to_datetime(df["valid_time"])
    df["src"] = f"{data_type}_{station_name}"
    df = df.rename(columns={var_name: "value", "time": "issued_date"})
    return df[["issued_date", "valid_date", "value", "src"]]


def get_database_forecast(monitoring_date):
    engine = stratus.get_engine(stage=DATA_STAGE)
    with engine.connect() as con:
        df = pd.read_sql(
            text(f"""
            select * from {DB_SCHEMA}.{DB_TABLE}
            where monitoring_date = :monitoring_date
            order by valid_date
            """),
            con=con,
            params={"monitoring_date": monitoring_date},
        )
    if len(df) == 0:
        raise Exception(f"No data saved for {monitoring_date}")
    return df


def check_results(monitoring_date, activation=True):
    if activation:
        glofas_thresh = GLOFAS_THRESH
    else:
        glofas_thresh = GLOFAS_WARNING_THRESH

    df = get_database_forecast(monitoring_date)
    assert df.monitoring_date.nunique() == 1

    df_forecast = df[df.src.str.contains("glofas_forecast")].reset_index()
    for col in ["issued_date", "valid_date"]:
        df_forecast[col] = pd.to_datetime(df_forecast[col])
    df_forecast["lead_days"] = (
        df_forecast["valid_date"].dt.floor("D")
        - df_forecast["issued_date"].dt.floor("D")
    ).dt.days

    df_action = df_forecast[
        df_forecast["lead_days"].between(0, 10, inclusive="both")
    ].sort_values("valid_date")
    df_readiness = df_forecast[
        df_forecast["lead_days"].between(0, 14, inclusive="both")
    ].sort_values("valid_date")

    readiness_exceeds = (df_readiness.value >= glofas_thresh).any()
    action_exceeds = (df_action.value >= glofas_thresh).any()
    activations = []
    if action_exceeds:
        activations.append("action")
    if readiness_exceeds:
        activations.append("readiness")
    return activations


def get_activations_text(activations):
    activations_text = "NON ACTIVÉ"
    if "readiness" in activations:
        activations_text = "MOBILISATION ACTIVÉ"
    if "action" in activations:
        activations_text = "ACTION ACTIVÉ"
    return activations_text

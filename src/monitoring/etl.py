import time
from datetime import date, timedelta

import cdsapi
import ocha_stratus as stratus
import pandas as pd
import requests
import xarray as xr
from dotenv import load_dotenv
from sqlalchemy import text

from src import cds_utils
from src.constants import (
    DATA_STAGE,
    EWDS_NO_DATA_ERROR,
    GLOFAS_ENSEMBLE_MEMBERS,
    GLOFAS_FORECAST_MAX_AGE_DAYS,
    GLOFAS_FORECAST_MAX_TRIES,
    GLOFAS_THRESH,
    GLOFAS_V4_LEGACY_FROM,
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
    max_wait_minutes=None,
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
    # EWDS form since the GloFAS v5 release (Dec 2026): system_version
    # names the GloFAS version ("operational" is gone), hydrological_model
    # is gone, forcing and timespan are required, and the variable is
    # renamed. Pinned to v4; check_glofas_v4 checks the version in the file
    # (see GLOFAS_V4_LEGACY_FROM in src/constants.py).
    forecast_request = {
        "system_version": [glofas_v4_system_version(issued_date)],
        **FORECAST_FORM,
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
        max_wait_minutes=max_wait_minutes,
        prod_dev=DATA_STAGE,
        # Checked before the upload, so a rejected file never lands under
        # the forecast blob name
        validate=lambda path: check_glofas_v4(
            path,
            data_date=issued_date,
            n_messages=GLOFAS_ENSEMBLE_MEMBERS * max_days,
        ),
    )


# Request keys shared by the forecast download and the availability lookup
FORECAST_FORM = {
    "forcing": ["ecmwf_ifs"],
    "product_type": ["ensemble_perturbed_forecasts"],
    "timespan": ["time_mean"],
    "variable": ["average_river_discharge_in_the_last_24_hours"],
}


class NoRecentForecastError(RuntimeError):
    """EWDS lists no GloFAS v4 forecast issue recent enough to use."""


def listed_v4_issues(start, end):
    """GloFAS v4 forecast issue dates EWDS lists from ``start`` to ``end``
    (dates, inclusive), newest first. Reads the dataset's constraints, one
    call per series and month, without starting a download job. Retries
    are bounded (20 tries, 60 s apart): the default client retries a 5xx
    500 times, 120 s apart."""
    client = cdsapi.Client(retry_max=20, sleep_max=60).client
    days = pd.date_range(start, end, freq="D")
    listed = set()
    for version, year, month in sorted(
        {(glofas_v4_system_version(d), d.year, d.month) for d in days}
    ):
        available = client.apply_constraints(
            "cems-glofas-forecast",
            {
                **FORECAST_FORM,
                "system_version": [version],
                "year": [str(year)],
                "month": [f"{month:02d}"],
            },
        )
        for day in available.get("day", []):
            d = date(year, month, int(day))
            # Only the days that belong to the series asked for
            if glofas_v4_system_version(d) == version:
                listed.add(d)
    return sorted((d for d in listed if start <= d <= end), reverse=True)


def is_ewds_no_data(exc):
    """True if ``exc`` is the EWDS job failure for a request that matched
    no data (see EWDS_NO_DATA_ERROR in src/constants.py)."""
    if not isinstance(exc, requests.HTTPError):
        return False
    status = getattr(exc.response, "status_code", None) or 0
    lines = str(exc).strip().splitlines()
    return (
        400 <= status < 500
        and bool(lines)
        and lines[-1].strip() == EWDS_NO_DATA_ERROR
    )


def fetch_latest_v4_forecast(station_name, coords, monitoring_date, **kwargs):
    """Download the newest GloFAS v4 forecast issue EWDS lists at most
    GLOFAS_FORECAST_MAX_AGE_DAYS before ``monitoring_date`` (never after
    it). Returns ``(issue_date, blob_name)``; ``kwargs`` go to
    get_glofas_forecast. Raises NoRecentForecastError if no issue is
    listed; a listed issue that EWDS has no data for falls back to the next
    older one (see GLOFAS_FORECAST_MAX_TRIES). A ``max_wait_minutes`` in
    ``kwargs`` is one deadline for all the issues tried."""
    max_wait = kwargs.get("max_wait_minutes")
    started = time.monotonic()
    end = pd.Timestamp(monitoring_date).date()
    start = end - timedelta(days=GLOFAS_FORECAST_MAX_AGE_DAYS)
    issues = listed_v4_issues(start, end)
    if not issues:
        raise NoRecentForecastError(
            f"EWDS lists no GloFAS v4 forecast issued from {start} to {end}"
        )
    for i, issue in enumerate(issues[:GLOFAS_FORECAST_MAX_TRIES]):
        blob_name = get_blob_name("forecast", station_name, issue)
        print(f"GloFAS v4 forecast: trying the {issue} issue")
        if max_wait is not None:
            remaining = max_wait - (time.monotonic() - started) / 60
            if remaining <= 0:
                raise TimeoutError(
                    f"no time left to try the {issue} issue (one "
                    f"{max_wait:.0f} min deadline for all issues)"
                )
            kwargs["max_wait_minutes"] = remaining
        try:
            get_glofas_forecast(
                blob_name, coords, pd.Timestamp(issue), **kwargs
            )
            return issue, blob_name
        except Exception as e:
            last = i == min(len(issues), GLOFAS_FORECAST_MAX_TRIES) - 1
            if last or not is_ewds_no_data(e):
                raise
            print(f"WARNING: EWDS has no data for the {issue} issue: {e}")


def forecast_issue_date(monitoring_date):
    """Issue date (YYYY-MM-DD) of the GloFAS forecast saved for
    ``monitoring_date``: the newest v4 issue, often a few days earlier."""
    df = get_database_forecast(monitoring_date)
    issued = df[df.src.str.contains("glofas_forecast")].issued_date.max()
    return str(pd.Timestamp(issued).date())


def glofas_v4_system_version(issued_date):
    """EWDS system_version of the GloFAS v4 forecast issued on
    ``issued_date``: v4 issues from 9 Dec 2026 are a separate series."""
    if pd.Timestamp(issued_date).date() >= GLOFAS_V4_LEGACY_FROM:
        return "version_4_0_legacy"
    return "version_4_0"


class GlofasFileError(ValueError):
    """A downloaded GloFAS GRIB is not the file that was requested."""


class GlofasVersionError(GlofasFileError):
    """The GRIB holds GloFAS data other than v4 (see GLOFAS_V4_PROCESS_ID
    in src/constants.py)."""

    def __init__(self, message, process_ids):
        super().__init__(message)
        self.process_ids = process_ids


def check_glofas_v4(path, data_date=None, n_messages=None):
    """Raise unless every GRIB message in ``path`` is GloFAS v4.

    Reads every message: cfgrib takes attributes from the first message
    only, so a file mixing versions would pass a check on the opened
    dataset. With ``data_date`` every message must carry that date, and
    with ``n_messages`` the file must hold exactly that many messages.
    """
    # Imported here: only the GloFAS steps need libeccodes
    import eccodes

    process_ids, data_dates, count = set(), set(), 0
    with open(path, "rb") as f:
        while (handle := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                process_ids.add(
                    eccodes.codes_get(handle, "generatingProcessIdentifier")
                )
                data_dates.add(eccodes.codes_get(handle, "dataDate"))
                count += 1
            finally:
                eccodes.codes_release(handle)
    if process_ids != {GLOFAS_V4_PROCESS_ID}:
        raise GlofasVersionError(
            f"{path}: GRIB generatingProcessIdentifier "
            f"{sorted(process_ids)}, expected only {GLOFAS_V4_PROCESS_ID} "
            "(GloFAS v4). The trigger thresholds are calibrated on v4.",
            process_ids,
        )
    if data_date is not None:
        expected = int(data_date.strftime("%Y%m%d"))
        if data_dates != {expected}:
            raise GlofasFileError(
                f"{path}: GRIB dataDate {sorted(data_dates)}, "
                f"expected {expected}"
            )
    if n_messages is not None and count != n_messages:
        raise GlofasFileError(
            f"{path}: {count} GRIB messages, expected {n_messages}"
        )


def process_glofas(blob_name, data_type, station_name):
    # Also checked before upload; checked again for files read back here
    check_glofas_v4(f"temp/{blob_name}")
    ds = xr.open_dataset(
        f"temp/{blob_name}",
        engine="cfgrib",
        decode_timedelta=True,
        backend_kwargs={
            "indexpath": "",
        },
    )
    # The discharge variable's GRIB name has changed between request forms
    # (dis24 in the old form, avg_dis in the current one), so take the
    # single data variable generically
    var_name = list(ds.data_vars)[0]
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
    # A rerun can save a different forecast issue than the first run for
    # the same monitoring date (newer once it is listed, or older after a
    # no-data fallback), and the upsert only replaces the valid dates both
    # issues share. The issue saved last is the only one with all its
    # valid dates, so keep, per forecast source, the issue with the most
    # rows (the newest on a tie).
    is_forecast = df.src.str.contains("glofas_forecast")
    if is_forecast.any():
        issued = pd.to_datetime(df.issued_date)
        kept = (
            pd.DataFrame({"src": df.src, "issued": issued})[is_forecast]
            .value_counts()
            .reset_index(name="n")
            .sort_values(["n", "issued"])
            .drop_duplicates("src", keep="last")
        )
        in_kept = pd.MultiIndex.from_arrays([df.src, issued]).isin(
            pd.MultiIndex.from_frame(kept[["src", "issued"]])
        )
        df = df[~is_forecast | in_kept].reset_index(drop=True)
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

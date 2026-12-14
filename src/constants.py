import os

# from aatoolbox import CodAB, GeoBoundingBox, create_custom_country_config
#
# from src.utils import load_adm1, load_adm2
#
# iso3 = "tcd"  # noqa: F821
#
#
# # TODO: replace with country_config = create_country_config(iso3) once config
# # is finalized and created in toolbox
# # TODO: hmm this is ugly but somehow config.yaml is not working as filepath
# # Do you know why?
# def get_country_config():
#     try:
#         return create_custom_country_config(filepath="src/config.yaml")
#     except FileNotFoundError:
#         return create_custom_country_config(filepath="../src/config.yaml")
#
#
# country_config = get_country_config()
# gdf_adm0 = CodAB(country_config=country_config).load(admin_level=0)
# gdf_adm1 = load_adm1()
# gdf_adm2 = load_adm2()
# geo_bounding_box = GeoBoundingBox.from_shape(gdf_adm0)

ADM1_FLOOD_PCODES = ["TD18", "TD11"]
ADM1_FLOOD_EXTRA_PCODES = ["TD18", "TD11", "TD05", "TD03", "TD16"]

# based on GloFAS interface
NDJAMENA_LON = 15.025
NDJAMENA_LAT = 12.125

# values for RP determined by taking a screenshot of the GloFAS Reporting
# Points interface and looking at the pixel position of the RP lines
# 4000 + (4 / 337) * 2000
# NDJAMENA_2YRRP = 4023.7
NDJAMENA_2YRRP = 4030

# min and max from analysis of the values shown in the GloFAS interface,
# compare with the GloFAS forecast data from CDS
NDJAMENA_2YRRP_MAX = 4165.6796875
NDJAMENA_2YRRP_MIN = 3992.47421875
NDJAMENA_2YRRP_MEAN = 4063.9473864746096
NDJAMENA_2YRRP_MEDIAN = 4051.36568359375

# 6000 + (15 / 338) * 2000
NDJAMENA_5YRRP = 6088.8

CERF_YEARS = [2012, 2022]

NDJAMENA1 = "TD18"
NDJAMENA2 = "TD1801"

MAYOKEBBIEST1 = "TD11"

MAYOBONEYE2 = "TD1101"

PROJECT_PREFIX = "pa-aa-tcd-flooding"

LISTMONK_INFO_LIST_ID = 111
LISTMONK_TRIGGER_LIST_ID = 112
LISTMONK_TEST_LIST_ID = 5  # "Tristan only"

GLOFAS_THRESH = 4542
GLOFAS_WARNING_THRESH = 3500

# The thresholds are calibrated on GloFAS v4, so only v4 data may reach
# them. Since the GloFAS v5 release (first v5 issue 9 Dec 2026), EWDS
# returns the v5 file for a system_version=version_4_0 forecast request when
# it has no v4 issue for that day: the "v4" and v5 downloads of the 13 Dec
# 2026 issue were byte-identical (checked 2026-12-14 at the Nigeria
# station). EWDS says the v4 issues after 8 Dec 2026 will be added later,
# with no date. etl.check_glofas_v4 therefore reads the
# generatingProcessIdentifier of every GRIB message and rejects anything
# but v4. ecCodes (grib2/localConcepts/hydro/configurationConcept.lisflood
# .def) defines 40 = GloFAS v3.1, 41 = v4.0, 42 = v5.0; observed 41 on the
# new-form forecast issues 2026-11-20 and 2026-12-08, 42 on v5. (Old-form
# files carry 5: a legacy encoding, also rejected.) The 2026-12-08 issue
# gave the same ensemble-mean values from the old and new request forms.
GLOFAS_V4_PROCESS_ID = 41
GLOFAS_ENSEMBLE_MEMBERS = 50

FRENCH_MONTHS = {
    "Jan": "jan.",
    "Feb": "fév.",
    "Mar": "mars",
    "Apr": "avr.",
    "May": "mai",
    "Jun": "juin",
    "Jul": "juil.",
    "Aug": "août",
    "Sep": "sept.",
    "Oct": "oct.",
    "Nov": "nov.",
    "Dec": "déc.",
}


# ---------------------------------------------------------------------------
# Run-mode switches (env-driven; the GHA workflow sets them).
# ---------------------------------------------------------------------------
# STAGE selects live-vs-test emailing ("prod" = real recipients). It is also
# the default data plane, but see DATA_STAGE below.
STAGE = os.getenv("STAGE", "dev")
# DATA_STAGE selects the ocha-stratus data plane (DB + blob) on its own;
# defaults to STAGE. Since 2026-09-25 the Databricks bundle runs with
# STAGE=prod (live recipients) and DATA_STAGE=dev: the dev server is reachable
# from Databricks over its private endpoint (dsci secret DSCI_AZ_DB_DEV_HOST is
# the private IP), while prod has no `projects` schema yet.
DATA_STAGE = os.getenv("DATA_STAGE", "").strip().lower() or STAGE
# "listmonk" (default) or "ses" — direct SMTP through the humdata SES account
# with explicit recipients (see src/ses_mail.py). TEMPORARY "ses" in the
# workflow while Listmonk (which runs on the dev DB) is down.
EMAIL_BACKEND = os.getenv("EMAIL_BACKEND", "listmonk").strip().lower() or "listmonk"
# TEMPORARY: send the informational email every day, not only on
# activations / warnings / Mondays — a daily heartbeat while the prod cutover
# beds in. Unset it in the workflow to restore the normal cadence.
ALWAYS_EMAIL = os.getenv("ALWAYS_EMAIL", "").strip().lower() in ("1", "true", "yes")
# Route sends to the test audience even when STAGE=prod (workflow_dispatch
# input) — lets a prod-data run be checked by one person first.
TEST_EMAIL = os.getenv("TEST_EMAIL", "").strip().lower() in ("1", "true", "yes")
SES_RECIPIENTS_LIVE = [
    "tristan.downing@un.org",
    "zachary.arno@un.org",
    "leonardo.milano@un.org",
    "hannah.ker@un.org",
]
SES_RECIPIENTS_TEST = ["tristan.downing@un.org"]

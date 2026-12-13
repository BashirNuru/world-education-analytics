"""Central configuration: paths and the curated indicator list.

Every script imports from here so that the indicator selection and the
project layout are defined in exactly one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW_UIS = RAW / "uis_2026_11"
RAW_WDI = RAW / "wdi"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"

for _p in (RAW_WDI, INTERIM, PROCESSED, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)

YEAR_MIN, YEAR_MAX = 2000, 2025
SEED = 42

# ---------------------------------------------------------------------------
# UNESCO UIS (Nov 2026 release) indicators -> short analysis names
# ---------------------------------------------------------------------------
UIS_INDICATORS = {
    # SDG 4.1.2 completion
    "CR.1": "compl_prim",
    "CR.2": "compl_lsec",
    "CR.3": "compl_usec",
    "CR.MOD.1": "compl_prim_mod",
    "CR.MOD.2": "compl_lsec_mod",
    "CR.MOD.3": "compl_usec_mod",
    "CR.1.Q1": "compl_prim_q1",
    "CR.1.Q5": "compl_prim_q5",
    "CR.2.Q1": "compl_lsec_q1",
    "CR.2.Q5": "compl_lsec_q5",
    "CR.1.GPIA": "compl_prim_gpia",
    "CR.2.GPIA": "compl_lsec_gpia",
    # out of school
    "ROFST.1.CP": "oos_prim",
    "ROFST.2.CP": "oos_lsec",
    "ROFST.3.CP": "oos_usec",
    "ROFST.MOD.1": "oos_prim_mod",
    "ROFST.MOD.2": "oos_lsec_mod",
    "ROFST.MOD.3": "oos_usec_mod",
    "OFST.1T3.CP": "oos_count_1t3",
    # SDG 4.1.1 learning (minimum proficiency)
    "MATH.PRIMARY": "mpl_math_prim",
    "READ.PRIMARY": "mpl_read_prim",
    "MATH.LOWERSEC": "mpl_math_lsec",
    "READ.LOWERSEC": "mpl_read_lsec",
    # finance
    "XGDP.FSGOV": "edu_exp_gdp",
    "XGOVEXP.IMF": "edu_exp_govshare",
    "XUNIT.GDPCAP.1.FSGOV.FFNTR": "exp_per_prim_gdppc",
    "XUNIT.PPPCONST.1.FSGOV.FFNTR": "exp_per_prim_ppp",
    # teachers / inputs
    "PTRHC.1": "ptr_prim",
    "PTRHC.2": "ptr_lsec",
    "QUTPIS6.1": "qual_teach_prim",
    "NERA.AGM1.CP": "preprim_participation",
    # participation / attainment (OPRI)
    "GER.1": "ger_prim",
    "GER.2": "ger_lsec",
    "GER.3": "ger_usec",
    "GER.5T8": "ger_tert",
    "REPR.1.CP": "repeat_prim",
    "SLE.1T3": "sle_1t3",
    # literacy
    "LR.AG15T24": "lit_youth",
    "LR.AG15T99": "lit_adult",
}

# ---------------------------------------------------------------------------
# World Bank WDI covariates (pulled from api.worldbank.org)
# ---------------------------------------------------------------------------
WDI_INDICATORS = {
    "NY.GDP.PCAP.PP.KD": "gdppc_ppp",
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",
    "SP.POP.TOTL": "population",
    "SP.POP.0014.TO.ZS": "pop_0_14_share",
    "SP.URB.TOTL.IN.ZS": "urban_share",
    "SP.DYN.TFRT.IN": "fertility",
    "SH.DYN.MORT": "u5_mortality",
    "SP.DYN.LE00.IN": "life_exp",
    "EG.ELC.ACCS.ZS": "electricity_access",
    "IT.NET.USER.ZS": "internet_users",
    "SI.POV.DDAY": "poverty_215",
    "HD.HCI.HLOS": "harmonized_test_score",
}
WGI_INDICATORS = {"GOV_WGI_GE.EST": "gov_effectiveness"}  # source 3 (WGI)

# Labels for figures/tables
LABELS = {
    "compl_prim": "Primary completion rate (%)",
    "compl_lsec": "Lower-secondary completion rate (%)",
    "compl_usec": "Upper-secondary completion rate (%)",
    "oos_prim": "Out-of-school rate, primary age (%)",
    "oos_lsec": "Out-of-school rate, lower-sec age (%)",
    "oos_usec": "Out-of-school rate, upper-sec age (%)",
    "mpl_math_lsec": "Min. proficiency in maths, end lower-sec (%)",
    "mpl_read_lsec": "Min. proficiency in reading, end lower-sec (%)",
    "mpl_math_prim": "Min. proficiency in maths, end primary (%)",
    "mpl_read_prim": "Min. proficiency in reading, end primary (%)",
    "edu_exp_gdp": "Gov. education spending (% GDP)",
    "edu_exp_govshare": "Education share of gov. spending (%)",
    "exp_per_prim_gdppc": "Gov. spending per primary pupil (% GDP pc)",
    "ptr_prim": "Pupil-teacher ratio, primary",
    "ptr_lsec": "Pupil-teacher ratio, lower-sec",
    "preprim_participation": "Pre-primary participation, 1 yr before entry (%)",
    "ger_tert": "Tertiary gross enrolment (%)",
    "repeat_prim": "Repetition rate, primary (%)",
    "lit_youth": "Youth literacy (%)",
    "gdppc_ppp": "GDP per capita, PPP (2021 $)",
    "log_gdppc": "log GDP per capita, PPP",
    "urban_share": "Urban population (%)",
    "fertility": "Fertility rate (births/woman)",
    "u5_mortality": "Under-5 mortality (per 1,000)",
    "pop_0_14_share": "Population aged 0-14 (%)",
    "electricity_access": "Access to electricity (%)",
    "internet_users": "Internet users (%)",
    "gov_effectiveness": "Government effectiveness (WGI)",
    "harmonized_test_score": "Harmonized test score (HCI)",
}

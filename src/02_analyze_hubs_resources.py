import json
import pathlib
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

BASE = pathlib.Path("/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/Publishing/Working/India-AI-Quantum-DataCenter-Siting-Sustainability")
RAW = BASE / "data/raw"
PROC = BASE / "data/processed"
CFG = json.loads((BASE / "configs/hubs_config.json").read_text())
HUBS = list(CFG["hubs"].keys())

def stull_wet_bulb(T, RH):
    """Exact empirical wet-bulb temperature (deg C) from Stull (2011, JAMC)."""
    RH = np.clip(RH, 5.0, 99.0)
    return (
        T * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
        + np.arctan(T + RH)
        - np.arctan(RH - 1.676331)
        + 0.00391838 * (RH ** 1.5) * np.arctan(0.023101 * RH)
        - 4.686035
    )

def theil_sen_mk(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 6:
        return np.nan, np.nan
    ts = stats.theilslopes(y[m], x[m])
    _, p = stats.kendalltau(x[m], y[m])
    return float(ts.slope), float(p)

def season_tag(mo):
    if mo in (6, 7, 8, 9): return "JJAS"
    if mo in (10, 11): return "ON"
    if mo in (12, 1, 2): return "DJF"
    return "MAM"

def minmax_norm(s, invert=False):
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    v = (s - lo) / (hi - lo)
    return 1.0 - v if invert else v

def main():
    df = pd.read_csv(RAW / "power/hubs_nasa_power_daily_1981_2025.csv", parse_dates=["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["season"] = df["month"].map(season_tag)
    df["Tw"] = stull_wet_bulb(df["T2M"].values, df["RH2M"].values)
    df["Tw_max"] = stull_wet_bulb(df["T2M_MAX"].values, df["RH2M"].values)
    # Tetens VPD (kPa)
    es = 0.6108 * np.exp(17.27 * df["T2M"].values / (df["T2M"].values + 237.3))
    df["VPD_kPa"] = np.maximum(es * (1.0 - np.clip(df["RH2M"].values, 1, 100) / 100.0), 0.0)
    # Air density (kg/m3) & Wind power density (W/m2)
    T_K = df["T2M"].values + 273.15
    rho = (df["PS"].values * 1000.0) / (287.05 * T_K)
    df["WPD_Wm2"] = 0.5 * rho * (df["WS10M"].values ** 3)
    # Cooling Degree Days
    df["CDD18"] = np.maximum(df["T2M"].values - 18.0, 0.0)
    df["CDD24"] = np.maximum(df["T2M"].values - 24.0, 0.0)
    # Climate-adjusted PUE (1.12 free-cooling floor + chiller penalty above Tw = 15 C)
    df["PUE"] = 1.12 + 0.022 * np.maximum(df["Tw"].values - 12.0, 0.0) + 0.012 * np.maximum(df["T2M_MAX"].values - 30.0, 0.0)
    # Evaporative cooling WUE (L / kWh IT load; low when Tw <= 14 C air-side economizer, rises with VPD & heat)
    df["WUE"] = 0.15 + 0.55 * np.maximum(df["Tw"].values - 12.0, 0.0) / 10.0 + 0.35 * np.maximum(df["VPD_kPa"].values - 0.5, 0.0)

    # Extract UT-CSR GRACE/GRACE-FO RL06.3 local TWSA trend (cm/yr) over +/-0.75 deg around each hub
    grace = xr.open_dataset(CFG["grace_file"])
    g_times = pd.to_datetime(grace["time"].values)
    g_yr = g_times.year + (g_times.dayofyear - 1) / 365.25
    lwe = grace["lwe_thickness"]

    # Climate mode index for lead-lag
    idx_path = pathlib.Path("/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/Publishing/Working/India-Water-Groundwater-Agriculture-JGR/data/raw/indices/monthly_climate_indices.csv")
    idx = pd.read_csv(idx_path)
    idx["date"] = pd.to_datetime(dict(year=idx["year"], month=idx["month"], day=1))
    idx = idx.set_index("date").sort_index()

    hub_rows = []
    sea_rows = []
    ll_rows = []
    for h in HUBS:
        info = CFG["hubs"][h]
        sub = df[df["hub"] == h].copy().sort_values("time")
        # GRACE local TWSA trend
        ts = lwe.sel(lat=slice(info["lat"] - 0.75, info["lat"] + 0.75),
                     lon=slice(info["lon"] - 0.75, info["lon"] + 0.75)).mean(dim=("lat", "lon")).values
        gw_sl, gw_p = theil_sen_mk(g_yr.values.astype(float), ts)

        # Annual aggregations for trends
        ann = sub.groupby("year").agg({
            "T2M": "mean", "T2M_MAX": "mean", "Tw": "mean", "PUE": "mean", "WUE": "mean",
            "CDD18": "sum", "CDD24": "sum", "PRECTOTCORR": "sum", "ALLSKY_SFC_SW_DWN": "mean",
            "WPD_Wm2": "mean", "VPD_kPa": "mean"
        })
        yr_v = ann.index.values.astype(float)
        tw_sl, tw_p = theil_sen_mk(yr_v, ann["Tw"].values)
        pue_sl, _ = theil_sen_mk(yr_v, ann["PUE"].values)
        tmax_sl, tmax_p = theil_sen_mk(yr_v, ann["T2M_MAX"].values)

        # Extreme hazard frequencies
        free_cool_days = float((sub["Tw"] <= 18.0).mean() * 365.25)
        tw24_days = float((sub["Tw"] >= 24.0).mean() * 365.25)
        tw27_days = float((sub["Tw"] >= 27.0).mean() * 365.25)
        tmax40_days = float((sub["T2M_MAX"] >= 40.0).mean() * 365.25)
        rain50_days = float((sub["PRECTOTCORR"] >= 50.0).mean() * 365.25)
        # Compound hazard: High Tw (p90) & Low soil moisture (p10) OR High Tw (p90) & Heavy rain (p95 wet)
        tw_p90 = sub["Tw"].quantile(0.90)
        sm_p10 = sub["GWETROOT"].quantile(0.10)
        p_a = (sub["Tw"] >= tw_p90).mean()
        p_b = (sub["GWETROOT"] <= sm_p10).mean()
        p_ab = ((sub["Tw"] >= tw_p90) & (sub["GWETROOT"] <= sm_p10)).mean()
        rr_heat_dry = float(p_ab / (p_a * p_b)) if (p_a > 0 and p_b > 0) else np.nan
        # Rain+heat humid-flood compound
        p_r = (sub["PRECTOTCORR"] >= 25.0).mean()
        p_ar = ((sub["Tw"] >= tw_p90) & (sub["PRECTOTCORR"] >= 25.0)).mean()
        rr_humid_rain = float(p_ar / (p_a * p_r)) if (p_a > 0 and p_r > 0) else np.nan

        hub_rows.append({
            "hub": h, "zone": info["zone"], "type": info["type"],
            "lat": info["lat"], "lon": info["lon"], "elev_m": info["elev_m"],
            "coastal": int(info["coastal"]), "seismic_zone": info["seismic_zone"],
            "Tmean_C": round(sub["T2M"].mean(), 2),
            "Tmax_mean_C": round(sub["T2M_MAX"].mean(), 2),
            "RH_pct": round(sub["RH2M"].mean(), 1),
            "Tw_mean_C": round(sub["Tw"].mean(), 2),
            "Tw_p95_C": round(sub["Tw"].quantile(0.95), 2),
            "VPD_kPa": round(sub["VPD_kPa"].mean(), 2),
            "free_cool_days": round(free_cool_days, 1),
            "tw24_days": round(tw24_days, 1),
            "tw27_days": round(tw27_days, 1),
            "tmax40_days": round(tmax40_days, 1),
            "rain_ann_mm": round(ann["PRECTOTCORR"].mean(), 0),
            "rain50_days": round(rain50_days, 2),
            "CDD18": round(ann["CDD18"].mean(), 0),
            "PUE_mean": round(sub["PUE"].mean(), 3),
            "WUE_mean": round(sub["WUE"].mean(), 3),
            "Solar_kWh_m2_d": round(sub["ALLSKY_SFC_SW_DWN"].mean(), 2),
            "WPD_Wm2": round(sub["WPD_Wm2"].mean(), 1),
            "TWSA_trend_cm_yr": round(gw_sl, 2),
            "TWSA_p": round(gw_p, 5),
            "Tw_trend_C_dec": round(tw_sl * 10, 3),
            "Tmax_trend_C_dec": round(tmax_sl * 10, 3),
            "PUE_trend_dec": round(pue_sl * 10, 4),
            "RR_heat_dry": round(rr_heat_dry, 2),
            "RR_humid_rain": round(rr_humid_rain, 2),
        })

        # Season x Hub table
        for sea in ["DJF", "MAM", "JJAS", "ON"]:
            ss = sub[sub["season"] == sea]
            sea_rows.append({
                "hub": h, "season": sea,
                "Tw_C": round(ss["Tw"].mean(), 2),
                "PUE": round(ss["PUE"].mean(), 3),
                "WUE": round(ss["WUE"].mean(), 3),
                "Solar": round(ss["ALLSKY_SFC_SW_DWN"].mean(), 2),
                "Rain_mo_mm": round(ss["PRECTOTCORR"].mean() * 30.4, 1),
            })

        # Lead-lag: ENSO (nino34) -> monthly Tw & PUE anomaly (-6 to +6 mo)
        ms = sub.set_index("time")[["Tw", "PUE"]].resample("MS").mean()
        for col in ["Tw", "PUE"]:
            anom = ms[col] - ms.groupby(ms.index.month)[col].transform("mean")
            ms[col + "_anom"] = anom
        ms = ms.join(idx[["nino34", "dmi"]], how="left")
        for lg in range(-6, 7):
            dd = pd.concat([ms["nino34"].shift(lg), ms["Tw_anom"]], axis=1).dropna()
            r, p = stats.pearsonr(dd.iloc[:, 0], dd.iloc[:, 1]) if len(dd) >= 36 else (np.nan, np.nan)
            ll_rows.append({"hub": h, "driver": "ENSO", "lag_months": lg, "r": round(float(r), 4), "p": round(float(p), 5)})

    hd = pd.DataFrame(hub_rows)

    # Composite Suitability Indices (0-100) for AI Hyperscale & Quantum Computing
    cool_s = 0.6 * minmax_norm(hd["PUE_mean"], invert=True) + 0.4 * minmax_norm(hd["free_cool_days"])
    water_s = 0.55 * minmax_norm(hd["TWSA_trend_cm_yr"]) + 0.45 * minmax_norm(hd["WUE_mean"], invert=True)
    re_s = 0.65 * minmax_norm(hd["Solar_kWh_m2_d"]) + 0.35 * minmax_norm(hd["WPD_Wm2"])
    haz_s = 0.45 * minmax_norm(hd["tw27_days"], invert=True) + 0.30 * minmax_norm(hd["rain50_days"], invert=True) + 0.25 * minmax_norm(hd["tmax40_days"], invert=True)
    seis_s = minmax_norm(hd["seismic_zone"], invert=True)
    coast_pen = hd["coastal"].apply(lambda c: 0.70 if c == 1 else 1.0)

    # AI Data Center Suitability (weight cooling + water + RE heavily)
    hd["Score_Cooling"] = (cool_s * 100).round(1)
    hd["Score_Water"] = (water_s * 100).round(1)
    hd["Score_Renewable"] = (re_s * 100).round(1)
    hd["Score_Hazard"] = (haz_s * 100).round(1)
    hd["Score_Seismic"] = (seis_s * 100).round(1)
    hd["AI_Suitability"] = ((0.28 * cool_s + 0.26 * water_s + 0.20 * re_s + 0.18 * haz_s + 0.08 * seis_s) * 100).round(1)
    # Quantum Computing Suitability (extra weight on seismic/vibration stability, non-coastal, cooling, clean power)
    hd["Quantum_Suitability"] = ((0.24 * cool_s + 0.18 * water_s + 0.18 * re_s + 0.14 * haz_s + 0.20 * seis_s + 0.06 * coast_pen) * 100).round(1)

    hd = hd.sort_values("AI_Suitability", ascending=False).reset_index(drop=True)
    hd.to_csv(PROC / "table_hubs_suitability.csv", index=False)
    pd.DataFrame(sea_rows).to_csv(PROC / "table_hubs_seasonal.csv", index=False)
    pd.DataFrame(ll_rows).to_csv(PROC / "table_hubs_enso_leadlag_tw.csv", index=False)

    # ------------------------------------------------------------
    # MULTI-RESOURCE PROJECTIONS (2025-2040): Low / Baseline / High
    # ------------------------------------------------------------
    # Anchored to World Bank India baselines + peer-reviewed AI/Quantum unit intensities
    wb_elec = json.loads((RAW / "wb/elec_kwh_per_capita.json").read_text())[1]
    wb_pop = json.loads((RAW / "wb/population.json").read_text())[1]
    wb_coal = json.loads((RAW / "wb/coal_elec_pct.json").read_text())[1]
    wb_fw = json.loads((RAW / "wb/freshwater_withdrawal_km3.json").read_text())[1]
    wb_ws = json.loads((RAW / "wb/freshwater_stress_pct.json").read_text())[1]

    def wb_series(raw, name):
        return pd.DataFrame([{"year": int(x["date"]), name: float(x["value"])}
                             for x in raw if x["value"] is not None]).sort_values("year")
    wb_df = (wb_series(wb_elec, "elec_kwh_pc")
             .merge(wb_series(wb_pop, "pop"), on="year", how="outer")
             .merge(wb_series(wb_coal, "coal_pct"), on="year", how="outer")
             .merge(wb_series(wb_fw, "fw_km3"), on="year", how="outer")
             .merge(wb_series(wb_ws, "fw_stress_pct"), on="year", how="outer")).sort_values("year")
    wb_df["total_elec_TWh"] = wb_df["elec_kwh_pc"] * wb_df["pop"] / 1e9
    wb_df.to_csv(PROC / "india_wb_resource_baselines.csv", index=False)

    # Average PUE & WUE for Current Existing Hubs vs. Climate-Optimal Green Hubs (top 4 inland/cool)
    cur_hubs = ["Mumbai", "Chennai", "Delhi-NCR", "Kolkata", "Hyderabad", "Pune", "Bengaluru"]
    opt_hubs = ["Leh", "Bengaluru", "Pune", "Hyderabad"]
    pue_bau = float(hd[hd["hub"].isin(cur_hubs)]["PUE_mean"].mean())
    wue_bau = float(hd[hd["hub"].isin(cur_hubs)]["WUE_mean"].mean())
    pue_opt = float(hd[hd["hub"].isin(opt_hubs)]["PUE_mean"].mean())
    wue_opt = float(hd[hd["hub"].isin(opt_hubs)]["WUE_mean"].mean())
    # India 2024 baseline grid intensity: ~72.3% coal -> ~0.71 kg CO2/kWh
    ef_bau_2025 = 0.71  # kg CO2/kWh
    ef_green_2040 = 0.25  # kg CO2/kWh (high solar+wind target)

    # IT Load capacity (GW): 2025 = 1.2 GW (India operational DC baseline)
    years = np.arange(2025, 2041)
    scenarios = {
        "Low":      {"cagr": 0.14, "q_units_2025": 15, "q_cagr": 0.18},
        "Baseline": {"cagr": 0.21, "q_units_2025": 20, "q_cagr": 0.26},
        "High_AI":  {"cagr": 0.29, "q_units_2025": 25, "q_cagr": 0.34},
    }
    proj_rows = []
    for sc, prm in scenarios.items():
        for yr in years:
            t = yr - 2025
            it_gw = 1.2 * ((1.0 + prm["cagr"]) ** t)
            it_twh = it_gw * 8.76  # GW * 8760 h / 1000 = TWh/yr
            # Quantum dilution refrigerators (~20 kW/unit continuous cryo + ~50 L liquid He eq/yr refill)
            q_units = prm["q_units_2025"] * ((1.0 + prm["q_cagr"]) ** t)
            q_twh = q_units * 20.0 * 8760.0 / 1e9  # TWh/yr
            q_he_kl = q_units * 0.05  # kL/yr liquid He makeup (closed-loop)
            # BAU siting & grid
            tot_twh_bau = it_twh * pue_bau + q_twh
            water_bl_bau = it_twh * 1e9 * wue_bau / 1e9  # billion L/yr (= Mm3/yr)
            co2_mt_bau = tot_twh_bau * (ef_bau_2025 * (1.0 - 0.012 * t))  # mild BAU grid decarbonization
            # Climate-optimal siting & decarbonizing RE grid
            tot_twh_opt = it_twh * pue_opt + q_twh
            water_bl_opt = it_twh * 1e9 * wue_opt / 1e9
            ef_opt_t = ef_bau_2025 + (ef_green_2040 - ef_bau_2025) * (t / 15.0)
            co2_mt_opt = tot_twh_opt * ef_opt_t
            # Land footprint: DC campus (~0.08 km2/GW IT) + dedicated solar PV (~18 km2/GW continuous equivalent)
            land_dc_km2 = it_gw * 0.08
            land_pv_km2 = (tot_twh_opt * 0.50) * 1000.0 / (8.76 * 0.22) * 0.015  # 50% dedicated solar at 22% CF, ~0.015 km2/MW
            # Critical hardware metals (cumulative annual demand proxy per GW IT added: copper ~3,500 t/GW, silicon ~180 t/GW)
            cu_kt = it_gw * 3.5
            proj_rows.append({
                "scenario": sc, "year": int(yr),
                "IT_GW": round(it_gw, 2),
                "Elec_TWh_BAU": round(tot_twh_bau, 2),
                "Elec_TWh_Opt": round(tot_twh_opt, 2),
                "Water_BL_BAU": round(water_bl_bau, 1),
                "Water_BL_Opt": round(water_bl_opt, 1),
                "CO2_Mt_BAU": round(co2_mt_bau, 2),
                "CO2_Mt_Opt": round(co2_mt_opt, 2),
                "Quantum_Units": round(q_units, 0),
                "Quantum_He_kL": round(q_he_kl, 2),
                "Land_DC_km2": round(land_dc_km2, 2),
                "Land_PV_km2": round(land_pv_km2, 1),
                "Copper_kt": round(cu_kt, 1),
            })
    proj = pd.DataFrame(proj_rows)
    proj.to_csv(PROC / "table_resource_projections_2025_2040.csv", index=False)

    print("=== TOP & BOTTOM HUB SUITABILITY (1981-2025; GRACE 2002-2026) ===")
    print(hd[["hub", "Tmean_C", "Tw_mean_C", "free_cool_days", "PUE_mean", "WUE_mean", "Solar_kWh_m2_d", "TWSA_trend_cm_yr", "AI_Suitability", "Quantum_Suitability"]].to_string(index=False))
    print("\n=== RESOURCE PROJECTIONS 2025 vs 2040 ===")
    print(proj[proj["year"].isin([2025, 2030, 2035, 2040])][["scenario", "year", "IT_GW", "Elec_TWh_BAU", "Elec_TWh_Opt", "Water_BL_BAU", "Water_BL_Opt", "CO2_Mt_BAU", "CO2_Mt_Opt", "Quantum_Units"]].to_string(index=False))

    summary = {
        "n_hubs": len(HUBS),
        "power_years": "1981-2025",
        "pue_bau": round(pue_bau, 3), "pue_opt": round(pue_opt, 3),
        "wue_bau": round(wue_bau, 3), "wue_opt": round(wue_opt, 3),
        "top_ai_hub": hd.iloc[0]["hub"], "top_ai_score": float(hd.iloc[0]["AI_Suitability"]),
        "bottom_ai_hub": hd.iloc[-1]["hub"], "bottom_ai_score": float(hd.iloc[-1]["AI_Suitability"]),
        "top_quantum_hub": hd.sort_values("Quantum_Suitability", ascending=False).iloc[0]["hub"],
        "india_2024_elec_TWh": round(float(wb_df.dropna(subset=["total_elec_TWh"]).iloc[-1]["total_elec_TWh"]), 1),
        "india_2022_fw_stress_pct": round(float(wb_df.dropna(subset=["fw_stress_pct"]).iloc[-1]["fw_stress_pct"]), 1),
    }
    (PROC / "paper6_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved paper6_summary.json:", summary)

if __name__ == "__main__":
    main()

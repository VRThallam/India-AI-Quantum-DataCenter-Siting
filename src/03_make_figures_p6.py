import json
import pathlib
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.crs as ccrs
import cartopy.feature as cfeature

BASE = pathlib.Path("/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/Publishing/Working/India-AI-Quantum-DataCenter-Siting-Sustainability")
PROC = BASE / "data/processed"
FIGS = BASE / "figures"
CFG = json.loads((BASE / "configs/hubs_config.json").read_text())
GRACE_TREND = "/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/Publishing/Working/India-Water-Groundwater-Agriculture-JGR/data/processed/grace_india_trend_map.nc"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

def clean_save(fig, name):
    out = FIGS / f"{name}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", metadata={"Title": name, "Author": "VT"})
    plt.close(fig)
    print(f"[FIG] Saved {out.name} ({out.stat().st_size/1e3:.0f} KB)")

def contrast_color(val, vmin, vmax, cmap_name):
    cmap = matplotlib.colormaps[cmap_name]
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax) if (vmin < 0 < vmax) else plt.Normalize(vmin, vmax)
    r, g, b, _ = cmap(norm(val))
    return "#111111" if (0.299*r + 0.587*g + 0.114*b) > 0.55 else "#ffffff"

def fig1_map_hubs():
    hd = pd.read_csv(PROC / "table_hubs_suitability.csv")
    ds = xr.open_dataset(GRACE_TREND)
    tr = ds["twsa_trend_cm_yr"]

    fig = plt.figure(figsize=(11.4, 5.4))
    gs = gridspec.GridSpec(1, 2, wspace=0.18, width_ratios=[1.12, 1.0])

    # (a) Map with GRACE TWSA trend + 12 hubs colored by AI Suitability
    ax1 = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
    ax1.set_extent([67, 97, 6.5, 36.5], crs=ccrs.PlateCarree())
    ax1.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#222222")
    ax1.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.45, edgecolor="#444444")
    ax1.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef3f8", zorder=0)
    gl = ax1.gridlines(draw_labels=True, linewidth=0.35, color="#999999", alpha=0.5, linestyle="--")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 7.5}; gl.ylabel_style = {"size": 7.5}

    norm = TwoSlopeNorm(vmin=-4.5, vcenter=0.0, vmax=2.0)
    im = ax1.pcolormesh(tr.lon, tr.lat, tr.values, cmap="RdBu", norm=norm, transform=ccrs.PlateCarree(), shading="auto", alpha=0.82)
    offsets = {
        "Mumbai": (-2.6, 0.2), "Pune": (0.8, -0.4), "Hyderabad": (0.9, 0.1), "Bengaluru": (-2.9, -0.3),
        "Chennai": (0.9, -0.3), "Delhi-NCR": (0.9, 0.2), "Kolkata": (-2.3, 0.6), "Ahmedabad": (-2.8, 0.4),
        "Visakhapatnam": (0.9, 0.2), "Nagpur": (0.8, 0.4), "Kochi": (-3.0, 0.7), "Leh": (0.9, -0.2),
    }
    for _, r in hd.iterrows():
        mk = "^" if r["hub"] == "Leh" else "o"
        ax1.scatter(r["lon"], r["lat"], s=68, marker=mk, c=r["AI_Suitability"], cmap="viridis", vmin=30, vmax=78,
                    edgecolors="#111111", linewidths=0.85, transform=ccrs.PlateCarree(), zorder=6)
        dx, dy = offsets.get(r["hub"], (0.6, 0.2))
        ax1.text(r["lon"] + dx, r["lat"] + dy, r["hub"], fontsize=6.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.78),
                 transform=ccrs.PlateCarree(), zorder=7)
    ax1.set_title("(a) 12 India tech hubs over GRACE TWSA trend (2002-2026)", pad=8)
    cb1 = inset_axes(ax1, width="82%", height="4.0%", loc="lower center", bbox_to_anchor=(0, 0.055, 1, 1), bbox_transform=ax1.transAxes, borderpad=0.3)
    c1 = plt.colorbar(im, cax=cb1, orientation="horizontal", extend="both")
    c1.ax.xaxis.set_label_position("top")
    c1.set_label("GRACE TWSA trend (cm yr$^{-1}$)", fontsize=7.6, labelpad=2.0, fontweight="bold")
    c1.ax.tick_params(labelsize=7.0)

    # (b) Ranked AI vs Quantum suitability horizontal bar
    ax2 = fig.add_subplot(gs[1])
    y = np.arange(len(hd))[::-1]
    h = 0.36
    ax2.barh(y + h/2, hd["AI_Suitability"], h, color="#2166ac", edgecolor="#111111", linewidth=0.5, label="AI Hyperscale DC")
    ax2.barh(y - h/2, hd["Quantum_Suitability"], h, color="#762a83", edgecolor="#111111", linewidth=0.5, label="Quantum Computing")
    ax2.set_yticks(y); ax2.set_yticklabels(hd["hub"], fontsize=8.3, fontweight="bold")
    ax2.set_xlim(0, 88)
    ax2.set_xlabel("Composite Suitability Score (0-100)")
    ax2.set_title("(b) AI vs. Quantum hub suitability ranking", pad=8)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    for yi, ai, qm in zip(y, hd["AI_Suitability"], hd["Quantum_Suitability"]):
        ax2.text(ai + 0.8, yi + h/2, f"{ai:.1f}", va="center", fontsize=6.6, color="#0d3b66")
        ax2.text(qm + 0.8, yi - h/2, f"{qm:.1f}", va="center", fontsize=6.6, color="#4a148c")

    clean_save(fig, "fig1_hubs_grace_suitability")

def fig2_cooling_pue_wue():
    hd = pd.read_csv(PROC / "table_hubs_suitability.csv").sort_values("Tw_mean_C")
    x = np.arange(len(hd))
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    fig.subplots_adjust(hspace=0.40, wspace=0.24)

    # (a) Tw mean vs p95
    ax = axes[0, 0]
    w = 0.36
    ax.bar(x - w/2, hd["Tw_mean_C"], w, color="#4393c3", edgecolor="#111111", linewidth=0.5, label="Mean T$_w$")
    ax.bar(x + w/2, hd["Tw_p95_C"], w, color="#d6604d", edgecolor="#111111", linewidth=0.5, label="95th pct. T$_w$")
    ax.axhline(24.0, color="#7f0000", linestyle="--", linewidth=0.9, label="ASHRAE stress (24$^\\circ$C)")
    ax.set_xticks(x); ax.set_xticklabels(hd["hub"], rotation=32, ha="right")
    ax.set_ylabel("Wet-bulb temperature ($^\\circ$C)")
    ax.set_title("(a) Mean and extreme (p95) wet-bulb temperature")
    ax.legend(frameon=False, fontsize=7.3, loc="lower right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (b) Free-cooling days vs Tw >= 27 days
    ax = axes[0, 1]
    ax.bar(x - 0.19, hd["free_cool_days"], 0.36, color="#1b7837", edgecolor="#111111", linewidth=0.5, label="Free cooling (T$_w$ ≤ 18$^\\circ$C)")
    ax.set_xticks(x); ax.set_xticklabels(hd["hub"], rotation=32, ha="right")
    ax.set_ylabel("Free-cooling days yr$^{-1}$", color="#1b7837")
    ax.set_title("(b) Economizer viability vs. humid-heat days")
    ax2 = ax.twinx()
    ax2.plot(x + 0.19, hd["tw27_days"], "o-", color="#b2182b", linewidth=1.4, markersize=4.5, label="High heat-humidity (T$_w$ ≥ 27$^\\circ$C)")
    ax2.set_ylabel("Days yr$^{-1}$ (T$_w$ ≥ 27$^\\circ$C)", color="#b2182b")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, frameon=False, fontsize=7.2, loc="upper center")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (c) Climate-adjusted PUE
    ax = axes[1, 0]
    cols_p = ["#1a9850" if v < 1.32 else "#fc8d59" if v < 1.39 else "#b2182b" for v in hd["PUE_mean"]]
    ax.bar(x, hd["PUE_mean"], 0.56, color=cols_p, edgecolor="#111111", linewidth=0.5)
    ax.set_ylim(1.05, 1.48)
    ax.set_xticks(x); ax.set_xticklabels(hd["hub"], rotation=32, ha="right")
    ax.set_ylabel("Climate-adjusted PUE")
    ax.set_title("(c) Mean annual PUE (1981-2025)")
    for xi, v in zip(x, hd["PUE_mean"]):
        ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=6.9, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (d) Evaporative WUE
    ax = axes[1, 1]
    cols_w = ["#2166ac" if v < 0.75 else "#fdae61" if v < 0.98 else "#b2182b" for v in hd["WUE_mean"]]
    ax.bar(x, hd["WUE_mean"], 0.56, color=cols_w, edgecolor="#111111", linewidth=0.5)
    ax.set_ylim(0, 1.28)
    ax.set_xticks(x); ax.set_xticklabels(hd["hub"], rotation=32, ha="right")
    ax.set_ylabel("Evaporative WUE (L kWh$^{-1}$)")
    ax.set_title("(d) Mean annual cooling-water intensity (WUE)")
    for xi, v in zip(x, hd["WUE_mean"]):
        ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", fontsize=6.9, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    clean_save(fig, "fig2_cooling_pue_wue")

def fig3_seasonal_hubs():
    hs = pd.read_csv(PROC / "table_hubs_seasonal.csv")
    hd = pd.read_csv(PROC / "table_hubs_suitability.csv")
    hub_order = hd["hub"].tolist()
    sea_order = ["DJF", "MAM", "JJAS", "ON"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.subplots_adjust(hspace=0.32, wspace=0.50)
    specs = [
        (axes[0, 0], "Tw_C", "YlOrRd", -12, 28, "T$_w$ ($^\\circ$C)", "(a) Hub x Season Wet-bulb T$_w$ ($^\\circ$C)", ".1f"),
        (axes[0, 1], "PUE", "RdYlGn_r", 1.12, 1.56, "PUE", "(b) Hub x Season PUE penalty", ".2f"),
        (axes[1, 0], "WUE", "PuBu", 0.1, 1.75, "WUE (L kWh$^{-1}$)", "(c) Hub x Season WUE (L kWh$^{-1}$)", ".2f"),
        (axes[1, 1], "Solar", "YlOrBr", 3.0, 7.2, "kWh m$^{-2}$ d$^{-1}$", "(d) Hub x Season Solar PV potential", ".2f"),
    ]
    for ax, col, cmap, vmin, vmax, lbl, title, fmt in specs:
        piv = hs.pivot(index="hub", columns="season", values=col).loc[hub_order, sea_order]
        im = ax.imshow(piv.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels(sea_order)
        ax.set_yticks(range(len(hub_order))); ax.set_yticklabels(hub_order, fontsize=7.8)
        ax.set_title(title, pad=6)
        for i in range(len(hub_order)):
            for j in range(4):
                v = piv.values[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.9,
                        color=contrast_color(v, vmin, vmax, cmap), fontweight="bold")
        cb = inset_axes(ax, width="4%", height="88%", loc="center right",
                        bbox_to_anchor=(0.08, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
        c = plt.colorbar(im, cax=cb)
        c.ax.tick_params(labelsize=7.0)
        c.set_label(lbl, fontsize=7.4)
    clean_save(fig, "fig3_seasonal_hubs_heatmaps")

def fig4_multicriteria_pillars():
    hd = pd.read_csv(PROC / "table_hubs_suitability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(wspace=0.40)

    # (a) 5-pillar score heatmap
    cols = ["Score_Cooling", "Score_Water", "Score_Renewable", "Score_Hazard", "Score_Seismic"]
    clbls = ["Cooling\n(PUE/Free)", "Water\n(GRACE/WUE)", "Renewable\n(Solar/Wind)", "Hazard\nResilience", "Seismic\nStability"]
    ax = axes[0]
    im = ax.imshow(hd[cols].values, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(clbls, fontsize=7.8)
    ax.set_yticks(range(len(hd))); ax.set_yticklabels(hd["hub"], fontsize=8.1)
    ax.set_title("(a) Five-pillar normalized suitability scores (0-100)")
    for i in range(len(hd)):
        for j in range(5):
            v = hd[cols].values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.0,
                    color="#111111" if v > 62 else "#ffffff", fontweight="bold")
    cb = inset_axes(ax, width="3.5%", height="88%", loc="center right",
                    bbox_to_anchor=(0.075, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    c = plt.colorbar(im, cax=cb)
    c.ax.tick_params(labelsize=7.0)
    c.set_label("Score", fontsize=7.4)

    # (b) AI vs Quantum scatter
    ax = axes[1]
    sc = ax.scatter(hd["AI_Suitability"], hd["Quantum_Suitability"], s=85, c=hd["TWSA_trend_cm_yr"],
                    cmap="RdBu", norm=TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=1.0), edgecolors="#111111", linewidths=0.8)
    ax.plot([28, 78], [28, 78], "--", color="#666666", linewidth=0.9, label="Equal score")
    for _, r in hd.iterrows():
        dx = -1.2 if r["hub"] in ("Leh", "Ahmedabad", "Mumbai") else 1.0
        dy = -2.4 if r["hub"] in ("Chennai", "Pune", "Visakhapatnam") else 1.0
        ax.text(r["AI_Suitability"] + dx, r["Quantum_Suitability"] + dy, r["hub"], fontsize=6.9, fontweight="bold",
                ha="right" if dx < 0 else "left")
    ax.set_xlabel("AI Hyperscale Suitability (0-100)")
    ax.set_ylabel("Quantum Computing Suitability (0-100)")
    ax.set_xlim(27, 81); ax.set_ylim(27, 81)
    ax.set_title("(b) AI vs. Quantum siting trade-off")
    ax.grid(alpha=0.25, linestyle="--")
    c2 = plt.colorbar(sc, ax=ax, shrink=0.84, pad=0.03)
    c2.set_label("GRACE TWSA trend (cm yr$^{-1}$)", fontsize=7.6)
    clean_save(fig, "fig4_multicriteria_tradeoff")

def fig5_hazards_re_leadlag():
    hd = pd.read_csv(PROC / "table_hubs_suitability.csv")
    ll = pd.read_csv(PROC / "table_hubs_enso_leadlag_tw.csv")
    x = np.arange(len(hd))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # (a) Solar vs Wind Power Density
    ax = axes[0]
    sc = ax.scatter(hd["Solar_kWh_m2_d"], hd["WPD_Wm2"], s=78, c=hd["elev_m"], cmap="cividis", edgecolors="#111111", linewidths=0.7)
    for _, r in hd.iterrows():
        ax.text(r["Solar_kWh_m2_d"] + 0.02, r["WPD_Wm2"] + 1.8, r["hub"], fontsize=6.4)
    ax.set_xlabel("Solar irradiance (kWh m$^{-2}$ d$^{-1}$)")
    ax.set_ylabel("Wind power density (W m$^{-2}$)")
    ax.set_title("(a) Clean energy potential")
    ax.grid(alpha=0.25, linestyle="--")

    # (b) Extreme hazards
    ax = axes[1]
    w = 0.36
    ax.bar(x - w/2, hd["tmax40_days"], w, color="#d73027", edgecolor="#111111", linewidth=0.5, label="T$_{max}$ ≥ 40$^\\circ$C d/yr")
    ax.bar(x + w/2, hd["rain50_days"] * 10, w, color="#2171b5", edgecolor="#111111", linewidth=0.5, label="Rain ≥ 50 mm d/yr (×10)")
    ax.set_xticks(x); ax.set_xticklabels(hd["hub"], rotation=38, ha="right", fontsize=7.0)
    ax.set_ylabel("Annual hazard metric")
    ax.set_title("(b) Extreme heat & heavy rain days")
    ax.legend(frameon=False, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (c) ENSO -> Tw bidirectional lead-lag (-6 to +6 mo)
    ax = axes[2]
    for hn, col, fmt in [("Chennai", "#b2182b", "o-"), ("Hyderabad", "#2166ac", "s-"),
                         ("Bengaluru", "#1b7837", "^-"), ("Delhi-NCR", "#762a83", "d--"),
                         ("Leh", "#4d4d4d", "v:")]:
        dd = ll[ll["hub"] == hn].sort_values("lag_months")
        ax.plot(dd["lag_months"], dd["r"], fmt, color=col, linewidth=1.35, markersize=3.8, label=hn)
    ax.axvline(0, color="#333333", linestyle=":", linewidth=0.8)
    ax.axhline(0, color="#333333", linewidth=0.6)
    ax.set_xlim(-6.2, 6.2); ax.set_xticks(range(-6, 7, 2))
    ax.set_xlabel("Lag (mo; + = ENSO leads T$_w$)")
    ax.set_ylabel("Pearson r (ENSO vs. T$_w$)")
    ax.set_title("(c) ENSO lead-lag on hub T$_w$")
    ax.legend(frameon=False, fontsize=6.9, ncol=2, loc="upper left")
    ax.grid(alpha=0.25, linestyle="--")

    clean_save(fig, "fig5_renewables_hazards_leadlag")

def fig6_wb_baselines():
    wb = pd.read_csv(PROC / "india_wb_resource_baselines.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    fig.subplots_adjust(wspace=0.28)

    ax = axes[0]
    e = wb.dropna(subset=["total_elec_TWh"])
    ax.plot(e["year"], e["total_elec_TWh"], "o-", color="#2166ac", linewidth=1.8, markersize=3)
    ax.set_title("(a) India total electricity use")
    ax.set_ylabel("Electricity (TWh yr$^{-1}$)"); ax.set_xlabel("Year")
    ax.grid(alpha=0.25, linestyle="--")

    ax = axes[1]
    c = wb.dropna(subset=["coal_pct"])
    ax.plot(c["year"], c["coal_pct"], "s-", color="#4d4d4d", linewidth=1.8, markersize=3)
    ax.set_ylim(55, 82)
    ax.set_title("(b) Coal share of electricity")
    ax.set_ylabel("Coal share (%)"); ax.set_xlabel("Year")
    ax.grid(alpha=0.25, linestyle="--")

    ax = axes[2]
    f = wb.dropna(subset=["fw_km3", "fw_stress_pct"])
    ax.plot(f["year"], f["fw_km3"], "o-", color="#1b7837", linewidth=1.7, markersize=2.8, label="Withdrawal (km$^3$)")
    ax.set_ylabel("Freshwater withdrawal (km$^3$ yr$^{-1}$)", color="#1b7837")
    ax.set_xlabel("Year")
    ax2 = ax.twinx()
    ax2.plot(f["year"], f["fw_stress_pct"], "d--", color="#b2182b", linewidth=1.5, markersize=2.6, label="Water stress (%)")
    ax2.set_ylabel("Water stress (%)", color="#b2182b")
    ax.set_title("(c) India freshwater stress")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, frameon=False, fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25, linestyle="--")
    clean_save(fig, "fig6_india_wb_baselines")

def fig7_resource_projections():
    pr = pd.read_csv(PROC / "table_resource_projections_2025_2040.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.28)
    sc_cols = {"Low": "#1b7837", "Baseline": "#2166ac", "High_AI": "#b2182b"}

    panels = [
        (axes[0], "Elec_TWh_BAU", "Elec_TWh_Opt", "Electricity (TWh yr$^{-1}$)", "(a) AI & DC electricity demand"),
        (axes[1], "Water_BL_BAU", "Water_BL_Opt", "Water (billion L yr$^{-1}$)", "(b) Cooling water consumption"),
        (axes[2], "CO2_Mt_BAU", "CO2_Mt_Opt", "Emissions (Mt CO$_2$ yr$^{-1}$)", "(c) Carbon emissions (BAU vs. Opt+RE)"),
    ]
    for ax, c_bau, c_opt, ylbl, title in panels:
        for sc, col in sc_cols.items():
            dd = pr[pr["scenario"] == sc].sort_values("year")
            ax.plot(dd["year"], dd[c_bau], "-", color=col, linewidth=1.8, label=f"{sc} (BAU)")
            ax.plot(dd["year"], dd[c_opt], "--", color=col, linewidth=1.3, alpha=0.85, label=f"{sc} (Opt)")
            ax.fill_between(dd["year"], dd[c_opt], dd[c_bau], color=col, alpha=0.10)
        ax.set_xlabel("Year"); ax.set_ylabel(ylbl)
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--")
    axes[0].legend(frameon=False, fontsize=6.6, ncol=2, loc="upper left")
    clean_save(fig, "fig7_resource_projections_2025_2040")

def fig8_quantum_land_minerals():
    pr = pd.read_csv(PROC / "table_resource_projections_2025_2040.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    fig.subplots_adjust(wspace=0.28)
    sc_cols = {"Low": "#1b7837", "Baseline": "#2166ac", "High_AI": "#b2182b"}

    for ax, col, ylbl, title in [
        (axes[0], "Quantum_Units", "Cryogenic units", "(a) Quantum dilution refrigerators"),
        (axes[1], "Quantum_He_kL", "Helium makeup (kL yr$^{-1}$)", "(b) Closed-loop Helium demand"),
        (axes[2], "Land_PV_km2", "Dedicated solar PV (km$^2$)", "(c) Solar land footprint (50% share)"),
    ]:
        for sc, c in sc_cols.items():
            dd = pr[pr["scenario"] == sc].sort_values("year")
            ax.plot(dd["year"], dd[col], "o-", color=c, linewidth=1.7, markersize=2.6, label=sc)
        ax.set_xlabel("Year"); ax.set_ylabel(ylbl)
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--")
    axes[0].legend(frameon=False, fontsize=7.6, loc="upper left")
    clean_save(fig, "fig8_quantum_land_minerals")

if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    fig1_map_hubs()
    fig2_cooling_pue_wue()
    fig3_seasonal_hubs()
    fig4_multicriteria_pillars()
    fig5_hazards_re_leadlag()
    fig6_wb_baselines()
    fig7_resource_projections()
    fig8_quantum_land_minerals()
    print("ALL 8 PAPER 6 FIGURES GENERATED.")

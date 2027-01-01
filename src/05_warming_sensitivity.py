import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

BASE = pathlib.Path("/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/Publishing/Working/India-AI-Quantum-DataCenter-Siting-Sustainability")
RAW = BASE / "data/raw"
PROC = BASE / "data/processed"
FIGS = BASE / "figures"
CFG = json.loads((BASE / "configs/hubs_config.json").read_text())
HUBS = list(CFG["hubs"].keys())

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

def stull_wet_bulb(T, RH):
    RH = np.clip(RH, 5.0, 99.0)
    return (
        T * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
        + np.arctan(T + RH)
        - np.arctan(RH - 1.676331)
        + 0.00391838 * (RH ** 1.5) * np.arctan(0.023101 * RH)
        - 4.686035
    )

def main():
    df = pd.read_csv(RAW / "power/hubs_nasa_power_daily_1981_2025.csv", parse_dates=["time"])
    deltas = [0.0, 1.5, 2.0, 3.0, 4.0]  # C-C constant-RH warming perturbation (deg C)
    rows = []
    for h in HUBS:
        sub = df[df["hub"] == h]
        t = sub["T2M"].values
        tx = sub["T2M_MAX"].values
        rh = sub["RH2M"].values
        for dT in deltas:
            t_p = t + dT
            tx_p = tx + dT
            tw_p = stull_wet_bulb(t_p, rh)
            es_p = 0.6108 * np.exp(17.27 * t_p / (t_p + 237.3))
            vpd_p = np.maximum(es_p * (1.0 - np.clip(rh, 1, 100) / 100.0), 0.0)
            pue = 1.12 + 0.022 * np.maximum(tw_p - 12.0, 0.0) + 0.012 * np.maximum(tx_p - 30.0, 0.0)
            wue = 0.15 + 0.55 * np.maximum(tw_p - 12.0, 0.0) / 10.0 + 0.35 * np.maximum(vpd_p - 0.5, 0.0)
            rows.append({
                "hub": h, "dT_C": dT,
                "Tw_mean_C": round(float(tw_p.mean()), 2),
                "free_cool_days": round(float((tw_p <= 18.0).mean() * 365.25), 1),
                "tw27_days": round(float((tw_p >= 27.0).mean() * 365.25), 1),
                "tw30_days": round(float((tw_p >= 30.0).mean() * 365.25), 2),
                "PUE": round(float(pue.mean()), 3),
                "WUE": round(float(wue.mean()), 3),
            })
    ws = pd.DataFrame(rows)
    ws.to_csv(PROC / "table_warming_sensitivity.csv", index=False)

    # Critical mineral / embodied hardware matrix for 2025-2040 Baseline & High AI
    pr = pd.read_csv(PROC / "table_resource_projections_2025_2040.csv")
    # Peer-reviewed approximate intensity per GW IT capacity:
    # Copper: 3,500 t/GW, Aluminum: 1,800 t/GW, Silicon (wafers/chips): 180 t/GW,
    # Lithium (LFP UPS ~2 MWh/MW -> ~200 t Li/GW), Rare earths (Nd/Dy magnets/coolers): 18 t/GW
    min_rows = []
    for sc in ["Low", "Baseline", "High_AI"]:
        r40 = pr[(pr["scenario"] == sc) & (pr["year"] == 2040)].iloc[0]
        gw = r40["IT_GW"]
        min_rows.append({
            "scenario": sc, "IT_GW_2040": round(gw, 2),
            "Copper_kt": round(gw * 3.5, 1),
            "Aluminum_kt": round(gw * 1.8, 1),
            "Silicon_kt": round(gw * 0.18, 2),
            "Lithium_kt": round(gw * 0.20, 2),
            "RareEarths_t": round(gw * 18.0, 0),
            "DC_Campus_km2": round(gw * 0.08, 2),
            "Solar_PV_km2": round(float(r40["Land_PV_km2"]), 1),
            "Quantum_He_kL_yr": round(float(r40["Quantum_He_kL"]), 1),
        })
    mdf = pd.DataFrame(min_rows)
    mdf.to_csv(PROC / "table_critical_minerals_2040.csv", index=False)

    print("=== WARMING SENSITIVITY (+0 vs +2 vs +3 C, constant RH) ===")
    pv = ws[ws["dT_C"].isin([0.0, 2.0, 3.0])].pivot(index="hub", columns="dT_C", values=["free_cool_days", "tw27_days", "PUE", "WUE"])
    print(pv.loc[HUBS].to_string())
    print("\n=== CRITICAL MINERALS & INFRASTRUCTURE FOOTPRINT (2040) ===")
    print(mdf.to_string(index=False))

    # Plot sleek 3-panel Fig. 9: Warming-scenario stress test across 12 hubs
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.9))
    fig.subplots_adjust(wspace=0.66)
    piv_fc = ws.pivot(index="hub", columns="dT_C", values="free_cool_days").loc[HUBS, deltas]
    piv_t27 = ws.pivot(index="hub", columns="dT_C", values="tw27_days").loc[HUBS, deltas]
    piv_pue = ws.pivot(index="hub", columns="dT_C", values="PUE").loc[HUBS, deltas]
    xl = [f"+{d:.1f}°C" if d > 0 else "Base" for d in deltas]

    panels = [
        (axes[0], piv_fc, "YlGn", 0, 365, "Free-cooling d yr$^{-1}$", "(a) Economizer loss (T$_w$ ≤ 18°C)", ".0f"),
        (axes[1], piv_t27, "YlOrRd", 0, 240, "Extreme humid-heat d yr$^{-1}$", "(b) Humid-heat surge (T$_w$ ≥ 27°C)", ".0f"),
        (axes[2], piv_pue, "RdYlGn_r", 1.12, 1.62, "PUE", "(c) Cooling PUE escalation", ".2f"),
    ]
    for ax, piv, cmap, vmin, vmax, lbl, title, fmt in panels:
        im = ax.imshow(piv.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(deltas))); ax.set_xticklabels(xl, fontsize=7.6)
        ax.set_yticks(range(len(HUBS))); ax.set_yticklabels(HUBS, fontsize=7.8)
        ax.set_title(title, pad=6)
        for i in range(len(HUBS)):
            for j in range(len(deltas)):
                v = piv.values[i, j]
                r, g, b, _ = matplotlib.colormaps[cmap](plt.Normalize(vmin, vmax)(v))
                tc = "#111111" if (0.299*r + 0.587*g + 0.114*b) > 0.55 else "#ffffff"
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.6, color=tc, fontweight="bold")
        cb = inset_axes(ax, width="4%", height="88%", loc="center right",
                        bbox_to_anchor=(0.09, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
        c = plt.colorbar(im, cax=cb)
        c.ax.tick_params(labelsize=6.9)
        c.set_label(lbl, fontsize=7.2)

    out = FIGS / "fig9_warming_stress_test.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", metadata={"Title": "Warming scenario stress test", "Author": "VT"})
    plt.close(fig)
    print(f"[FIG] Saved {out.name} ({out.stat().st_size/1e3:.0f} KB)")

if __name__ == "__main__":
    main()

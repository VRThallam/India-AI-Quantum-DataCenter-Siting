# Environmental Suitability, Hazard Hotspots, and Multi-Resource Projections for AI, Quantum Computing, and Data Centers in India (1981-2040)

Reproducible analysis code, hub configurations, and derived summary tables integrating 45 years of daily NASA POWER meteorology (1981-2025), UT-CSR GRACE/GRACE-FO RL06.3 mascons (2002-2026), World Bank WDI baselines (1975-2024), and NOAA CPC/PSL climate indices.

## Repository Structure
- `configs/hubs_config.json` - 12 candidate Indian hub coordinates, elevation, coastal flag, and BIS seismic zones.
- `src/02_analyze_hubs_resources.py` - Wet-bulb (Stull 2011), PUE/WUE, renewable potentials, GRACE extraction, multi-criteria AI/quantum suitability scoring, and 2025-2040 multi-resource projections.
- `src/03_make_figures_p6.py` - Generation of Figures 1-8 (300 dpi).
- `results_summary/` - Compact derived CSV/JSON tables supporting Tables 1-2 and S1-S2.

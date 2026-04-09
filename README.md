# Carbon Capture Trading Cluster — Digital Twin

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

An **Agent-Based Model (ABM)** of an industrial cluster undergoing a phase
transition toward carbon capture adoption, framed within **Complexity Science**
and **Self-Organized Criticality (SOC)** theory.

> *"Industrial plants in a geographic cluster decide to invest in carbon capture
> or buy carbon credits based on a carbon tax agent's behaviour. We observe the
> phase transition toward a green cluster."*

---

## 🔬 Scientific Framework

| Complexity Concept | Model Realisation |
|---|---|
| **Noise** | Stochastic carbon tax shocks + heterogeneous decision thresholds |
| **Connectivity** | k-nearest-neighbour spatial network (k = 2, 4, 6, 8) |
| **Avalanche** | Burst of simultaneous CC adoptions per time step |
| **SOC** | Power-law P(s) ~ s^{-α} without parameter tuning |
| **Phase Transition** | S-curve from 0% → 100% green cluster |

---

## 📁 Repository Structure

```
carbon_capture_project/
├── src/
│   └── simulation.py          # Main ABM simulation
├── results/
│   ├── fig1_overview.png      # System overview (4-panel)
│   ├── fig2_avalanche_dist.png # Power-law distribution
│   ├── fig3_connectivity.png  # Connectivity sweep
│   └── fig4_spatial.png       # Spatial snapshots
├── latex/
│   ├── main.tex               # Full LaTeX manuscript
│   └── main.pdf               # Compiled PDF report
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/carbon-capture-cluster.git
cd carbon-capture-cluster

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the simulation
python src/simulation.py
```

Results (figures + statistics) are saved to `results/`.

---

## 🧪 Model Details

### Agents

**Plant Agent** (×100):
- State: `green` ∈ {0, 1} — irreversible
- Emissions: Uniform(0.5, 2.0) Mt CO₂/yr
- CC capital cost: Normal(80, 20) $M
- Personal threshold: heterogeneous

**Carbon Tax Policy Agent** (×1):
```
τ_t = τ_{t-1} + Δτ + ξ_t,   ξ_t ~ N(0, σ_τ²)
```

### Decision Rule

```
F_i = (emissions × credit_price - CC_cost/10)   # economic
    + α × neighbour_green_fraction × 100         # social
    + (tax - threshold)                           # policy
→ adopt if F_i + N(0, σ_θ) > 0
```

### Avalanche Detection

An avalanche of size *s* = number of plants that adopt in a single time step.

---

## 📊 Key Results

| Metric | Value |
|---|---|
| Final green fraction | 100% |
| Total avalanche events | ~12 (single run) / ~118 (ensemble) |
| Max avalanche size | 85–86 plants |
| Power-law exponent α | 0.65 |
| Phase transition step | ~t = 1200 |

---

## 📄 Report

The full journal-style manuscript is in `latex/main.pdf`.
Compile locally with:
```bash
cd latex
pdflatex main.tex && pdflatex main.tex
```

---

## 🤝 Acknowledgements

AI assistance (Claude, Anthropic) was used for code generation and LaTeX
formatting. All scientific design and interpretation are the author's own.

---

## 📜 License

MIT — see [LICENSE](LICENSE).

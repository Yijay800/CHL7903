"""
Carbon Capture Trading Cluster - Agent-Based Model
===================================================
Models industrial plants in a geographic cluster as agents that
decide to invest in carbon capture (CC) or buy carbon credits
based on a dynamic carbon tax policy agent.

Complexity Science Framework:
  - Noise:         stochastic fluctuations in tax, profit, and decisions
  - Connectivity:  spatial network topology (k-nearest neighbors)
  - Avalanche:     cascade of green adoptions triggered by tax shocks

Author: Student Project (AI-assisted)
Date:   April 2026
"""

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from scipy import stats
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────
#  PARAMETERS
# ─────────────────────────────────────────────────────────
RNG_SEED       = 42
N_PLANTS       = 100        # number of industrial plant agents
N_STEPS        = 2000       # time steps per run
GRID_SIZE      = 10         # sqrt(N_PLANTS) — spatial layout
K_NEIGHBORS    = 4          # default connectivity (von Neumann)
TAX_INIT       = 20.0       # initial carbon tax ($/tonne CO2)
TAX_STEP       = 0.5        # deterministic tax increment per step
TAX_NOISE_STD  = 2.0        # stochastic noise on tax signal
CC_COST_MU     = 80.0       # mean capital cost of CC investment ($M)
CC_COST_STD    = 20.0       # std of CC cost
CREDIT_PRICE_0 = 15.0       # initial credit market price
ALPHA          = 0.05       # social influence weight
THRESHOLD_STD  = 5.0        # heterogeneity in adoption thresholds
RUNS           = 10         # ensemble runs for statistics

np.random.seed(RNG_SEED)


# ─────────────────────────────────────────────────────────
#  AGENT CLASSES
# ─────────────────────────────────────────────────────────
class CarbonTaxAgent:
    """Policy agent that sets the carbon tax each time step."""

    def __init__(self, init_tax=TAX_INIT, step=TAX_STEP, noise_std=TAX_NOISE_STD):
        self.tax   = init_tax
        self.step  = step
        self.noise = noise_std
        self.history = [init_tax]

    def update(self):
        shock = np.random.normal(0, self.noise)
        self.tax = max(0, self.tax + self.step + shock)
        self.history.append(self.tax)
        return self.tax


class PlantAgent:
    """Industrial plant agent with stochastic adoption decision."""

    def __init__(self, pid, cc_cost, threshold):
        self.pid       = pid
        self.cc_cost   = cc_cost          # capital cost to install CC ($M)
        self.threshold = threshold        # personal tax threshold to adopt CC
        self.green     = False            # state: False=buys credits, True=CC
        self.emissions = np.random.uniform(0.5, 2.0)   # Mt CO2/yr
        self.profit    = np.random.uniform(50, 200)     # $M/yr baseline profit

    def decide(self, tax, neighbor_green_frac, credit_price):
        """
        Decide whether to adopt CC based on:
          1. Economic net benefit of CC vs credits
          2. Social influence from green neighbors
          3. Personal threshold + noise
        """
        if self.green:
            return  # irreversible adoption

        # Annual cost of buying credits
        annual_credit_cost = self.emissions * credit_price

        # Annualized CC investment (simple payback over 10 years)
        annual_cc_cost = self.cc_cost / 10.0

        # Economic incentive: net benefit of CC
        econ_pressure = annual_credit_cost - annual_cc_cost

        # Social influence from neighbors
        social_signal = ALPHA * neighbor_green_frac * 100

        # Effective pressure (includes tax signal)
        effective_pressure = econ_pressure + social_signal + (tax - self.threshold)

        # Stochastic decision
        noise = np.random.normal(0, THRESHOLD_STD)
        if effective_pressure + noise > 0:
            self.green = True


# ─────────────────────────────────────────────────────────
#  NETWORK BUILDER
# ─────────────────────────────────────────────────────────
def build_network(n=N_PLANTS, k=K_NEIGHBORS):
    """Build a k-nearest-neighbor grid network."""
    G = nx.grid_2d_graph(GRID_SIZE, GRID_SIZE)
    if k > 4:
        # Add diagonal neighbors for k=8
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                for di, dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < GRID_SIZE and 0 <= nj < GRID_SIZE:
                        G.add_edge((i,j),(ni,nj))
    return G


# ─────────────────────────────────────────────────────────
#  MAIN SIMULATION
# ─────────────────────────────────────────────────────────
def run_simulation(k=K_NEIGHBORS, seed=RNG_SEED, record_avalanches=True):
    np.random.seed(seed)

    # Build network and create agents
    G = build_network(k=k)
    nodes = list(G.nodes())

    cc_costs   = np.random.normal(CC_COST_MU, CC_COST_STD, N_PLANTS)
    thresholds = np.random.normal(TAX_INIT + 10, THRESHOLD_STD * 3, N_PLANTS)
    plants     = {nodes[i]: PlantAgent(i, cc_costs[i], thresholds[i])
                  for i in range(N_PLANTS)}

    tax_agent      = CarbonTaxAgent()
    credit_prices  = []
    green_fraction = []
    avalanche_sizes = []

    for t in range(N_STEPS):
        tax          = tax_agent.update()
        n_green_prev = sum(p.green for p in plants.values())

        # Credit price rises with tax signal
        credit_price = CREDIT_PRICE_0 + 0.4 * tax + np.random.normal(0, 1)
        credit_price = max(0, credit_price)
        credit_prices.append(credit_price)

        # Each plant decides
        for node, plant in plants.items():
            neighbors      = list(G.neighbors(node))
            n_green_nbrs   = sum(plants[nb].green for nb in neighbors)
            nbr_green_frac = n_green_nbrs / len(neighbors) if neighbors else 0
            plant.decide(tax, nbr_green_frac, credit_price)

        n_green_now  = sum(p.green for p in plants.values())
        avalanche    = n_green_now - n_green_prev
        green_fraction.append(n_green_now / N_PLANTS)

        if record_avalanches and avalanche > 0:
            avalanche_sizes.append(avalanche)

    return {
        'tax_history':      tax_agent.history,
        'credit_prices':    credit_prices,
        'green_fraction':   green_fraction,
        'avalanche_sizes':  avalanche_sizes,
        'plants':           plants,
        'graph':            G,
        'nodes':            nodes,
    }


# ─────────────────────────────────────────────────────────
#  CONNECTIVITY SWEEP
# ─────────────────────────────────────────────────────────
def connectivity_sweep():
    k_values = [2, 4, 6, 8]
    results  = {}
    for k in k_values:
        all_avalanches = []
        for run in range(RUNS):
            r = run_simulation(k=k, seed=run*100, record_avalanches=True)
            all_avalanches.extend(r['avalanche_sizes'])
        results[k] = all_avalanches
    return results


# ─────────────────────────────────────────────────────────
#  PLOTTING
# ─────────────────────────────────────────────────────────
def plot_all(sim_result, connectivity_data, save_dir='/home/claude/carbon_capture_project/results'):
    import os; os.makedirs(save_dir, exist_ok=True)

    # ── Fig 1: System overview (2x2) ────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('Carbon Capture Cluster — Agent-Based Simulation', fontsize=14, fontweight='bold')

    # 1a Tax trajectory
    ax = axes[0,0]
    ax.plot(sim_result['tax_history'], color='firebrick', lw=1.2, alpha=0.85)
    ax.set_xlabel('Time Step'); ax.set_ylabel('Carbon Tax ($/tonne CO₂)')
    ax.set_title('(a) Carbon Tax Agent Trajectory')
    ax.grid(True, alpha=0.3)

    # 1b Green fraction (S-curve / phase transition)
    ax = axes[0,1]
    ax.plot(sim_result['green_fraction'], color='seagreen', lw=1.5)
    ax.axhline(0.5, ls='--', color='gray', alpha=0.7, label='50% threshold')
    ax.set_xlabel('Time Step'); ax.set_ylabel('Fraction of Green Plants')
    ax.set_title('(b) Phase Transition toward Green Cluster')
    ax.legend(); ax.grid(True, alpha=0.3)

    # 1c Avalanche time series
    ax = axes[1,0]
    av = sim_result['avalanche_sizes']
    ax.vlines(range(len(av)), 0, av, color='steelblue', alpha=0.6, lw=0.8)
    ax.set_xlabel('Avalanche Event Index'); ax.set_ylabel('Avalanche Size (# plants)')
    ax.set_title('(c) Adoption Avalanche Time Series')
    ax.grid(True, alpha=0.3)

    # 1d Network state at end
    ax = axes[1,1]
    G  = sim_result['graph']
    pos = {node: (node[1], -node[0]) for node in G.nodes()}
    colors = ['seagreen' if sim_result['plants'][n].green else 'tomato'
              for n in G.nodes()]
    nx.draw_networkx(G, pos=pos, node_color=colors, node_size=60,
                     with_labels=False, edge_color='lightgray',
                     width=0.5, ax=ax)
    green_patch = mpatches.Patch(color='seagreen', label='CC Adopted')
    red_patch   = mpatches.Patch(color='tomato',   label='Buying Credits')
    ax.legend(handles=[green_patch, red_patch], loc='lower right', fontsize=8)
    ax.set_title('(d) Final Cluster State (Network)')
    ax.axis('off')

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig1_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved fig1_overview.png")

    # ── Fig 2: Avalanche frequency distribution ─────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Avalanche Size Distribution — Power-Law Analysis', fontsize=13, fontweight='bold')

    av = np.array(sim_result['avalanche_sizes'])
    if len(av) > 10:
        # Log-log histogram
        ax = axes[0]
        bins = np.logspace(0, np.log10(max(av)+1), 20)
        counts, edges = np.histogram(av, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        mask = counts > 0
        ax.scatter(centers[mask], counts[mask], color='steelblue', s=30, zorder=3)
        # Power-law fit
        log_x = np.log10(centers[mask])
        log_y = np.log10(counts[mask])
        if len(log_x) > 3:
            slope, intercept, r, p, se = stats.linregress(log_x, log_y)
            fit_x = np.linspace(log_x.min(), log_x.max(), 100)
            ax.plot(10**fit_x, 10**(intercept + slope*fit_x),
                    'r--', lw=1.5, label=f'Power law: α={-slope:.2f}, R²={r**2:.2f}')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Avalanche Size s'); ax.set_ylabel('Frequency P(s)')
        ax.set_title('(a) Log-Log Frequency Distribution')
        ax.legend(); ax.grid(True, alpha=0.3, which='both')

        # CCDF
        ax = axes[1]
        sorted_av = np.sort(av)[::-1]
        ccdf = np.arange(1, len(sorted_av)+1) / len(sorted_av)
        ax.loglog(sorted_av, ccdf, 'o', ms=4, color='darkorange', alpha=0.7)
        ax.set_xlabel('Avalanche Size s'); ax.set_ylabel('P(S ≥ s)')
        ax.set_title('(b) Complementary CDF (CCDF)')
        ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig2_avalanche_dist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved fig2_avalanche_dist.png")

    # ── Fig 3: Connectivity vs avalanche statistics ──────
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Effect of Network Connectivity on Collective Behaviour', fontsize=13, fontweight='bold')

    k_vals, mean_av, max_av, exponents = [], [], [], []
    for k, av_list in connectivity_data.items():
        if len(av_list) < 5:
            continue
        av_arr = np.array(av_list)
        k_vals.append(k)
        mean_av.append(np.mean(av_arr))
        max_av.append(np.max(av_arr))
        # Estimate power-law exponent
        bins = np.logspace(0, np.log10(max(av_arr)+1), 15)
        counts, edges = np.histogram(av_arr, bins=bins)
        centers = (edges[:-1]+edges[1:])/2
        mask = counts > 0
        lx, ly = np.log10(centers[mask]), np.log10(counts[mask])
        if len(lx) > 3:
            sl, ic, r, p, se = stats.linregress(lx, ly)
            exponents.append(-sl)
        else:
            exponents.append(np.nan)

    ax = axes[0]
    ax.bar(k_vals, mean_av, color='steelblue', edgecolor='black', width=0.8)
    ax.set_xlabel('Connectivity k'); ax.set_ylabel('Mean Avalanche Size')
    ax.set_title('(a) Mean Avalanche vs k')
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1]
    ax.bar(k_vals, max_av, color='tomato', edgecolor='black', width=0.8)
    ax.set_xlabel('Connectivity k'); ax.set_ylabel('Max Avalanche Size')
    ax.set_title('(b) Max Avalanche vs k')
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[2]
    valid = [(k, e) for k, e in zip(k_vals, exponents) if not np.isnan(e)]
    if valid:
        kv, ev = zip(*valid)
        ax.plot(kv, ev, 'go-', ms=8, lw=2)
        ax.axhline(1.5, ls='--', color='gray', label='SOC target ~1.5')
        ax.set_xlabel('Connectivity k'); ax.set_ylabel('Power-law Exponent α')
        ax.set_title('(c) Power-law Exponent vs k')
        ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig3_connectivity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved fig3_connectivity.png")

    # ── Fig 4: Spatial snapshots ─────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle('Spatial Evolution of Green Adoption', fontsize=13, fontweight='bold')

    # Re-run short simulation recording snapshots
    np.random.seed(RNG_SEED)
    G2     = build_network()
    nodes2 = list(G2.nodes())
    cc2    = np.random.normal(CC_COST_MU, CC_COST_STD, N_PLANTS)
    thr2   = np.random.normal(TAX_INIT + 10, THRESHOLD_STD * 3, N_PLANTS)
    plants2 = {nodes2[i]: PlantAgent(i, cc2[i], thr2[i]) for i in range(N_PLANTS)}
    tax2    = CarbonTaxAgent()
    pos2    = {node: (node[1], -node[0]) for node in G2.nodes()}
    snaps   = [0, 500, 1000, 1999]
    snap_states = {}

    for t in range(N_STEPS):
        tax_val = tax2.update()
        cp = CREDIT_PRICE_0 + 0.4*tax_val
        for node, plant in plants2.items():
            nbrs = list(G2.neighbors(node))
            ngf  = sum(plants2[nb].green for nb in nbrs) / max(len(nbrs),1)
            plant.decide(tax_val, ngf, cp)
        if t in snaps:
            snap_states[t] = {n: plants2[n].green for n in G2.nodes()}

    titles = ['t=0', 't=500', 't=1000', 't=1999']
    for idx, (t, ax) in enumerate(zip(snaps, axes)):
        colors = ['seagreen' if snap_states[t][n] else 'tomato' for n in G2.nodes()]
        gf = sum(snap_states[t].values()) / N_PLANTS
        nx.draw_networkx(G2, pos=pos2, node_color=colors, node_size=80,
                         with_labels=False, edge_color='lightgray', width=0.4, ax=ax)
        ax.set_title(f'{titles[idx]}\nGreen={gf:.0%}', fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    fig.savefig(f'{save_dir}/fig4_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved fig4_spatial.png")

    print("\nAll figures saved.")


# ─────────────────────────────────────────────────────────
#  STATISTICS TABLE
# ─────────────────────────────────────────────────────────
def compute_statistics(sim_result, connectivity_data):
    av = np.array(sim_result['avalanche_sizes'])
    print("\n=== SIMULATION STATISTICS ===")
    print(f"Total avalanche events : {len(av)}")
    print(f"Mean avalanche size    : {np.mean(av):.2f}")
    print(f"Std  avalanche size    : {np.std(av):.2f}")
    print(f"Max  avalanche size    : {np.max(av)}")
    print(f"Final green fraction   : {sim_result['green_fraction'][-1]:.2%}")

    # Power-law exponent
    bins = np.logspace(0, np.log10(max(av)+1), 20)
    counts, edges = np.histogram(av, bins=bins)
    centers = (edges[:-1]+edges[1:])/2
    mask = counts > 0
    lx, ly = np.log10(centers[mask]), np.log10(counts[mask])
    if len(lx) > 3:
        sl, ic, r, p, se = stats.linregress(lx, ly)
        print(f"Power-law exponent α   : {-sl:.3f}")
        print(f"R² of fit              : {r**2:.3f}")

    # Connectivity table
    print("\n=== CONNECTIVITY SWEEP ===")
    print(f"{'k':>4} | {'N_events':>8} | {'Mean':>8} | {'Max':>6} | {'α':>6}")
    print("-" * 42)
    for k, av_list in sorted(connectivity_data.items()):
        if not av_list:
            continue
        av_arr = np.array(av_list)
        bins2 = np.logspace(0, np.log10(max(av_arr)+1), 15)
        c2, e2 = np.histogram(av_arr, bins=bins2)
        ce2 = (e2[:-1]+e2[1:])/2
        mk = c2 > 0
        lx2, ly2 = np.log10(ce2[mk]), np.log10(c2[mk])
        alpha_est = "N/A"
        if len(lx2) > 3:
            sl2, *_ = stats.linregress(lx2, ly2)
            alpha_est = f"{-sl2:.2f}"
        print(f"{k:>4} | {len(av_list):>8} | {np.mean(av_arr):>8.2f} | {np.max(av_arr):>6} | {alpha_est:>6}")


# ─────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Running main simulation...")
    sim  = run_simulation(k=4)
    print("Running connectivity sweep (this may take ~30s)...")
    conn = connectivity_sweep()
    compute_statistics(sim, conn)
    plot_all(sim, conn)
    print("\nDone. Check results/ directory.")

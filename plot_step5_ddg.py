import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("step5_variants_ddg.csv")
df.columns = df.columns.str.strip()
variant_col = df.columns[0]

mutants = df[~df[variant_col].astype(str).str.contains("Wild", case=False, na=False)].copy()
mutants = mutants.sort_values("ddG_total", ascending=True).reset_index(drop=True)

plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14, 6), sharey=True, gridspec_kw={"width_ratios": [1, 1.35]}
)

y = np.arange(len(mutants))
variants = mutants[variant_col]
X_MIN, X_MAX = -65, 185  # Keeps normal variants readable while clipping 1.5e9 clashes

# --- Panel A: Total ddG ---
colors = ["#d95f02" if val > 0 else "#1b9e77" for val in mutants["ddG_total"]]
bars = ax1.barh(y, mutants["ddG_total"], color=colors, edgecolor="black", height=0.6)
ax1.axvline(0, color="black", linewidth=1.1)
ax1.set_xlim(X_MIN, X_MAX)
ax1.set_yticks(y)
ax1.set_yticklabels(variants, fontsize=11, fontweight="bold")
ax1.set_xlabel("ΔΔG_total (kcal/mol)", fontsize=11, fontweight="bold")
ax1.set_title("Total Stability Change (ΔΔG)", fontsize=12, fontweight="bold")

for bar, val in zip(bars, mutants["ddG_total"]):
    if val > X_MAX:
        ax1.text(X_MAX - 4, bar.get_y() + bar.get_height() / 2,
                 f"{val:.2e} (clash) →", va="center", ha="right",
                 fontsize=9, fontweight="bold", color="white")
    else:
        offset = 3 if val >= 0 else -3
        ha = "left" if val >= 0 else "right"
        ax1.text(val + offset, bar.get_y() + bar.get_height() / 2,
                 f"{val:.2f}", va="center", ha=ha, fontsize=9.5, fontweight="bold")

# --- Panel B: Component Breakdown ---
bar_h = 0.25
ax2.barh(y - bar_h, mutants["ddG_vdw"], height=bar_h, label="ΔΔG_vdW (Steric/Packing)", color="#7570b3")
ax2.barh(y, mutants["ddG_elec"], height=bar_h, label="ΔΔG_elec (Electrostatics)", color="#e7298a")
ax2.barh(y + bar_h, mutants["ddG_solv"], height=bar_h, label="ΔΔG_solv (Solvation)", color="#66a61e")

ax2.axvline(0, color="black", linewidth=1.1)
ax2.set_xlim(X_MIN, X_MAX)
ax2.set_xlabel("Energy Contribution (kcal/mol)", fontsize=11, fontweight="bold")
ax2.set_title("Energetic Component Breakdown", fontsize=12, fontweight="bold")
ax2.legend(loc="lower right", frameon=True, fontsize=10)

plt.suptitle(
    "PKLR (2VGB) Interface Variants — Energetic Effect on Complex Stability",
    fontsize=14, fontweight="bold", y=0.98
)
plt.tight_layout()
plt.savefig("step5_ddg_analysis.png", dpi=300)
print("Saved fixed graph to step5_ddg_analysis.png")
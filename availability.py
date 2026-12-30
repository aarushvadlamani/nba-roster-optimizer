import random
import pandas as pd
import pulp
import matplotlib.pyplot as plt

df = pd.read_csv("Data/players_clean.csv")
CAP = 164_961_000
ROSTER = 15
RUNS = 200
CHANCE = 0.5
LIMITS = [("PG",2,4), ("SG",2,4), ("SF",2,4), ("PF",2,4), ("C",2,3)]
random.seed(5)

def best_roster(ids):
    model = pulp.LpProblem("roster", pulp.LpMaximize)
    pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in ids}
    model += pulp.lpSum(df.WS[i] * pick[i] for i in ids)
    model += pulp.lpSum(df.Salary[i] * pick[i] for i in ids) <= CAP
    model += pulp.lpSum(pick.values()) == ROSTER
    for pos, lo, hi in LIMITS:
        n = pulp.lpSum(pick[i] for i in ids if df.Pos[i] == pos)
        model += n >= lo
        model += n <= hi
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        return None
    return [i for i in ids if pick[i].value() > 0.5]

full = df.WS[best_roster(list(df.index))].sum()
print(f"Everyone available: {full:.1f} WS")

totals = []
available = {i: 0 for i in df.index}
picked = {i: 0 for i in df.index}
for run in range(1, RUNS + 1):
    ids = [i for i in df.index if random.random() < CHANCE]
    roster = best_roster(ids)
    if roster is None:
        continue
    totals.append(df.WS[roster].sum())
    for i in ids:
        available[i] += 1
    for i in roster:
        picked[i] += 1
    if run % 20 == 0:
        print(f"finished {run} of {RUNS}")

totals = pd.Series(totals)
print(f"\nRuns solved: {len(totals)}")
print(f"Average: {totals.mean():.1f} WS ({100 * totals.mean() / full:.0f}% of full)")
print(f"Middle 90% of runs: {totals.quantile(0.05):.1f} to {totals.quantile(0.95):.1f} WS")

out = df[["Player", "Pos", "Salary", "WS"]].copy()
out["Available"] = pd.Series(available)
out["Picked"] = pd.Series(picked)
out["Pick_pct"] = (100 * out.Picked / out.Available).round(0)
out = out.sort_values(["Pick_pct", "WS"], ascending=False)
print("\nPicked most often when available:")
print(out.head(15).to_string(index=False))
out.to_csv("Results/availability.csv", index=False)

plt.figure(figsize=(8, 5))
plt.hist(totals, bins=20, edgecolor="white")
plt.axvline(full, color="gray", linestyle="--", label=f"Everyone available ({full:.1f})")
plt.axvline(totals.mean(), color="black", label=f"Average ({totals.mean():.1f})")
plt.xlabel("Best roster's total Win Shares")
plt.ylabel("Number of runs")
plt.title("What if half the league isn't available?")
plt.legend()
plt.tight_layout()
plt.savefig("Results/availability.png", dpi=200)
print("\nSaved Results/availability.png and Results/availability.csv")
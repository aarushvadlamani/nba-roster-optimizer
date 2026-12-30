import random
import pandas as pd
import pulp
import matplotlib.pyplot as plt

df = pd.read_csv("Data/players_clean.csv")
CAP = 164_961_000
ROSTER = 15
RUNS = 100
SWINGS = [0.15, 0.30, 0.45]
LIMITS = [("PG",2,4), ("SG",2,4), ("SF",2,4), ("PF",2,4), ("C",2,3)]
random.seed(6)

def best_roster(ws):
    model = pulp.LpProblem("roster", pulp.LpMaximize)
    pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in df.index}
    model += pulp.lpSum(ws[i] * pick[i] for i in df.index)
    model += pulp.lpSum(df.Salary[i] * pick[i] for i in df.index) <= CAP
    model += pulp.lpSum(pick.values()) == ROSTER
    for pos, lo, hi in LIMITS:
        n = pulp.lpSum(pick[i] for i in df.index if df.Pos[i] == pos)
        model += n >= lo
        model += n <= hi
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        raise SystemExit("No roster found. Check players_clean.csv.")
    return [i for i in df.index if pick[i].value() > 0.5]

mine = best_roster(df.WS)
base = df.WS[mine].sum()
print(f"My roster, last season's numbers: {base:.1f} WS\n")

rows = [{"Swing_pct": 0, "Mine": base, "Low": base, "High": base,
         "Hindsight": base, "Kept_pct": 100.0, "Same_players": 15.0}]
stays = {i: 0 for i in mine}
for swing in SWINGS:
    my_totals, best_totals, same = [], [], []
    for run in range(RUNS):
        ws = {i: df.WS[i] * max(0, random.gauss(1, swing)) for i in df.index}
        best = best_roster(ws)
        my_totals.append(sum(ws[i] for i in mine))
        best_totals.append(sum(ws[i] for i in best))
        same.append(len(set(mine) & set(best)))
        if swing == 0.30:
            for i in set(mine) & set(best):
                stays[i] += 1
    m = pd.Series(my_totals)
    b = pd.Series(best_totals)
    rows.append({"Swing_pct": round(100 * swing), "Mine": m.mean(),
                 "Low": m.quantile(0.05), "High": m.quantile(0.95),
                 "Hindsight": b.mean(), "Kept_pct": 100 * m.mean() / b.mean(),
                 "Same_players": sum(same) / RUNS})
    print(f"finished {swing:.0%} swings")

out = pd.DataFrame(rows).round(1)
print("\n" + out.to_string(index=False))
out.to_csv("Results/uncertainty.csv", index=False)

names = df.loc[mine, ["Player", "Pos", "Salary", "WS"]].copy()
names["Stays_pct"] = [round(100 * stays[i] / RUNS) for i in mine]
names = names.sort_values("Stays_pct", ascending=False)
print("\nHow often each of my players stays in the best roster (30% swings):")
print(names.to_string(index=False))
names.to_csv("Results/uncertainty_players.csv", index=False)

plt.figure(figsize=(8, 5))
plt.fill_between(out.Swing_pct, out.Low, out.High, alpha=0.2, label="My roster, middle 90% of runs")
plt.plot(out.Swing_pct, out.Mine, marker="o", label="My roster, average")
plt.plot(out.Swing_pct, out.Hindsight, marker="o", linestyle="--", label="Best roster in hindsight, average")
plt.xticks(out.Swing_pct, [f"{s}%" for s in out.Swing_pct])
plt.xlabel("Typical swing in a player's Win Shares")
plt.ylabel("Roster's total Win Shares")
plt.title("What if players don't repeat last season?")
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("Results/uncertainty.png", dpi=200)
print("\nSaved uncertainty.png and two .csv files in Results")
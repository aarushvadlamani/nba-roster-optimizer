import io
import unicodedata
from pathlib import Path
import pandas as pd
import pulp
import matplotlib.pyplot as plt

CAP = 164_961_000
ROSTER = 15
LIMITS = {"PG": (2,4), "SG": (2,4), "SF": (2,4), "PF": (2,4), "C": (2,3)}

def simple_name(name):
    # Ignore accents, capitals and stray marks so names match across files
    text = unicodedata.normalize("NFKD", str(name)).replace("*", "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()

# Load the 2024-25 file, skipping any text above the header row
raw = Path("Data/advanced_2024_25_raw.csv").read_text(encoding="utf-8-sig")
lines = raw.splitlines()
start = next((n for n, line in enumerate(lines) if line.startswith("Rk,")), None)
if start is None:
    raise SystemExit("No row starting with 'Rk,' found. Copy the table again.")
old = pd.read_csv(io.StringIO("\n".join(lines[start:])))
for col in ["G", "WS"]:
    old[col] = pd.to_numeric(old[col], errors="coerce")
old = old.dropna(subset=["G", "WS"])
old["key"] = old.Player.map(simple_name)
# Traded players: the season-total row has the most games
old = old.sort_values("G", ascending=False).drop_duplicates("key")

now = pd.read_csv("Data/players_clean.csv")
now = now[now.Pos.isin(list(LIMITS)) & (now.Salary > 0)].copy()
now["key"] = now.Player.map(simple_name)
now["WS_old"] = now.key.map(old.set_index("key").WS)
missing = now[now.WS_old.isna()].sort_values("WS", ascending=False)
df = now.dropna(subset=["WS_old"]).reset_index(drop=True)
print(f"Players with both seasons: {len(df)}")
print(f"Left out, no 2024-25 stats: {len(missing)}")
print("Best of those left out:", ", ".join(missing.Player.head(12)))

def optimizer(data, column):
    model = pulp.LpProblem("roster", pulp.LpMaximize)
    pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in data.index}
    model += pulp.lpSum(data[column][i] * pick[i] for i in data.index)
    model += pulp.lpSum(data.Salary[i] * pick[i] for i in data.index) <= CAP
    model += pulp.lpSum(pick.values()) == ROSTER
    for pos, (lo, hi) in LIMITS.items():
        n = pulp.lpSum(pick[i] for i in data.index if data.Pos[i] == pos)
        model += n >= lo
        model += n <= hi
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        raise SystemExit("No roster found. Check the data files.")
    return [i for i in data.index if pick[i].value() > 0.5]

PAY, POS = df.Salary.to_dict(), df.Pos.to_dict()
CHEAPEST = sorted(df.index, key=lambda i: PAY[i])

def can_finish(team):
    # Could the open spots still be filled with the cheapest legal players?
    team = list(team)
    count = {p: sum(POS[i] == p for i in team) for p in LIMITS}
    if any(count[p] > LIMITS[p][1] for p in LIMITS):
        return False
    for limit in (0, 1):
        for i in CHEAPEST:
            if len(team) < ROSTER and i not in team and count[POS[i]] < LIMITS[POS[i]][limit]:
                team.append(i)
                count[POS[i]] += 1
    return len(team) == ROSTER and sum(PAY[i] for i in team) <= CAP

def go_down_list(score):
    team = []
    for i in score.sort_values(ascending=False).index:
        if len(team) < ROSTER and can_finish(team + [i]):
            team.append(i)
    return team

full = now.reset_index(drop=True)
print(f"\nCheck, best roster from everyone: {full.WS[optimizer(full, 'WS')].sum():.1f} WS")

mine = optimizer(df, "WS_old")
best = optimizer(df, "WS")
teams = {"Optimizer": mine,
         "Best players first": go_down_list(df.WS_old),
         "Best WS per dollar": go_down_list(df.WS_old / df.Salary),
         "Perfect hindsight": best}
best_ws = df.WS[best].sum()
rows = []
for name, team in teams.items():
    rows.append({"Method": name,
                 "WS_2024_25": round(df.WS_old[team].sum(), 1),
                 "WS_2025_26": round(df.WS[team].sum(), 1),
                 "Pct_of_best": round(100 * df.WS[team].sum() / best_ws, 1),
                 "Salary_M": round(df.Salary[team].sum() / 1e6, 1),
                 "Same_as_best": len(set(team) & set(best))})
out = pd.DataFrame(rows)
print("\nPicked on 2024-25 stats, scored on 2025-26 results:")
print(out.to_string(index=False))
out.to_csv("Results/backtest.csv", index=False)

roster = df.loc[mine, ["Player", "Pos", "Salary", "WS_old", "WS"]].copy()
roster["Change"] = (roster.WS - roster.WS_old).round(1)
roster = roster.sort_values("Change", ascending=False)
print("\nThe optimizer's roster:")
print(roster.to_string(index=False))
roster.to_csv("Results/backtest_roster.csv", index=False)
print(f"\nLeague-wide correlation between seasons: {df.WS_old.corr(df.WS):.2f}")

plt.figure(figsize=(8, 7))
plt.scatter(df.WS_old, df.WS, s=18, color="lightgray", label="Other players")
plt.scatter(roster.WS_old, roster.WS, s=45, color="tab:blue", label="Optimizer's picks")
for _, r in roster.iterrows():
    plt.annotate(r.Player.split(" ", 1)[-1], (r.WS_old, r.WS), fontsize=8,
                 xytext=(4, 4), textcoords="offset points")
top = max(df.WS_old.max(), df.WS.max()) + 1
plt.plot([0, top], [0, top], "--", color="gray", linewidth=1, label="Same as last season")
plt.xlabel("2024-25 Win Shares (used to pick)")
plt.ylabel("2025-26 Win Shares (what happened)")
plt.title("Did the optimizer's picks repeat their season?")
plt.legend()
plt.tight_layout()
plt.savefig("Results/backtest.png", dpi=200)
print("\nSaved backtest.png and two .csv files in Results")
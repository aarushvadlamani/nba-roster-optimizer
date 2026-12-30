import pandas as pd
import pulp

df = pd.read_csv("Data/players_clean.csv")
CAP = 164_961_000   # same cap as optimizer.py
ROSTER = 15
LIMITS = [("PG",2,4), ("SG",2,4), ("SF",2,4), ("PF",2,4), ("C",2,3)]

def best_team(measure):
    model = pulp.LpProblem("roster", pulp.LpMaximize)
    pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in df.index}
    model += pulp.lpSum(df[measure][i] * pick[i] for i in df.index)
    model += pulp.lpSum(df.Salary[i] * pick[i] for i in df.index) <= CAP
    model += pulp.lpSum(pick.values()) == ROSTER
    for pos, lo, hi in LIMITS:
        n = pulp.lpSum(pick[i] for i in df.index if df.Pos[i] == pos)
        model += n >= lo
        model += n <= hi
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    print(measure, "run:", pulp.LpStatus[model.status])
    return df[[pick[i].value() > 0.5 for i in df.index]]

ws_team = best_team("WS")
vorp_team = best_team("VORP")

for name, team in [("WIN SHARES", ws_team), ("VORP", vorp_team)]:
    print(f"\n=== Best roster by {name} ===")
    print(team[["Player", "Pos", "Salary", "WS", "VORP"]].sort_values("Salary", ascending=False).to_string(index=False))
    print(f"Salary: ${team.Salary.sum():,.0f}  WS: {team.WS.sum():.1f}  VORP: {team.VORP.sum():.1f}")

both = sorted(set(ws_team.Player) & set(vorp_team.Player))
print(f"\nPicked by both ({len(both)} of {ROSTER}):", ", ".join(both))
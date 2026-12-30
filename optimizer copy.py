import pandas as pd
import pulp

df = pd.read_csv("data/players_clean.csv")
CAP = 164_961_000   # 2026-27 salary cap, adjust if needed
ROSTER = 15

model = pulp.LpProblem("roster", pulp.LpMaximize)
pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in df.index}

model += pulp.lpSum(df.WS[i] * pick[i] for i in df.index)          # maximize Win Shares
model += pulp.lpSum(df.Salary[i] * pick[i] for i in df.index) <= CAP
model += pulp.lpSum(pick.values()) == ROSTER
for pos, lo, hi in [("PG",2,4), ("SG",2,4), ("SF",2,4), ("PF",2,4), ("C",2,3)]:
    n = pulp.lpSum(pick[i] for i in df.index if df.Pos[i] == pos)
    model += n >= lo
    model += n <= hi

model.solve(pulp.PULP_CBC_CMD(msg=False))
team = df[[pick[i].value() == 1 for i in df.index]]
print(team[["Player", "Pos", "Salary", "WS"]].sort_values("Salary", ascending=False))
print("Total salary:", team.Salary.sum(), " Total WS:", round(team.WS.sum(), 1))
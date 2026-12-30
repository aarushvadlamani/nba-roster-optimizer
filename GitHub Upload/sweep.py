import pandas as pd
import pulp
import matplotlib.pyplot as plt

df = pd.read_csv("Data/players_clean.csv")
REAL_CAP = 164_961_000
STEP = 10_000_000
ROSTER = 15
LIMITS = [("PG",2,4), ("SG",2,4), ("SF",2,4), ("PF",2,4), ("C",2,3)]

def best_ws(cap):
    model = pulp.LpProblem("roster", pulp.LpMaximize)
    pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in df.index}
    model += pulp.lpSum(df.WS[i] * pick[i] for i in df.index)
    model += pulp.lpSum(df.Salary[i] * pick[i] for i in df.index) <= cap
    model += pulp.lpSum(pick.values()) == ROSTER
    for pos, lo, hi in LIMITS:
        n = pulp.lpSum(pick[i] for i in df.index if df.Pos[i] == pos)
        model += n >= lo
        model += n <= hi
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        return None
    return sum(df.WS[i] for i in df.index if pick[i].value() > 0.5)

rows = []
for k in range(-8, 9):
    cap = REAL_CAP + k * STEP
    ws = best_ws(cap)
    if ws is not None:
        rows.append({"Cap_M": cap / 1e6, "WS": ws})

out = pd.DataFrame(rows)
out["Gain"] = out.WS.diff()
print(out.round(1).to_string(index=False))
out.round(3).to_csv("Results/cap_sweep.csv", index=False)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
top.plot(out.Cap_M, out.WS, marker="o")
top.axvline(REAL_CAP / 1e6, color="gray", linestyle="--", label="2026-27 cap ($165M)")
top.set_ylabel("Best roster's total Win Shares")
top.set_title("How much value does a bigger salary cap buy?")
top.legend()
bottom.bar(out.Cap_M, out.Gain, width=7)
bottom.axvline(REAL_CAP / 1e6, color="gray", linestyle="--")
bottom.set_ylabel("Win Shares added by last $10M")
bottom.set_xlabel("Salary cap ($ millions)")
plt.tight_layout()
plt.savefig("Results/cap_sweep.png", dpi=200)
print("Chart saved to Results/cap_sweep.png")
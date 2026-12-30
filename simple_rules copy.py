import pandas as pd
import pulp
import matplotlib.pyplot as plt

df = pd.read_csv("Data/players_clean.csv")
REAL_CAP = 164_961_000
STEP = 20_000_000
ROSTER = 15
LIMITS = {"PG": (2,4), "SG": (2,4), "SF": (2,4), "PF": (2,4), "C": (2,3)}
df = df[df.Pos.isin(list(LIMITS)) & (df.Salary > 0)].reset_index(drop=True)
WS, PAY, POS = df.WS.to_dict(), df.Salary.to_dict(), df.Pos.to_dict()
CHEAPEST = sorted(df.index, key=lambda i: PAY[i])

def optimizer(cap):
    model = pulp.LpProblem("roster", pulp.LpMaximize)
    pick = {i: pulp.LpVariable(f"p{i}", cat="Binary") for i in df.index}
    model += pulp.lpSum(WS[i] * pick[i] for i in df.index)
    model += pulp.lpSum(PAY[i] * pick[i] for i in df.index) <= cap
    model += pulp.lpSum(pick.values()) == ROSTER
    for pos, (lo, hi) in LIMITS.items():
        n = pulp.lpSum(pick[i] for i in df.index if POS[i] == pos)
        model += n >= lo
        model += n <= hi
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        raise SystemExit("No roster found. Check players_clean.csv.")
    return [i for i in df.index if pick[i].value() > 0.5]

def can_finish(team, cap):
    # Could the open spots still be filled with the cheapest legal players?
    team = list(team)
    count = {p: sum(POS[i] == p for i in team) for p in LIMITS}
    if any(count[p] > LIMITS[p][1] for p in LIMITS):
        return False
    for limit in (0, 1):   # first reach every minimum, then fill up
        for i in CHEAPEST:
            if len(team) < ROSTER and i not in team and count[POS[i]] < LIMITS[POS[i]][limit]:
                team.append(i)
                count[POS[i]] += 1
    legal = all(count[p] >= LIMITS[p][0] for p in LIMITS)
    return legal and len(team) == ROSTER and sum(PAY[i] for i in team) <= cap

def go_down_list(score, cap):
    # Take the top player on the list, skip anyone who doesn't fit, repeat
    team = []
    for i in sorted(df.index, key=score, reverse=True):
        if len(team) < ROSTER and can_finish(team + [i], cap):
            team.append(i)
    return team

def add_swaps(team, cap):
    # Keep making the best one-for-one trade until none helps
    team = list(team)
    while True:
        pay = sum(PAY[i] for i in team)
        count = {p: sum(POS[i] == p for i in team) for p in LIMITS}
        best_gain, trade = 0.0001, None
        for a in team:
            for b in df.index:
                if b in team or WS[b] - WS[a] <= best_gain or pay - PAY[a] + PAY[b] > cap:
                    continue
                if POS[a] != POS[b] and (count[POS[a]] <= LIMITS[POS[a]][0]
                                         or count[POS[b]] >= LIMITS[POS[b]][1]):
                    continue
                best_gain, trade = WS[b] - WS[a], (a, b)
        if trade is None:
            return team
        team.remove(trade[0])
        team.append(trade[1])

def per_dollar(i):
    return WS[i] / PAY[i]

def all_methods(cap):
    value = go_down_list(per_dollar, cap)
    return {"Optimizer": optimizer(cap),
            "Best players first": go_down_list(lambda i: WS[i], cap),
            "Best WS per dollar": value,
            "WS per dollar + swaps": add_swaps(value, cap)}

teams = all_methods(REAL_CAP)
best = teams["Optimizer"]
best_ws = sum(WS[i] for i in best)
rows = []
for name, team in teams.items():
    ws = sum(WS[i] for i in team)
    rows.append({"Method": name, "WS": round(ws, 1), "Behind": round(best_ws - ws, 1),
                 "Pct_of_best": round(100 * ws / best_ws, 1),
                 "Salary_M": round(sum(PAY[i] for i in team) / 1e6, 1),
                 "Same_players": len(set(team) & set(best))})
out = pd.DataFrame(rows)
print("At the real cap ($164,961,000):")
print(out.to_string(index=False))
out.to_csv("Results/simple_rules.csv", index=False)

rows = []
for k in range(-4, 5):
    cap = REAL_CAP + k * STEP
    row = {"Cap_M": round(cap / 1e6, 1)}
    for name, team in all_methods(cap).items():
        row[name] = round(sum(WS[i] for i in team), 1)
    rows.append(row)
caps = pd.DataFrame(rows)
print("\nTotal Win Shares at different caps:")
print(caps.to_string(index=False))
caps.to_csv("Results/simple_rules_caps.csv", index=False)

plt.figure(figsize=(8, 5))
for name, style in zip(teams, ["o-", "s--", "^--", "d:"]):
    plt.plot(caps.Cap_M, caps[name], style, label=name)
plt.axvline(REAL_CAP / 1e6, color="gray", linewidth=1, label="2026-27 cap ($165M)")
plt.xlabel("Salary cap ($ millions)")
plt.ylabel("Roster's total Win Shares")
plt.title("Does the optimizer beat simple rules?")
plt.legend()
plt.tight_layout()
plt.savefig("Results/simple_rules.png", dpi=200)
print("\nSaved simple_rules.png and two .csv files in Results")
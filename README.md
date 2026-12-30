# NBA Salary-Cap Roster Optimizer

**What is the best 15-player NBA roster you can build under the salary cap?** I treated it as an industrial engineering problem: get the most value from a limited budget.

**Main result:** using only 2024-25 stats, the optimizer picked a roster that earned 87.9 Win Shares in 2025-26. That was 77% of the best possible score, and it beat both simple rules I tested it against (64.1 and 43.7).

![Backtest chart](Results/backtest.png)

## The model

An integer linear program, solved in Python with PuLP. Each player is a yes/no decision.

- **Maximize:** total Win Shares (an estimate of the wins a player contributes)
- **Salary:** at most $164,961,000, the 2026-27 cap
- **Roster size:** exactly 15 players
- **Positions:** 2-4 each of PG, SG, SF and PF, and 2-3 C

## What I found

| Question | Result |
|---|---|
| Best roster on 2025-26 stats? | 116.1 Win Shares for $162.8M |
| What do the position rules cost? | 6.3 Win Shares. Without them, the model picks 8 centers and no shooting guards |
| What if each player is only 50% likely to be available? | 102.6 Win Shares on average (88% of the best) |
| What if player performance swings by 30%? | The roster keeps about 86% of the best possible score |
| Does it beat simple rules? | Best players first: 71.2. Best value per dollar: 72.7. Value per dollar plus swaps: 113.7 |
| Do last season's stats predict the next? | Partly. The picks scored 23% below their old stats |

![Optimizer compared with simple rules](Results/simple_rules.png)

![Effect of performance swings](Results/uncertainty.png)

## Limitations

- It assumes any team can sign any player at his current salary.
- Win Shares is one measure, and it ignores how well players fit together.
- It treats the cap as a hard limit. Real teams can go over it using exceptions.
- The backtest covers one pair of seasons and uses 2026-27 salaries. It only includes players with 20+ games in 2025-26 and a 2026-27 contract.
- The swaps rule, the strongest simple rule, was not included in the backtest.

## Run it yourself

1. Install the packages: `pip install -r requirements.txt`
2. Make a `Data` folder. Add `players_clean.csv` with these columns: Player, Age, Team, Pos, G, MP, TRB, AST, PTS, Salary, WS, BPM, VORP
3. For the backtest, also add the 2024-25 advanced stats table as `Data/advanced_2024_25_raw.csv`
4. Run any script, for example `python3 optimizer.py`

Stats and contracts come from [Basketball-Reference](https://www.basketball-reference.com). They are not included here.

## How I built this

I chose the topic, collected and cleaned the data, ran every test and checked the results. I used Claude, an AI assistant, to help plan the tests, write the code and interpret the results.

# Predicting the NBA MVP - Web Scraping to Backtested Models
***

I built this project to learn the whole path from raw web pages to a model I could actually evaluate: scraping three kinds of tables from Basketball Reference, cleaning and joining them into one dataset, and predicting each season's MVP vote share. The question sounds simple ("who will win MVP?"), but it turned out to be a good lesson in choosing the right metric, avoiding leakage when testing over time, and checking that my evaluation code was measuring what I thought it was.

## Table of Contents

1. [Overview](#1-overview)
2. [Problem and Data](#2-problem-and-data)
3. [Scraping](#3-scraping)
4. [Cleaning and Joining](#4-cleaning-and-joining)
5. [What I Learned from EDA](#5-what-i-learned-from-eda)
6. [Methodology](#6-methodology)
7. [Results](#7-results)
8. [How to Run](#8-how-to-run)
9. [Project Structure](#9-project-structure)
10. [Limitations and Next Steps](#10-limitations-and-next-steps)
11. [Credit](#11-credit)

---

## 1. Overview

| | |
|---|---|
| **Task** | Regression: predict each player's MVP vote share, then rank players within a season |
| **Data** | Basketball Reference, 1991–2025 seasons: per-game player stats, MVP voting, team standings |
| **Rows** | 16,377 player-seasons after cleaning |
| **Evaluation** | Season-by-season backtest (1996–2025), always training only on earlier seasons |
| **Best model** | Random forest — mean average precision (AP) 0.740; top pick was the actual MVP in 16 of 30 seasons |
| **Baseline** | Ridge regression — mean AP 0.727; top pick correct in 10 of 30 seasons |

```
Basketball Reference ──► web_scraping.ipynb ──► mvps.csv, players.csv, teams.csv
  (requests + Selenium)                                     │
                                                            ▼
                                  data_cleaning.ipynb  (dedupe traded players,
                                                        map team abbreviations,
                                                        merge, type conversion)
                                                            │
                                                            ▼
                                                  player_mvp_stats.csv
                                                            │
                                                            ▼
                              predicting_mvp_nba_player.ipynb  (Ridge / random forest,
                                                                 year-by-year backtest, AP)
```

## 2. Problem and Data

| Source | What it contains | Rows (raw) |
|---|---|---|
| MVP voting (`awards_{year}.html`) | Every player who received MVP votes: points won, max points, share | 528 |
| Per-game stats (`NBA_{year}_per_game.html`) | 29 per-game stats for every player | 21,340 |
| Standings (`NBA_{year}_standings.html`) | Wins, losses, games behind, points for/against, SRS | 1,208 |

The target is **`Share`** — the points a player received divided by the maximum possible points. Predicting share instead of a yes/no "won MVP" label gives the model much more to learn from: every season has one winner but usually 10–15 players with votes.

What makes this tricky:
- **Almost everyone has a share of 0.** In 2025, 557 of 569 players received no votes at all.
- **Only the top few players matter.** Getting the ranking of the top five right is far more important than predicting tiny shares for bench players accurately.
- **Voting is partly about narrative.** Team success, availability and storylines influence voters in ways box-score stats can't fully capture.

## 3. Scraping

- **MVP voting and standings** were downloaded with `requests`, one page per season, with a 7-second pause between requests to stay well under the site's rate limit. Each page is saved to disk first so I could re-parse it without hitting the site again.
- **Player stats** needed **Selenium**. The per-game table loads fully only after the page has been rendered and scrolled, so I used headless-style Chrome options (eager page load, no images, no extensions), waited for the `per_game_stats` table explicitly, and skipped any season already saved — which made the scraper safe to restart if it failed halfway.
- Tables were parsed with BeautifulSoup and `pd.read_html`. Basketball Reference adds extra header rows (`over_header`, `thead`) and repeats the column header inside long tables, so those rows had to be removed before the data was usable.

## 4. Cleaning and Joining

1. **Header and summary rows.** I removed repeated `Player` header rows and the `League Average` row, then checked that no `Team == "Team"` rows remained.
2. **Hall of Fame asterisks.** Player names like `Michael Jordan*` were stripped to `Michael Jordan`, otherwise they wouldn't match the MVP table.
3. **Traded players.** A player who changed teams mid-season appears once per team plus once as a combined row (`2TM`, `3TM`, …, up to `5TM`). I kept only the combined row, since that's the full-season line voters see, and set its team to the **last team he played for**.
4. **Team names.** Player tables use abbreviations (`PHO`, `CHO`, `NOK`), while standings use full names (`Phoenix Suns`). I mapped them with `nicknames.txt`, which also covers relocated and renamed franchises (Seattle SuperSonics, Vancouver Grizzlies, New Orleans/Oklahoma City Hornets, Washington Bullets).
5. **Merging.** Players were outer-joined with MVP votes on `Player` + `Year`, then with standings on `Team` + `Year`. Players with no votes get a share of 0.
6. **Types.** Everything came in as text, so I converted numeric columns explicitly. Games behind uses `—` for the division leader, which I treated as 0.
7. **Missing shooting percentages.** Columns like `3P%` are blank when a player took no attempts. I filled them with 0 before modeling.

The final dataset (`player_mvp_stats.csv`) has one row per player per season with 41 columns.

## 5. What I Learned from EDA

1. **Raw scoring isn't the whole story.** The league's top scorer only sometimes won MVP — for example, Allen Iverson averaged 33.0 points in 2006 and received almost no votes, while his team finished below .500.
2. **Simple correlations are weak.** The strongest single-stat correlations with `Share` were free-throw attempts (0.32) and points (0.28). Team win percentage was only 0.12, but that's partly because every teammate of an MVP shares the same win percentage.
3. **Scoring levels change across eras.** Points, assists and especially three-pointers per game have shifted a lot since 1991, so a raw number means different things in different seasons. This motivated the era-adjusted features below.

## 6. Methodology

### 6.1 Features

| Group | Features |
|---|---|
| Player box score | Age, games, starts, minutes, shooting splits, rebounds, assists, steals, blocks, turnovers, fouls, points |
| Team context | W, L, W/L%, games behind, points scored/allowed per game, SRS |
| Era-adjusted ratios | `PTS`, `AST`, `STL`, `BLK`, `3P` divided by that season's league average |

I left out the voting columns (`Pts Won`, `Pts Max`) and the `Awards` text column, because they contain the answer.

### 6.2 Validation strategy

A random train/test split would let the model learn from future seasons, so I used a **year-by-year backtest**: to predict season *Y*, the model is trained only on seasons before *Y*. I start in 1996 so the first model has five seasons of history, which gives 30 test seasons.

### 6.3 Metric

Mean squared error looked great (0.0025 on 2025), but only because nearly every share is 0 — it barely reflects whether the top of the ranking is right. Instead I used **average precision** over the actual top five:

- Sort players by predicted share.
- Walk down the list; every time I hit one of the real top-five vote-getters, record precision at that point.
- Average those values.

An AP of 1.0 means the real top five were predicted as the top five. Players the model ranks far too low pull the score down sharply.

### 6.4 Models

| Model | Settings |
|---|---|
| Ridge regression | `alpha=0.1` |
| Random forest | 50 trees, `min_samples_split=5`, `random_state=1` |

Neither model is tuned yet; these are starting values.

## 7. Results

All numbers are averaged over the 30 backtest seasons (1996–2025).

| Model | Features | Mean AP | Top pick = actual MVP |
|---|---|---|---|
| Ridge | Box score + team | 0.721 | 10 / 30 |
| Ridge | + era-adjusted ratios | 0.727 | 10 / 30 |
| **Random forest** | + era-adjusted ratios | **0.740** | **16 / 30** |

![Average precision per season for Ridge and random forest, 1996–2025](images/ap_by_season.png)

*Both models use the box-score, team and era-adjusted features.*

A few things I noticed:
- **The random forest is more consistent.** Its worst season was 0.49 (2008), while Ridge dropped to about 0.36 in both 1997 and 1999. The averages are close, but the random forest has fewer very bad seasons.
- **The random forest is better at the part that matters most.** Its mean AP is only slightly higher, but it put the real MVP first in 16 seasons compared with 10 for Ridge.
- **Era-adjusted ratios helped a little** (0.721 → 0.727 for Ridge).
- **The Ridge model's biggest misses are pass-first guards on winning teams.** Steve Nash (MVP in 2005 and 2006) was predicted as low as 47th, and Jason Kidd, who finished 2nd in 2002, was predicted 52nd. Their value showed up in team results more than in their own scoring, which a box-score model struggles to capture. The random forest handled them better; its biggest misses were Chris Paul in 2021 (predicted 37th), Joakim Noah in 2014 (34th) and Kevin Garnett in 2008 (26th).
- **2025 as an example:** Ridge ranked Giannis Antetokounmpo, Nikola Jokić and Shai Gilgeous-Alexander as its top three — exactly the real top three, but in the wrong order (SGA won).

**A bug I found while checking my results.** My first version of the `backtest` function fitted the model passed in but called `reg.predict` instead of `model.predict`. For the random forest run, that meant the predictions actually came from a Ridge model that had already been trained on data through 2024 — so earlier seasons were being predicted by a model that had seen them. That run reported 0.752. After fixing it, the honest random forest score is **0.740**. The difference is small, but it was a good reminder that a leak can make results look better without looking suspicious.

## 8. How to Run

**Prerequisites:** Python 3.11+ and Google Chrome (for the Selenium step).

**1. Set up the environment**
```bash
git clone https://github.com/rmansi/NBA-MVP-prediction.git
cd NBA-MVP-prediction
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**2. Scrape the data** — run `web_scraping.ipynb`. It creates `mvp/`, `player/` and `team/` folders of saved HTML, then writes `mvps.csv`, `players.csv` and `teams.csv`. This takes a while because of the pauses between requests; please keep them in place. Sports Reference allows about 20 requests per minute on its sites and may block clients that go faster.

**3. Clean and join** — run `data_cleaning.ipynb` to produce `player_mvp_stats.csv`.

**4. Train and backtest** — run `predicting_mvp_nba_player.ipynb`.

**About the data files.** The scraped HTML and CSVs aren't included in this repo. Sports Reference's [data use policy](https://www.sports-reference.com/data_use.html) restricts redistributing its data, so the notebooks recreate everything from the source instead.

## 9. Project Structure

```
├── web_scraping.ipynb               # requests + Selenium scraping, HTML → CSV
├── data_cleaning.ipynb              # dedupe, team-name mapping, merges, EDA
├── predicting_mvp_nba_player.ipynb  # features, Ridge / random forest, backtest
├── nicknames.txt                    # team abbreviation → full name
├── images/ap_by_season.png          # backtest chart used in this README
├── requirements.txt
└── .gitignore                       # excludes scraped HTML and generated CSVs
```

Running the notebooks also creates `mvp/`, `player/`, `team/`, `mvps.csv`, `players.csv`, `teams.csv` and `player_mvp_stats.csv` locally.

## 10. Limitations and Next Steps

| Limitation | What I'd do next |
|---|---|
| Hyperparameters aren't tuned | Tune on earlier seasons only, so the backtest scores stay honest |
| Ridge runs on unscaled features | Standardize features so the penalty treats them equally and coefficients can be compared |
| Per-game stats only | Add advanced stats (Win Shares, BPM, VORP), which voters and analysts lean on heavily |
| Traded players are assigned their last team's record | Weight team stats by games played for each team |
| 2026 isn't predicted yet | The 2026 player stats weren't in my saved dataset; re-scrape and score the current season |
| Voting narratives aren't modeled | Features like previous MVP wins or a team's improvement over last season could help capture "voter fatigue" and breakout stories |

## 11. Credit

This project follows the structure of Dataquest's NBA MVP prediction tutorial by Vik Paruchuri. I extended it by switching the player-stats scraper to Selenium with restartable downloads, handling players traded across up to five teams, extending the data through the 2025 season, comparing models over a 30-season backtest, and finding and fixing the evaluation bug described in the Results section.

Data comes from [Basketball Reference](https://www.basketball-reference.com/), part of Sports Reference. I used it for personal, non-commercial learning and don't redistribute it here; see their [data use policy](https://www.sports-reference.com/data_use.html).

**Author:** Mansi Rajput — MS Data Science, University of Michigan–Dearborn · [GitHub](https://github.com/rmansi)

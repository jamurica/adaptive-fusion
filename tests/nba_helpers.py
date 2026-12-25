"""An artificial basketball league with the columns of NBA.com, and games written by hand."""

import csv

import numpy as np

from adaptive_fusion.nba_data import PLAYERS, TEAMS, USED_COLUMNS, Games, file_path, join_games

N_TEAMS, N_PLAYERS = 30, 10
SHARES = np.array([36, 34, 32, 30, 28, 24, 20, 16, 12, 8]) / 240  # minutes of the ten players


def make_nba_tables(seasons, days=26, seed=0):
    """Return the team and player rows of every season: {(season, kind): table}.

    Every team has its own strength, so the winner can be partly predicted from the past. On some
    days there are no games, and every player misses about one game in ten.
    """
    rng = np.random.default_rng(seed)
    tables = {}
    for season in seasons:
        year = int(season[:4])
        strength = rng.normal(0, 8, size=N_TEAMS)
        rows = {TEAMS: [], PLAYERS: []}
        day, number = np.datetime64(f"{year}-10-20"), 0
        for _ in range(days):
            day = day + np.timedelta64(int(rng.integers(1, 3)), "D")
            order = rng.permutation(N_TEAMS)
            for g in range(int(rng.integers(3, 9))):
                number += 1
                game = f"002{year % 100:02d}{number:05d}"
                rows_of_game(rows, rng, strength, season, game, day, order[2 * g : 2 * g + 2])
        for kind, values in rows.items():
            names = USED_COLUMNS[kind]
            tables[season, kind] = {name: np.array([row[name] for row in values]) for name in names}
    return tables


def rows_of_game(rows, rng, strength, season, game, day, pair):
    home, away = pair
    points = [int(p) for p in rng.normal(105, 8, size=2) + strength[pair] + (3, 0)]
    if points[0] == points[1]:
        points[0] += 1
    matchups = f"T{home} vs. T{away}", f"T{away} @ T{home}"
    for side, team in enumerate(pair):
        team_id = str(1000 + team)
        common = {"SEASON_ID": f"2{season[:4]}", "TEAM_ID": team_id, "GAME_ID": game}
        rows[TEAMS].append(
            {
                **common,
                "GAME_DATE": str(day),
                "MATCHUP": matchups[side],
                "WL": "W" if points[side] > points[1 - side] else "L",
                "FGA": float(rng.integers(75, 95)),
                "FTA": float(rng.integers(10, 30)),
                "OREB": float(rng.integers(5, 15)),
                "TOV": float(rng.integers(8, 20)),
                "PTS": float(points[side]),
            }
        )
        present = np.flatnonzero(rng.uniform(size=N_PLAYERS) > 0.1)
        if len(present) == 0:
            present = np.array([0])
        minutes = np.round(240 * SHARES[present] / SHARES[present].sum())
        scored = np.full(len(present), points[side] // len(present))
        scored[0] += points[side] - scored.sum()
        for i, player in enumerate(present):
            row = {"PLAYER_ID": f"{team_id}{player}", "MIN": minutes[i], "PTS": float(scored[i])}
            rows[PLAYERS].append({**common, **row})


def write_nba(tables, directory):
    """Save the tables like the downloaded files, with one more column that nobody uses."""
    directory.mkdir(parents=True, exist_ok=True)
    for (season, kind), table in tables.items():
        n = len(table["GAME_ID"])
        columns = [[*values.tolist()] for values in table.values()]
        texts = [["" if v != v else str(v) for v in values] for values in columns]
        with open(file_path(directory, season, kind), "w", newline="", encoding="utf-8") as file:
            header = [*table, "VIDEO_AVAILABLE"]
            csv.writer(file).writerows([header, *zip(*texts, ["1"] * n, strict=True)])
    return directory


def copy_tables(tables):
    return {key: {n: v.copy() for n, v in table.items()} for key, table in tables.items()}


def games_by_hand(rows, min_games=1) -> Games:
    """Return games from rows: season, date, home, away, home points, away points, possessions."""
    tables, counts = {}, {}
    for season, day, home, away, home_points, away_points, possessions in rows:
        table = tables.setdefault(season, {name: [] for name in USED_COLUMNS[TEAMS]})
        counts[season] = counts.get(season, 0) + 1
        for team, points, lost, matchup in (
            (home, home_points, away_points, f"{home} vs. {away}"),
            (away, away_points, home_points, f"{away} @ {home}"),
        ):
            values = {
                "SEASON_ID": f"2{season[:4]}",
                "TEAM_ID": team,
                "GAME_ID": f"002{season[2:4]}{counts[season]:05d}",
                "GAME_DATE": day,
                "MATCHUP": matchup,
                "WL": "W" if points > lost else "L",
                "FGA": float(possessions),
                "FTA": 0.0,
                "OREB": 0.0,
                "TOV": 0.0,
                "PTS": float(points),
            }
            for name, value in values.items():
                table[name].append(value)
    arrays = {s: {n: np.array(v) for n, v in table.items()} for s, table in tables.items()}
    return join_games(arrays, min_games)

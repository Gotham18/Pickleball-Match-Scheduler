# %%
import math
import itertools
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Pickleball Match Scheduler", page_icon="🏓", layout="wide")


@dataclass
class Player:
    name: str
    rating: float


def normalize_name(name: str) -> str:
    return " ".join(name.strip().split())


def parse_players(multiline_text: str):
    players = []
    errors = []

    for idx, raw_line in enumerate(multiline_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            errors.append(f"Line {idx}: use format Name, Rating")
            continue

        name = normalize_name(parts[0])
        try:
            rating = float(parts[1])
        except ValueError:
            errors.append(f"Line {idx}: rating must be a number")
            continue

        if not name:
            errors.append(f"Line {idx}: player name cannot be blank")
            continue

        players.append(Player(name=name, rating=rating))

    seen = set()
    deduped = []
    for p in players:
        key = p.name.lower()
        if key in seen:
            errors.append(f"Duplicate player name found: {p.name}")
        else:
            seen.add(key)
            deduped.append(p)

    return deduped, errors


def build_all_possible_games(players):
    games = []
    for four in itertools.combinations(players, 4):
        a, b, c, d = four
        pairings = [
            ((a, b), (c, d)),
            ((a, c), (b, d)),
            ((a, d), (b, c)),
        ]
        for team1, team2 in pairings:
            games.append((team1, team2))
    return games


def player_names_from_game(game):
    (p1, p2), (p3, p4) = game
    return [p1.name, p2.name, p3.name, p4.name]


def team_rating_diff(game):
    (p1, p2), (p3, p4) = game
    return abs((p1.rating + p2.rating) - (p3.rating + p4.rating))


def repeated_partner_penalty(game, partner_count):
    (p1, p2), (p3, p4) = game
    return (
        partner_count[tuple(sorted((p1.name, p2.name)))]
        + partner_count[tuple(sorted((p3.name, p4.name)))]
    )


def repeated_opponent_penalty(game, opponent_count):
    (p1, p2), (p3, p4) = game
    penalty = 0
    for a in [p1.name, p2.name]:
        for b in [p3.name, p4.name]:
            penalty += opponent_count[tuple(sorted((a, b)))]
    return penalty


def rest_penalty(game, last_round_played, current_round):
    names = player_names_from_game(game)
    penalty = 0
    for name in names:
        gap = current_round - last_round_played.get(name, -99)
        if gap == 1:
            penalty += 2.5
        elif gap == 2:
            penalty += 0.5
    return penalty


def participation_balance_penalty(game, games_played):
    names = player_names_from_game(game)
    current_values = list(games_played.values())
    if not current_values:
        return 0
    min_gp = min(current_values)
    penalty = 0
    for name in names:
        penalty += max(0, games_played[name] - min_gp)
    return penalty


def score_game_candidate(game, games_played, partner_count, opponent_count, last_round_played, current_round):
    score = 0
    score += team_rating_diff(game) * 5.0
    score += repeated_partner_penalty(game, partner_count) * 8.0
    score += repeated_opponent_penalty(game, opponent_count) * 3.0
    score += rest_penalty(game, last_round_played, current_round) * 2.5
    score += participation_balance_penalty(game, games_played) * 6.0
    return score


def choose_best_games_for_round(available_games, courts, games_played, partner_count, opponent_count, last_round_played, current_round):
    scored = []
    for game in available_games:
        scored.append((
            score_game_candidate(game, games_played, partner_count, opponent_count, last_round_played, current_round),
            game,
        ))
    scored.sort(key=lambda x: x[0])

    selected = []
    used_players = set()
    for _, game in scored:
        names = set(player_names_from_game(game))
        if used_players.intersection(names):
            continue
        selected.append(game)
        used_players.update(names)
        if len(selected) == courts:
            break
    return selected


def generate_schedule(players, courts, hours, game_minutes):
    total_rounds = max(1, int((hours * 60) // game_minutes))

    games_played = defaultdict(int)
    partner_count = defaultdict(int)
    opponent_count = defaultdict(int)
    last_round_played = {}

    all_games = build_all_possible_games(players)
    rounds = []

    for r in range(1, total_rounds + 1):
        selected_games = choose_best_games_for_round(
            all_games,
            courts,
            games_played,
            partner_count,
            opponent_count,
            last_round_played,
            r,
        )

        if not selected_games:
            break

        for game in selected_games:
            (p1, p2), (p3, p4) = game
            for p in [p1, p2, p3, p4]:
                games_played[p.name] += 1
                last_round_played[p.name] = r

            partner_count[tuple(sorted((p1.name, p2.name)))] += 1
            partner_count[tuple(sorted((p3.name, p4.name)))] += 1

            for a in [p1.name, p2.name]:
                for b in [p3.name, p4.name]:
                    opponent_count[tuple(sorted((a, b)))] += 1

        rounds.append(selected_games)

    return rounds, games_played, partner_count, opponent_count


def rounds_to_dataframe(rounds, game_minutes):
    rows = []
    for round_idx, games in enumerate(rounds, start=1):
        start_min = (round_idx - 1) * game_minutes
        end_min = round_idx * game_minutes
        for court_idx, game in enumerate(games, start=1):
            (p1, p2), (p3, p4) = game
            rows.append({
                "Round": round_idx,
                "Court": court_idx,
                "Time Window (min)": f"{start_min}-{end_min}",
                "Team 1": f"{p1.name} ({p1.rating}) + {p2.name} ({p2.rating})",
                "Team 2": f"{p3.name} ({p3.rating}) + {p4.name} ({p4.rating})",
                "Team Rating Diff": round(team_rating_diff(game), 2),
            })
    return pd.DataFrame(rows)


def build_summary(players, games_played, partner_count, opponent_count):
    summary_rows = []
    for p in players:
        unique_partners = set()
        unique_opponents = set()

        for pair, count in partner_count.items():
            if count > 0 and p.name in pair:
                other = pair[0] if pair[1] == p.name else pair[1]
                unique_partners.add(other)

        for pair, count in opponent_count.items():
            if count > 0 and p.name in pair:
                other = pair[0] if pair[1] == p.name else pair[1]
                unique_opponents.add(other)

        summary_rows.append({
            "Player": p.name,
            "Rating": p.rating,
            "Games Played": games_played[p.name],
            "Unique Partners": len(unique_partners),
            "Unique Opponents": len(unique_opponents),
        })

    return pd.DataFrame(summary_rows).sort_values(["Games Played", "Unique Opponents", "Unique Partners", "Rating"], ascending=[False, False, False, True])


st.title("🏓 Pickleball Match Scheduler")
st.caption("Create balanced doubles matchups based on courts, players, ratings, and play time.")

with st.sidebar:
    st.header("Session Setup")
    courts = st.number_input("Number of courts", min_value=1, max_value=20, value=2, step=1)
    hours = st.number_input("Hours of play", min_value=0.5, max_value=12.0, value=2.0, step=0.5)
    game_minutes = st.slider("Minutes per game", min_value=8, max_value=20, value=11)

    st.markdown("### Input format")
    st.write("One player per line: `Name, Rating`")

example_players = """Alex, 3.5
Ben, 4.0
Chris, 3.0
Dana, 3.5
Emma, 4.5
Farah, 4.0
Gabe, 3.5
Hina, 3.0"""

player_text = st.text_area(
    "Players and ratings",
    value=example_players,
    height=260,
)

players, parse_errors = parse_players(player_text)

if parse_errors:
    for err in parse_errors:
        st.error(err)

if players and len(players) < 4:
    st.warning("At least 4 players are required for doubles scheduling.")

if players and len(players) >= 4:
    max_active_slots = courts * 4
    if len(players) < max_active_slots:
        st.info(
            f"You have {len(players)} players and {courts} courts. Not every court can be filled every round."
        )

    if st.button("Generate Schedule", type="primary"):
        rounds, games_played, partner_count, opponent_count = generate_schedule(
            players=players,
            courts=int(courts),
            hours=float(hours),
            game_minutes=int(game_minutes),
        )

        if not rounds:
            st.error("Could not generate a schedule with the provided inputs.")
        else:
            schedule_df = rounds_to_dataframe(rounds, int(game_minutes))
            summary_df = build_summary(players, games_played, partner_count, opponent_count)

            total_games = len(schedule_df)
            total_rounds = schedule_df["Round"].nunique() if not schedule_df.empty else 0

            c1, c2, c3 = st.columns(3)
            c1.metric("Rounds Scheduled", total_rounds)
            c2.metric("Games Scheduled", total_games)
            c3.metric("Players", len(players))

            st.subheader("Schedule")
            st.dataframe(schedule_df, use_container_width=True)

            st.subheader("Player Balance Summary")
            st.dataframe(summary_df, use_container_width=True)

            csv = schedule_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download schedule as CSV",
                data=csv,
                file_name="pickleball_schedule.csv",
                mime="text/csv",
            )

            st.subheader("Notes")
            st.write(
                "This scheduler uses a greedy balancing approach. It prioritizes even games played,"
                " variety in partners and opponents, short rest balancing, and team rating fairness."
                " For most recreational sessions, this is a strong practical solution."
            )
else:
    st.info("Enter at least 4 players to build a schedule.")


# %%




#!/usr/bin/env python3
"""
Human data processing for the five ability pairs (main experiment + second round).

This script does everything that concerns the raw human data, so that the figure scripts
only read its outputs:

    (100%,100%)  (70%,40%)  (40%,20%)  (20%,100%)  (10%,10%)   x   Open / PB map
    labelled (walking speed of player 1, cutting speed of player 2)

Steps
  1. Read the human batches (zips / CSVs / folders) in the canonical batch order.
  2. Select the analysed teams: the first --n_teams (70) games of each ability pair x map, sorted
     by game_start_time (ties / missing times keep the CSV order), restricted to the game version
     '_ability_hints_large_map_with_collision' on baseline_division_of_labor_large (Open) and
     encouraged_division_of_labor_large (PB).
     With --all_teams, EVERY available game of each ability pair x map is used instead (the number
     of teams then differs between conditions; default prefix 'human_all' so the 70-team files
     are not overwritten).
     With --exclude_idle, games in which a player is idle are skipped BEFORE ranking, so the first
     70 NON-idle games are taken (an idle game is replaced by the next one by start time; default
     prefix 'human_noidle', or 'human_all_noidle' together with --all_teams).
     With --selected_games, the game_ids of a CSV (one column per condition, e.g. an earlier
     <prefix>_selected_games.csv or Rachael's list) are used for the conditions it contains.
     With --selected_games_only false (default), every condition NOT in the file is filled by the
     normal selection above (first 70, or --all_teams / --exclude_idle if given); with
     --selected_games_only true, only the games of the file are used.
  3. Per team (TEST phase only, or every phase with --phase all): deliveries, cuts and number of
     logged actions per player. Deliveries follow --delivery_def:
         deliver_action (default)  rows with action == 'deliver'
         deliver_long              rows whose action_long contains 'deliver'
         score_change              sum of the positive player_score_change values
         final_score               last player_score of the player (by tick)
     All of them are written to <prefix>_teams.csv (score_<method>, plus score_overall_final =
     last overall_score of the team) and compared in the report, so you can see whether the choice
     matters. Non-default choices are added to the prefix (e.g. human_score_change_teams.csv).
     Also per player: number of logged actions (n_actions_1 / n_actions_2, used to detect idle
     players); per team: game score, specialization index
         S = 100 * | (D1 - D2)/(D1 + D2) + (C2 - C1)/(C1 + C2) | / 2   (0 if no delivery or no cut)
  4. Per participant (one row per player seat of a selected team): age, sex, ethnicity
     (simplified), country of birth, country of residence, nationality, read from every CSV that
     holds these columns (Prolific export merged into the action logs).
  5. Summaries: data audit, demographics (age: n, mean, SD, median, IQR, range; categorical
     variables: n and % per category, most frequent category), a LaTeX table for the SI and a
     draft sentence for Methods.

Outputs (in --output_dir, file names start with --prefix, default 'human'):
  <prefix>_teams.csv            one row per selected team -- the human input of
                                fig_sm_ability_pairs_humans_rl.py, fig_sm_marl_ablation.py and
                                fig4_human_vs_rl_gridmap.py (same columns as before, plus
                                n_actions_1/2, n_available = games available in the condition,
                                selection = 'first 70' | 'all' | 'selected_games', with
                                ' non-idle' appended under --exclude_idle; rank_available = rank
                                among all available games, n_available_nonidle)
  <prefix>_selected_games.csv   one column per condition with the selected game_ids (row = team 1..70)
  <prefix>_participants.csv     one row per participant (player seat) with condition and demographics
                                (no Prolific IDs unless --keep_prolific_ids)
  <prefix>_demographics.csv     tidy summary: group x variable x category -> n, %, (age statistics)
  <prefix>_demographics_table.tex   LaTeX table (main experiment, second round, all)
  <prefix>_report.txt           audit + demographics in text form

Usage
    python3 human_data_processing.py --human_data ./data/human_data/ --output_dir ./figures
    # every available game per condition (-> ./figures/human_all_teams.csv, ...):
    python3 human_data_processing.py --human_data ./data/human_data/ --all_teams
    # first 70 NON-idle games per condition (-> ./figures/human_noidle_teams.csv, ...):
    python3 human_data_processing.py --human_data ./data/human_data/ --exclude_idle
    # same teams as an earlier run:
    python3 human_data_processing.py --human_data ./data/human_data/ --selected_games ./figures/human_selected_games.csv
    # Rachael's 280 games for the 4 main conditions + first 70 for every other condition:
    python3 human_data_processing.py --human_data ./data/human_data/ --selected_games ./figures/rachael_cogsci_selected_games.csv
    # only Rachael's games:
    python3 human_data_processing.py --human_data ./data/human_data/ --selected_games ./figures/rachael_cogsci_selected_games.csv \
        --selected_games_only true

Author: Samuel Lozano
"""

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_stats as ps                                   # noqa: E402

# ===========================================================================
# 0. CONDITIONS (imported by the figure scripts, so every script uses the same definitions)
# ===========================================================================
PAIRS = [(1.0, 1.0), (0.7, 0.4), (0.4, 0.2), (0.2, 1.0), (0.1, 0.1)]
HA = (1.0, 1.0)
MAIN_MA = (0.4, 0.2)
MA_PAIRS = [p for p in PAIRS if p != HA]
MAPS = ["Open", "PB"]
MAP_NAMES = {"baseline_division_of_labor_large": "Open",
             "encouraged_division_of_labor_large": "PB"}
HUMAN_SUFFIX = "_ability_hints_large_map_with_collision"


def pair_label(p, tex=False):
    a, b = int(round(p[0] * 100)), int(round(p[1] * 100))
    return rf"({a}\%, {b}\%)" if tex else f"({a}%, {b}%)"


def pair_key(w, c):
    """Snap a (walk, cut) pair to the canonical PAIRS entry (or None)."""
    for p in PAIRS:
        if abs(p[0] - float(w)) < 1e-6 and abs(p[1] - float(c)) < 1e-6:
            return p
    return None


def round_of(p):
    return "Main experiment" if p in (HA, MAIN_MA) else "Second round"


# ===========================================================================
# 1. READING THE FILES
# ===========================================================================
_COND_RE = re.compile(r"\[p\((\d+), (\d+)\)_cs\(([\d.]+)\)_ws\(([\d.]+)\)\]_"
                      r"\[p\((\d+), (\d+)\)_cs\(([\d.]+)\)_ws\(([\d.]+)\)\](.*)$")
_USECOLS = ["game_id", "player_id", "prolific_id", "phase", "action", "action_long",
            "map_name", "condition", "game_start_time",
            "tick", "player_score", "player_score_change", "overall_score"]   # score columns: optional

# How the deliveries of a player are obtained (--delivery_def). All of them are computed and written
# to <prefix>_teams.csv (score_<method> = team total) so they can be compared; the chosen one gives
# D1 / D2, total_deliveries and the specialization index.
DELIVERY_DEFS = {
    "deliver_action": "rows with action == 'deliver' (one row per delivery event)",
    "deliver_long":   "rows whose action_long contains 'deliver' (e.g. 'deliver tomato_salad')",
    "score_change":   "sum of the positive player_score_change values (points actually scored)",
    "final_score":    "last player_score of the player in the phase (ordered by tick)",
}

HUMAN_BATCH_ORDER = [
    "combined_actions_with_demographics",
    "oct2026_new_condition_encouraged",
    "oct2026_new_condition_encouraged_2",
]

# Demographic variables: output name -> accepted column names (compared case-insensitively,
# ignoring spaces / underscores)
DEMO_VARS = {
    "age": ["Age"],
    "sex": ["Sex"],
    "ethnicity": ["Ethnicity simplified", "Ethnicity"],
    "country_of_birth": ["Country of birth"],
    "country_of_residence": ["Country of residence"],
    "nationality": ["Nationality"],
}
DEMO_LABELS = {"age": "Age", "sex": "Sex", "ethnicity": "Ethnicity (simplified)",
               "country_of_birth": "Country of birth", "country_of_residence": "Country of residence",
               "nationality": "Nationality"}
CATEGORICAL = ["sex", "ethnicity", "country_of_residence", "country_of_birth", "nationality"]
# Prolific placeholders for data that are no longer available -> missing
# ('Prefer not to say' is a real answer and is kept as a category)
MISSING_TOKENS = {"", "nan", "none", "null", "undefined", "consent_revoked", "data_expired"}
_ID_COLS = {"prolific_id": ["prolific_id", "Participant id", "participant_id"]}


def _norm(s):
    return re.sub(r"[\s_]+", "", str(s)).lower()


def parse_condition(cond: str):
    """'[p(1, 2)_cs(1.0)_ws(0.4)]_[p(5, 2)_cs(0.2)_ws(1.0)]_suffix' -> ((0.4, 0.2), suffix)."""
    m = _COND_RE.match(str(cond))
    if not m:
        return None, None
    cs1, ws1, cs2, ws2 = map(float, (m.group(3), m.group(4), m.group(7), m.group(8)))
    suffix = m.group(9)
    if cs1 == 1.0 and ws2 == 1.0:
        return (ws1, cs2), suffix
    if cs2 == 1.0 and ws1 == 1.0:
        return (ws2, cs1), suffix
    return None, suffix


def _batch_sort_key(path: Path):
    stem = path.stem
    if stem in HUMAN_BATCH_ORDER:
        return (0, HUMAN_BATCH_ORDER.index(stem), "", 0)
    m = re.match(r"^(.*?)(?:_(\d+))?$", stem)
    return (1, 0, m.group(1), int(m.group(2) or 0))


def order_human_paths(paths, keep_order=False):
    """Expand folders, drop duplicates and, unless keep_order, sort into the canonical batch order."""
    out, seen = [], set()
    for p in map(Path, paths):
        items = (sorted(q for q in p.iterdir() if q.suffix.lower() in (".zip", ".csv"))
                 if p.is_dir() else [p])
        for q in items:
            if not q.exists():
                print(f"[WARN] human data file not found: {q}")
                continue
            r = q.resolve()
            if r not in seen:
                seen.add(r)
                out.append(q)
    return out if keep_order else sorted(out, key=_batch_sort_key)


def _iter_action_sources(paths):
    """(label, file-like) for the action log of every file; inside a zip the slimmest variant."""
    pref = ["combined_actions.csv", "combined_actions_with_history.csv",
            "combined_actions_with_demographics.csv",
            "combined_actions_with_history_and_demographics.csv"]
    for p in map(Path, paths):
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                by_base = {Path(n).name: n for n in names}
                chosen = next((by_base[b] for b in pref if b in by_base), names[0] if names else None)
                if chosen is not None:
                    yield f"{p.name}:{chosen}", io.BytesIO(zf.read(chosen))
        elif p.suffix.lower() == ".csv":
            yield str(p), p


def _iter_all_csvs(paths):
    """(label, bytes) for every CSV, inside zips or given directly."""
    for p in map(Path, paths):
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as zf:
                for n in zf.namelist():
                    if n.lower().endswith(".csv"):
                        yield f"{p.name}:{n}", zf.read(n)
        elif p.suffix.lower() == ".csv":
            yield str(p), p.read_bytes()


def specialization_from_counts(D1, D2, C1, C2, undefined="zero"):
    if D1 + D2 == 0 or C1 + C2 == 0:
        return 0.0 if undefined == "zero" else np.nan
    return abs((D1 - D2) / (D1 + D2) + (C2 - C1) / (C1 + C2)) * 100 / 2


# ---------------------------------------------------------------------------
# idle players (shared with fig2_human_marl_comparison.py, which also applies it to MARL games)
# ---------------------------------------------------------------------------
IDLE_DEFINITIONS = ("any_action", "productive")


def idle_mask(df: pd.DataFrame, action_cols, del_cols, cut_cols, definition="any_action",
              min_actions=1) -> pd.Series:
    """True for every game in which AT LEAST ONE of the two players is idle.

    definition = 'any_action' : a player is idle if they logged fewer than min_actions actions
                                (test phase for humans, actions file for MARL agents);
                 'productive' : a player is idle if cuts + deliveries < min_actions
                                (they never cut nor delivered anything).
    A player missing from the data (e.g. a team with one recorded player) counts as idle."""
    cols = list(action_cols) if definition == "any_action" else list(del_cols) + list(cut_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"idle_mask({definition!r}): missing columns {missing}")
    num = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    per_player = num if definition == "any_action" else num[:, :2] + num[:, 2:]
    return pd.Series((per_player < min_actions).any(axis=1), index=df.index)


# ===========================================================================
# 2. TEAM SELECTION AND PER-TEAM METRICS
# ===========================================================================
def read_selected_games(path: Path) -> dict:
    """<prefix>_selected_games.csv -> {game_id: (pair, map, rank)}."""
    df = pd.read_csv(path, dtype=str)
    if "team" in df.columns:
        df = df.set_index("team")
    lab = {f"{mp} {pair_label(p)}": (p, mp) for mp in MAPS for p in PAIRS}
    out = {}
    for col in df.columns:
        key = lab.get(col.strip())
        if key is None:
            print(f"[WARN] unknown column in {path.name}: {col!r} (ignored)")
            continue
        for rank, gid in enumerate(df[col].dropna().str.strip(), start=1):
            out[gid] = (key[0], key[1], rank)
    return out


def load_human_teams(paths, n_teams=70, cut_def="start_cutting", spec_undefined="zero",
                     preselected=None, audit=None, exclude_idle=None, delivery_def="deliver_action",
                     phase="test", selected_only=True):
    """Return (teams, seats): one row per selected team, one row per player seat.
    n_teams = None -> every available game of each ability pair x map.
    exclude_idle = (definition, min_actions) -> games with an idle player (idle_mask) are skipped
    BEFORE ranking, so the first n_teams NON-idle games of each condition are selected (an idle
    game is replaced by the next game by game_start_time).
    preselected ({game_id: (pair, map, rank)}): the conditions with game_ids in it take exactly those
    games; with selected_only=False every OTHER condition is filled by the normal selection
    (first n_teams / all, with exclude_idle if given), with selected_only=True they are left empty.
    delivery_def: key of DELIVERY_DEFS. phase: 'test' (rows with phase == 'test') or 'all'."""
    audit = audit if audit is not None else []
    frames, seen, file_rows = [], set(), []
    for label, fh in _iter_action_sources(paths):
        df = pd.read_csv(fh, usecols=lambda c: c in _USECOLS, dtype={"game_id": str, "player_id": str},
                         low_memory=False)
        df = df[df["game_id"].notna()]
        df["game_id"] = df["game_id"].str.strip()
        games = set(df["game_id"].unique())
        new_games = games - seen
        file_rows.append((label, len(df), len(games), len(games - new_games)))
        frames.append(df[df["game_id"].isin(new_games)].assign(source=label.split(":")[0]))
        seen |= new_games
    if not frames:
        raise SystemExit("No human CSV found in --human_data")
    raw = pd.concat(frames, ignore_index=True)

    audit.append("Files read (rows, games, games already loaded from an earlier file):")
    for label, nr, ng, ndup in file_rows:
        audit.append(f"  {label:<75} rows={nr:>7}  games={ng:>5}  duplicates={ndup:>4}")
    audit.append(f"  -> {raw['game_id'].nunique()} unique games in total")

    g0 = raw.groupby("game_id", sort=False).agg(condition=("condition", "first"), map_name=("map_name", "first"),
                                                start=("game_start_time", "first"), source=("source", "first"))
    # rank games by game_start_time (chronological); ties / unparseable times keep the CSV order
    g0["csv_order"] = np.arange(len(g0))
    g0["_start_dt"] = pd.to_datetime(g0["start"], errors="coerce", utc=True)
    g0["start_empty"] = g0["start"].isna() | g0["start"].astype(str).str.strip().isin(["", "nan", "NaT", "None"])
    g0["start_bad"] = ~g0["start_empty"] & g0["_start_dt"].isna()      # filled but not a readable time
    g0["has_start"] = g0["_start_dt"].notna()
    n_empty, n_bad = int(g0["start_empty"].sum()), int(g0["start_bad"].sum())
    if n_empty or n_bad:
        audit.append(f"[WARN] game_start_time: {n_empty} game(s) empty, {n_bad} filled but unparseable "
                     "(all games read); they are placed after all timed games (in CSV order)")
    g0 = g0.sort_values(["_start_dt", "csv_order"], kind="stable", na_position="last")
    g0["order"] = np.arange(len(g0))
    g0 = g0.drop(columns="_start_dt")
    parsed = g0["condition"].map(parse_condition)
    g0["suffix"] = parsed.map(lambda x: x[1])
    g0["map"] = g0["map_name"].map(MAP_NAMES)
    g0["pair_key"] = parsed.map(lambda x: pair_key(*x[0]) if x[0] else None)
    ok = (g0["suffix"] == HUMAN_SUFFIX) & g0["map"].notna() & g0["pair_key"].notna()

    audit.append("\nAll game versions found (games per condition x map); [USED] = analysed version:")
    for (cond, mp, used), n in g0.assign(used=ok).groupby(["condition", "map_name", "used"]).size().items():
        audit.append(f"  {'[USED]' if used else '      '} {n:>4}  {mp:<36} {cond}")

    # per-player test-phase counts of EVERY game (needed before the selection by the idle filter)
    players = raw.groupby("game_id")["player_id"].unique()
    pid_of = raw.groupby(["game_id", "player_id"])["prolific_id"].first()
    if phase == "test" and "phase" in raw.columns and raw["phase"].notna().any():
        test = raw[raw["phase"] == "test"]
    else:
        if phase == "test":
            audit.append("\n[WARN] no 'phase' column: every row is counted (as with --phase all)")
        test = raw
    if "tick" in test.columns:
        test = test.assign(_tick=pd.to_numeric(test["tick"], errors="coerce")) \
                   .sort_values(["game_id", "_tick"], kind="stable")
    if cut_def == "start_cutting":
        test = test.assign(_cut=test["action"].eq("start cutting"))
    else:
        test = test.assign(_cut=test["action_long"].astype(str).str.contains("cut", case=False))
    keys = ["game_id", "player_id"]
    per_player = {
        "deliver_action": test["action"].eq("deliver").groupby([test[k] for k in keys]).sum(),
        "deliver_long": test["action_long"].astype(str).str.contains("deliver", case=False)
                            .groupby([test[k] for k in keys]).sum(),
    }
    if "player_score_change" in test.columns and test["player_score_change"].notna().any():
        chg = pd.to_numeric(test["player_score_change"], errors="coerce").clip(lower=0).fillna(0)
        per_player["score_change"] = chg.groupby([test[k] for k in keys]).sum()
    if "player_score" in test.columns and test["player_score"].notna().any():
        ps = pd.to_numeric(test["player_score"], errors="coerce")
        per_player["final_score"] = ps.groupby([test[k] for k in keys]).last().fillna(0)
    overall_final = (pd.to_numeric(test["overall_score"], errors="coerce").groupby(test["game_id"]).last()
                     if "overall_score" in test.columns and test["overall_score"].notna().any() else None)
    if delivery_def not in per_player:
        raise SystemExit(f"--delivery_def {delivery_def}: the column it needs is not in the human data "
                         f"(available here: {', '.join(per_player)})")
    del_cnt = per_player[delivery_def]
    cnt = test.groupby(keys)[["_cut"]].sum()
    n_act = test.groupby(keys).size()                             # every logged action of the phase

    def _num(v):
        v = float(v)
        return int(v) if v.is_integer() else v
    test_games = set(test["game_id"].unique())

    def counts(gid):
        pl = sorted(players[gid])
        D = [_num(del_cnt.get((gid, p), 0)) for p in pl] + [0, 0]
        C = [int(cnt["_cut"].get((gid, p), 0)) for p in pl] + [0, 0]
        A = [int(n_act.get((gid, p), 0)) for p in pl] + [0, 0]
        return pl, D, C, A

    sel = g0[ok].copy()
    sel["rank_available"] = sel.groupby(["pair_key", "map"]).cumcount()
    avail = sel.groupby(["pair_key", "map"]).size()
    c4 = pd.DataFrame([dict(zip(["D1", "D2", "C1", "C2", "n_actions_1", "n_actions_2"],
                                (lambda c: c[1][:2] + c[2][:2] + c[3][:2])(counts(g))))
                       for g in sel.index], index=sel.index)
    sel["idle"] = False
    if exclude_idle is not None:
        idef, imin = exclude_idle
        sel["idle"] = idle_mask(c4, ["n_actions_1", "n_actions_2"], ["D1", "D2"], ["C1", "C2"], idef, imin)
        pool = sel[~sel["idle"]].copy()
        idle_txt = (f"; games with a player with < {imin} "
                    + ("logged test-phase actions" if idef == "any_action" else "cuts + deliveries")
                    + " are skipped (replaced by the next game)")
        tag = " non-idle"
    else:
        pool, idle_txt, tag = sel, "", ""
    pool["rank"] = pool.groupby(["pair_key", "map"]).cumcount()
    avail_ok = pool.groupby(["pair_key", "map"]).size()
    # normal selection (used for every condition without preselected games)
    if n_teams is None:
        kept_norm = pool.copy()
        sel_norm = "all" + tag
        how_norm = f"ALL available{tag} teams (--all_teams), sorted by game_start_time{idle_txt}"
    else:
        kept_norm = pool[pool["rank"] < n_teams].copy()
        sel_norm = f"first {n_teams}{tag}"
        how_norm = f"first {n_teams}{tag} teams, sorted by game_start_time{idle_txt}"
    kept_norm["_sel"] = sel_norm
    covered = set()                      # (pair, map) conditions taken from --selected_games
    if preselected is None:
        kept = kept_norm
        selection = sel_norm
        how = how_norm.replace(" teams", " teams per ability pair x map", 1)
    else:
        selection = "selected_games"
        missing = sorted(set(preselected) - set(g0.index))
        if missing:
            audit.append(f"\n[WARN] {len(missing)} game_id(s) of --selected_games not found in the data: "
                         + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
        kept_pre = g0.loc[[g for g in preselected if g in g0.index]].copy()
        bad = [g for g in kept_pre.index
               if (kept_pre.at[g, "pair_key"], kept_pre.at[g, "map"]) != preselected[g][:2]]
        if bad:
            audit.append(f"[WARN] {len(bad)} game_id(s) whose condition in the data differs from "
                         f"--selected_games: {', '.join(bad[:20])}")
        kept_pre["rank"] = [preselected[g][2] - 1 for g in kept_pre.index]
        kept_pre["rank_available"] = sel["rank_available"].reindex(kept_pre.index)
        kept_pre["pair_key"] = [preselected[g][0] for g in kept_pre.index]
        kept_pre["map"] = [preselected[g][1] for g in kept_pre.index]
        kept_pre["_sel"] = "selected_games"
        covered = {v[:2] for v in preselected.values()}
        if selected_only:
            kept = kept_pre
            how = ("game_ids of --selected_games only (--selected_games_only true); "
                   "conditions not in the file are left empty")
        else:
            fill = kept_norm[[(pk, mp) not in covered
                              for pk, mp in zip(kept_norm["pair_key"], kept_norm["map"])]]
            kept = pd.concat([kept_pre, fill])
            how = ("game_ids of --selected_games for the conditions in the file; every other condition: "
                   + how_norm + " (--selected_games_only false)")
        if exclude_idle is not None:
            audit.append("\n[NOTE] --exclude_idle only applies to the conditions NOT taken from "
                         "--selected_games (those teams are fixed)")

    no_test = sorted(set(kept.index) - test_games)

    rows, seats = [], []
    for gid, r in kept.iterrows():
        pl, D, C, A = counts(gid)
        p_key = r["pair_key"]
        rows.append({
            "game_id": gid, "walk": p_key[0], "cut": p_key[1], "map": r["map"],
            "rank": int(r["rank"]) + 1, "order": int(r["order"]),
            "game_start_time": r["start"], "source_file": r["source"], "n_players": len(pl),
            "prolific_ids": ";".join(str(pid_of.get((gid, p))) for p in pl),
            "total_deliveries": sum(D[:2]),
            "D1": D[0], "D2": D[1], "C1": C[0], "C2": C[1],
            "specialization_index": specialization_from_counts(D[0], D[1], C[0], C[1], spec_undefined),
            "spec_undefined": (D[0] + D[1] == 0) or (C[0] + C[1] == 0),
            "n_actions_1": A[0], "n_actions_2": A[1],
            "delivery_def": delivery_def, "phase_counted": phase,
            **{f"score_{m}": _num(sum(v.get((gid, p), 0) for p in pl)) for m, v in per_player.items()},
            "score_overall_final": (_num(overall_final.get(gid, np.nan))
                                    if overall_final is not None and pd.notna(overall_final.get(gid, np.nan))
                                    else np.nan),
            "n_available": int(avail.get((p_key, r["map"]), 0)),
            "n_available_nonidle": (int(avail_ok.get((p_key, r["map"]), 0))
                                    if r["_sel"] != "selected_games" and tag else np.nan),
            "rank_available": (int(r["rank_available"]) + 1 if pd.notna(r.get("rank_available")) else np.nan),
            "selection": r["_sel"],
        })
        for k, p in enumerate(pl, start=1):
            seats.append({"game_id": gid, "player_id": str(p), "seat": k,
                          "prolific_id": str(pid_of.get((gid, p))),
                          "map": r["map"], "walk": p_key[0], "cut": p_key[1], "pair": pair_label(p_key),
                          "round": round_of(p_key), "team_rank": int(r["rank"]) + 1})
    teams = pd.DataFrame(rows).sort_values("order").reset_index(drop=True)
    seats = pd.DataFrame(seats)
    order = dict(zip(teams["game_id"], teams["order"]))
    seats = (seats.assign(_o=seats["game_id"].map(order)).sort_values(["_o", "seat"])
                  .drop(columns="_o").reset_index(drop=True))          # same (start-time) order as teams

    audit.append(f"\nDeliveries: --delivery_def {delivery_def} = {DELIVERY_DEFS[delivery_def]}")
    audit.append(f"Phase counted: {phase}")
    audit.append(f"Deliveries and cuts are counted in "
                 f"{'phase == test' if phase == 'test' else 'every phase'}; "
                 f"selected games without any counted row: {len(no_test)}"
                 + (f" -> {', '.join(map(str, no_test))}" if no_test else ""))
    audit.append(f"\nSelection: {how}:")
    audit.append("  (game_start_time line: 'used with time' = selected games whose game_start_time is filled and "
                 "readable; 'candidates' = games considered for the condition before ranking (analysed version"
                 + (", non-idle" if tag else "") + "); 'empty left out' = candidates with an empty "
                 "game_start_time that are NOT selected because they are ranked after the timed games)")
    tot = dict(used=0, used_ok=0, cand=0, cand_empty=0, empty_out=0, cand_bad=0, bad_out=0)

    def start_stats(p, mp, sub, is_pre):
        cand = (sel if is_pre else pool)
        cand = cand[(cand["pair_key"] == p) & (cand["map"] == mp)]
        out = ~cand.index.isin(sub.index)
        return dict(used=len(sub), used_ok=int(g0.loc[sub.index, "has_start"].sum()),
                    cand=len(cand), cand_empty=int(cand["start_empty"].sum()),
                    empty_out=int((cand["start_empty"] & out).sum()),
                    cand_bad=int(cand["start_bad"].sum()), bad_out=int((cand["start_bad"] & out).sum()))

    for p in PAIRS:
        for mp in MAPS:
            sub = kept[(kept["pair_key"] == p) & (kept["map"] == mp)]
            k = len(sub)
            is_pre = (p, mp) in covered
            src = ("[selected_games] " if is_pre else
                   (f"[{sel_norm}] " if preselected is not None and k else ""))
            flag = ("" if n_teams is None or is_pre or k == n_teams or (preselected is not None and selected_only)
                    else f"   <-- {k} teams (expected {n_teams})")
            span = f"{str(sub['start'].min())[:10]} .. {str(sub['start'].max())[:10]}" if k else ""
            idle_part = ""
            if tag and not is_pre:
                cond = sel[(sel["pair_key"] == p) & (sel["map"] == mp)]
                last = sub["rank_available"].max() if k else -1
                skipped = int((cond["idle"] & (cond["rank_available"] <= last)).sum())
                idle_part = (f"non-idle={int(avail_ok.get((p, mp), 0)):>4}  "
                             f"idle skipped={skipped:>3}  ")
            audit.append(f"  {pair_label(p):<12} {mp:<4}  available={int(avail.get((p, mp), 0)):>4}  "
                         f"{idle_part}used={k:>3}  {src}dates {span}{flag}")
            # game_start_time coverage: selected games, and candidates left out for an empty time
            st = start_stats(p, mp, sub, is_pre)
            audit.append(f"        game_start_time: used with time={st['used_ok']:>3}/{k:<3}"
                         f"  candidates={st['cand']:>4}  candidates empty={st['cand_empty']:>3}"
                         f"  empty left out={st['empty_out']:>3}"
                         + (f"  unparseable={st['cand_bad']} (left out {st['bad_out']})" if st['cand_bad'] else ""))
            for key in tot:
                tot[key] += st[key]
            if k:
                audit.append("        from: " + ", ".join(f"{s}={n}" for s, n in
                                                         sub.groupby("source", sort=False).size().items()))
    audit.append(f"  TOTAL game_start_time: selected with time={tot['used_ok']}/{tot['used']} "
                 f"(without={tot['used'] - tot['used_ok']}); candidates={tot['cand']}, "
                 f"empty={tot['cand_empty']}, empty left out={tot['empty_out']}"
                 + (f"; unparseable={tot['cand_bad']} (left out {tot['bad_out']})" if tot['cand_bad'] else ""))
    return teams, seats


def delivery_comparison(teams: pd.DataFrame, chosen: str) -> list[str]:
    """Report block: mean game score per condition under every delivery definition, and the number
    of teams whose score differs from the chosen one."""
    cols = [c for c in teams.columns if c.startswith("score_")]
    out = ["\nGame score under every delivery definition (team mean; [n] = teams whose score differs from "
           f"the chosen one, {chosen}):"]
    if not cols:
        return out + ["  (no score columns)"]
    names = [c[len("score_"):] for c in cols]
    out.append(f"  {'condition':<18}" + "".join(f"{n:>24}" for n in names))
    ref = teams[f"score_{chosen}"]
    for (w, c, mp), g in teams.groupby(["walk", "cut", "map"]):
        cells = []
        for col in cols:
            v = pd.to_numeric(g[col], errors="coerce")
            if v.notna().sum() == 0:
                cells.append(f"{'n/a':>24}")
                continue
            ndiff = int((v.notna() & (v != ref[g.index])).sum())
            cells.append(f"{f'{v.mean():.2f} [{ndiff}]':>24}")
        out.append(f"  {pair_label((w, c)) + ' ' + mp:<18}" + "".join(cells))
    n_any = int(sum(((pd.to_numeric(teams[c], errors="coerce") != ref) &
                     teams[c].notna()).sum() for c in cols))
    out.append("  -> all definitions agree for every team" if n_any == 0 else
               "  -> the definitions DISAGREE for some teams: check them before choosing (see the "
               "score_* columns of the teams file)")
    return out


def _str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if str(v).strip().lower() in ("true", "t", "yes", "y", "1"):
        return True
    if str(v).strip().lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {v!r}")


def write_selected_games(teams: pd.DataFrame, path: Path) -> str:
    table = {}
    for mp in MAPS:
        for p in PAIRS:
            g = teams[(teams["walk"] == p[0]) & (teams["cut"] == p[1]) & (teams["map"] == mp)].sort_values("rank")
            table[f"{mp} {pair_label(p)}"] = pd.Series(g["game_id"].to_list(), dtype=object)
    df = pd.DataFrame(table)
    df.index = pd.RangeIndex(1, len(df) + 1, name="team")
    df.to_csv(path)
    dup = teams["game_id"][teams["game_id"].duplicated()].unique()
    return (f"  game_id: all {len(teams)} selected games unique  OK" if not len(dup) else
            f"  game_id: {len(dup)} game_id(s) selected more than once  <-- NOT UNIQUE: {', '.join(map(str, dup))}")


# ===========================================================================
# 3. DEMOGRAPHICS
# ===========================================================================
def _match_columns(columns):
    """Map the file's columns to {output name: column} for the demographic and id variables."""
    norm = {_norm(c): c for c in columns}
    found = {}
    for var, names in list(DEMO_VARS.items()) + list(_ID_COLS.items()):
        for n in names:
            if _norm(n) in norm:
                found[var] = norm[_norm(n)]
                break
    for c in ("game_id", "player_id"):
        if c in columns:
            found[c] = c
    return found


def _clean_missing(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(MISSING_TOKENS).fillna(True))


def attach_demographics(paths, seats: pd.DataFrame, audit: list) -> pd.DataFrame:
    """Add the demographic variables to every seat. Each CSV holding at least one demographic
    column is used; it is linked to the seats by (game_id, player_id) when it has a player_id
    column, otherwise by (game_id, prolific_id). Earlier files take precedence."""
    out = seats.copy()
    for v in DEMO_VARS:
        out[v] = pd.Series(pd.NA, index=out.index, dtype="string")
    used = []
    for label, data in _iter_all_csvs(paths):
        header = pd.read_csv(io.BytesIO(data), nrows=0).columns
        cols = _match_columns(header)
        dvars = [v for v in DEMO_VARS if v in cols]
        if not dvars or "game_id" not in cols:
            continue
        key = "player_id" if "player_id" in cols else ("prolific_id" if "prolific_id" in cols else None)
        if key is None:
            continue
        wanted = ["game_id", key] + dvars
        d = pd.read_csv(io.BytesIO(data), usecols=[cols[k] for k in wanted], dtype=str, low_memory=False)
        # select and rename BY NAME: usecols returns the columns in file order, not in the order asked
        d = d[[cols[k] for k in wanted]].rename(columns={cols[k]: k for k in wanted})
        d["game_id"], d[key] = d["game_id"].str.strip(), d[key].str.strip()
        d = d[d["game_id"].isin(out["game_id"])]
        for v in dvars:
            d[v] = _clean_missing(d[v])
        d = d.groupby(["game_id", key], as_index=False)[dvars].first()   # first non-missing value
        m = out[["game_id", key]].merge(d, on=["game_id", key], how="left")
        m.index = out.index
        before = int(out[dvars].notna().any(axis=1).sum())
        for v in dvars:
            out[v] = out[v].fillna(m[v].astype("string"))
        n_match = int(m[dvars].notna().any(axis=1).sum())
        n_new = int(out[dvars].notna().any(axis=1).sum()) - before
        used.append(f"  {label:<75} linked by (game_id, {key}); variables: {', '.join(dvars)}\n"
                    f"      seats with data in this file: {n_match}; newly filled: {n_new}")
    audit.append("\nDemographic sources:")
    audit += used if used else ["  [WARN] no CSV with demographic columns found"]
    n_any = int(out[list(DEMO_VARS)].notna().any(axis=1).sum())
    audit.append(f"  -> seats with at least one demographic value: {n_any} of {len(out)}")
    if used and n_any == 0:
        audit.append("  [WARN] no seat could be linked: check the game_id / player_id formats of the demographic files")
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    return out


def _groups(part):
    return [("Main experiment", part[part["round"] == "Main experiment"]),
            ("Second round", part[part["round"] == "Second round"]),
            ("All", part)]


def summarize_demographics(part: pd.DataFrame, top_k: int):
    """Tidy summary rows + report lines. Countries/nationalities: top_k categories of the whole
    sample, the rest pooled as 'Other'."""
    rows, lines = [], []
    tops = {}
    for v in CATEGORICAL:
        vc = part[v].dropna().value_counts()
        tops[v] = list(vc.index) if v in ("sex", "ethnicity") else list(vc.index[:top_k])
    for gname, g in _groups(part):
        n = len(g)
        lines.append(f"\n  {gname}: {n} participants ({g['game_id'].nunique()} teams)")
        a = g["age"].dropna()
        st = dict(n=len(a), mean=a.mean(), sd=a.std(ddof=1), median=a.median(),
                  q1=a.quantile(.25), q3=a.quantile(.75), min=a.min(), max=a.max())
        rows.append(dict(group=gname, variable="age", category="", n_participants=n, **st))
        lines.append(f"    Age: n = {st['n']} (missing {n - st['n']}); mean = {st['mean']:.2f}, SD = {st['sd']:.2f}, "
                     f"median = {st['median']:.0f} (IQR {st['q1']:.0f}-{st['q3']:.0f}), "
                     f"range {st['min']:.0f}-{st['max']:.0f}")
        for v in CATEGORICAL:
            s = g[v]
            n_av = int(s.notna().sum())
            vc = s.dropna().value_counts()
            mode = vc.index[0] if len(vc) else "--"
            lines.append(f"    {DEMO_LABELS[v]}: n = {n_av} (missing {n - n_av}); "
                         f"{len(vc)} categories; most frequent: {mode}")
            cats = [c for c in tops[v] if c in vc.index]
            other = vc.drop(cats, errors="ignore")
            items = [(c, int(vc[c]), np.nan) for c in cats]
            if other.sum():
                items.append((OTHER_POOLED, int(other.sum()), len(other)))
            for c, k, k_cat in items:
                pct = 100 * k / n_av if n_av else np.nan
                shown = f"Other (pooled, {k_cat} categories)" if c == OTHER_POOLED else c
                lines.append(f"      {shown:<40} {k:>5}  ({pct:5.1f}%)")
                rows.append(dict(group=gname, variable=v, category=c, n_participants=n,
                                 n=k, n_available=n_av, pct_of_available=pct, n_pooled_categories=k_cat))
            if n - n_av:
                rows.append(dict(group=gname, variable=v, category="Not available", n_participants=n,
                                 n=n - n_av, n_available=n_av, pct_of_available=np.nan))
    return pd.DataFrame(rows), lines


OTHER_POOLED = "Other (pooled)"


def _tex_escape(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def demographics_latex(summ: pd.DataFrame) -> str:
    groups = ["Main experiment", "Second round", "All"]
    n_tot = {g: int(summ[summ.group == g]["n_participants"].iloc[0]) for g in groups}
    L = [r"\begin{table}[ht!]", r"\centering",
         r"\caption{Characteristics of the participants of the analyzed teams (Prolific demographic data). "
         r"Age: mean $\pm$ SD (range); other variables: number of participants (percentage of those "
         r"with data). Countries and nationalities: most frequent categories, the rest pooled as Other.}",
         r"\label{tab:si-demographics}", r"\small",
         r"\begin{tabular}{lccc}", r"\toprule",
         " & " + " & ".join(f"{g} ($n = {n_tot[g]:,}$)".replace(",", "{,}") for g in groups) + r" \\",
         r"\midrule"]
    a = summ[summ.variable == "age"].set_index("group")
    L.append("Age (years) & " + " & ".join(
        f"${a.at[g, 'mean']:.1f} \\pm {a.at[g, 'sd']:.1f}$ ({a.at[g, 'min']:.0f}--{a.at[g, 'max']:.0f})"
        for g in groups) + r" \\")
    L.append(r"\quad Not available & " + " & ".join(
        str(int(a.at[g, "n_participants"] - a.at[g, "n"])) for g in groups) + r" \\")
    for v in CATEGORICAL:
        sub = summ[summ.variable == v]
        L.append(r"\addlinespace" + "\n" + rf"\textit{{{DEMO_LABELS[v]}}} & & & \\")
        # same rows in every column: categories in the order of the whole sample, then the pooled
        # 'Other' row, then 'Not available'
        order = [c for c in dict.fromkeys(sub.loc[sub.group == "All", "category"])
                 if c not in (OTHER_POOLED, "Not available")]
        order += [c for c in (OTHER_POOLED, "Not available") if (sub.category == c).any()]
        for c in order:
            cells = []
            for g in groups:
                r = sub[(sub.group == g) & (sub.category == c)]
                if r.empty:
                    cells.append("0")
                elif c == "Not available":
                    cells.append(f"{int(r['n'].iloc[0])}")
                elif c == OTHER_POOLED:
                    cells.append(f"{int(r['n'].iloc[0])} ({r['pct_of_available'].iloc[0]:.1f}\\%; "
                                 f"{int(r['n_pooled_categories'].iloc[0])})")
                else:
                    cells.append(f"{int(r['n'].iloc[0])} ({r['pct_of_available'].iloc[0]:.1f}\\%)")
            label = "Other (number of categories)" if c == OTHER_POOLED else _tex_escape(c)
            L.append(rf"\quad {label} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def methods_sentence(summ: pd.DataFrame) -> str:
    def age(g):
        r = summ[(summ.group == g) & (summ.variable == "age")].iloc[0]
        return f"mean age = ${r['mean']:.2f}$; SD = ${r['sd']:.2f}$; $n = {int(r['n'])}$ participants with age data"

    def cat(g, v, k=2):
        s = summ[(summ.group == g) & (summ.variable == v) & (summ.category != "Not available")
                 & (summ.category != OTHER_POOLED)].sort_values("n", ascending=False).head(k)
        return ", ".join(f"{_tex_escape(c)}: {int(n)} ({p:.0f}\\%)" for c, n, p in
                         zip(s.category, s.n, s.pct_of_available))
    out = []
    for g in ("Main experiment", "Second round"):
        out.append(f"{g}: ({age(g)}; sex: {cat(g, 'sex', 3)}; most frequent countries of residence: "
                   f"{cat(g, 'country_of_residence')})")
    return "\n".join(out)


# ===========================================================================
# 4. CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="Human data: team selection, per-team metrics, demographics.")
    ap.add_argument("--human_data", nargs="+", required=True,
                    help="Human zips / CSVs or folders holding them")
    ap.add_argument("--keep_file_order", action="store_true",
                    help="Read the files in the order given instead of the canonical batch order")
    ap.add_argument("--selected_games", default=None,
                    help="CSV with one column of game_ids per condition (e.g. a *_selected_games.csv, or "
                         "Rachael's list): the conditions in it use exactly those games")
    ap.add_argument("--selected_games_only", default="false", type=_str2bool, metavar="true|false",
                    help="false (default): conditions NOT in --selected_games are filled by the normal "
                         "selection (first --n_teams, or --all_teams / --exclude_idle if given); "
                         "true: only the games of --selected_games are used, other conditions stay empty")
    ap.add_argument("--n_teams", type=int, default=70,
                    help="Teams per ability pair x map: the first n_teams games (default 70)")
    ap.add_argument("--all_teams", action="store_true",
                    help="Use EVERY available game per ability pair x map instead of the first --n_teams "
                         "(different numbers of teams per condition); default prefix becomes 'human_all'")
    ap.add_argument("--cut_def", default="start_cutting", choices=["start_cutting", "contains_cut"])
    ap.add_argument("--delivery_def", default="deliver_action", choices=list(DELIVERY_DEFS),
                    help="How deliveries are obtained: " +
                         "; ".join(f"{k}: {v}" for k, v in DELIVERY_DEFS.items()))
    ap.add_argument("--phase", default="test", choices=["test", "all"],
                    help="Count deliveries / cuts / actions in the test phase only (default, as in the "
                         "paper) or in every phase")
    ap.add_argument("--spec_undefined", default="zero", choices=["zero", "nan"])
    ap.add_argument("--top_k", type=int, default=5,
                    help="Countries / nationalities: number of categories listed before 'Other'")
    ap.add_argument("--keep_prolific_ids", action="store_true",
                    help="Keep the Prolific IDs in <prefix>_participants.csv (dropped by default)")
    ap.add_argument("--output_dir", default="./figures")
    ap.add_argument("--exclude_idle", action="store_true",
                    help="Skip games with an idle player before selecting, so idle games are replaced "
                         "by the next ones (first --n_teams NON-idle games per condition)")
    ap.add_argument("--idle_definition", default="any_action", choices=list(IDLE_DEFINITIONS),
                    help="With --exclude_idle. any_action: fewer than --idle_min_actions logged test-phase "
                         "actions; productive: fewer than --idle_min_actions cuts + deliveries")
    ap.add_argument("--idle_min_actions", type=int, default=1)
    ap.add_argument("--prefix", default=None,
                    help="Output file prefix (default 'human'; 'human_all' with --all_teams; "
                         "'_noidle' appended with --exclude_idle)")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.prefix is None:
        args.prefix = (("human_all" if args.all_teams else "human") + ("_noidle" if args.exclude_idle else "")
                       + ("" if args.delivery_def == "deliver_action" else f"_{args.delivery_def}")
                       + ("" if args.phase == "test" else "_allphases"))
    if args.all_teams and args.selected_games and args.selected_games_only:
        ap.error("--all_teams has no effect with --selected_games_only true")
    stem = out_dir / args.prefix
    paths = order_human_paths(args.human_data, args.keep_file_order)
    print("Human data files (in reading order):\n  " + "\n  ".join(map(str, paths)))

    pre = read_selected_games(Path(args.selected_games)) if args.selected_games else None
    rep = ["=" * 100, "HUMAN DATA: selection, per-team metrics and demographics", "=" * 100]
    audit = []
    teams, seats = load_human_teams(paths, None if args.all_teams else args.n_teams, args.cut_def,
                                    args.spec_undefined, pre, audit,
                                    (args.idle_definition, args.idle_min_actions) if args.exclude_idle else None,
                                    args.delivery_def, args.phase, args.selected_games_only)
    rep += audit

    rep.append(f"\nSelected games -> {stem.name}_selected_games.csv:")
    rep.append(write_selected_games(teams, Path(f"{stem}_selected_games.csv")))
    teams.to_csv(f"{stem}_teams.csv", index=False)
    rep.append(f"Per-team data -> {stem.name}_teams.csv ({len(teams)} teams)")

    rep.append(f"\nTeams with no deliveries or no cuts (specialization index "
               f"{'0' if args.spec_undefined == 'zero' else 'NaN'}): {int(teams['spec_undefined'].sum())}")
    for (w, c, mp), n in teams.groupby(["walk", "cut", "map"])["spec_undefined"].sum().items():
        if n:
            rep.append(f"    {pair_label((w, c)):<12} {mp:<4} {int(n)}")

    rep += delivery_comparison(teams, args.delivery_def)

    rep.append("\nSelected teams with an idle player (filtered out in fig2 with --filter_idle"
               + ("; should be 0 for the definition used by --exclude_idle" if args.exclude_idle else "") + "):")
    rep.append(f"  {'condition':<18}{'teams':>6}{'no action':>11}{'no cut & no delivery':>22}")
    for (w, c, mp), g in teams.groupby(["walk", "cut", "map"]):
        n_any = int(idle_mask(g, ["n_actions_1", "n_actions_2"], [], [], "any_action").sum())
        n_prod = int(idle_mask(g, [], ["D1", "D2"], ["C1", "C2"], "productive").sum())
        rep.append(f"  {pair_label((w, c)) + ' ' + mp:<18}{len(g):>6}{n_any:>11}{n_prod:>22}")

    rep.append("\nCollection batches (cells whose games span more than 30 days):")
    for (w, c, mp), g in teams.groupby(["walk", "cut", "map"]):
        dt = pd.to_datetime(g["game_start_time"], errors="coerce")
        if dt.notna().any() and (dt.max() - dt.min()).days > 30:
            ds = dt.sort_values()
            split = ds[ds.diff().idxmax()]
            b1, b2 = g[dt < split], g[dt >= split]
            rep.append(f"  {pair_label((w, c))} {mp}: batch 1 n={len(b1)}, batch 2 n={len(b2)}")
            for col, name, pct in (("total_deliveries", "Game score", False),
                                   ("specialization_index", "Specialization index", True)):
                txt, _ = ps.fmt_compare("batch 1", b1[col], "batch 2", b2[col], pct)
                rep.append(f"      {name}: {txt}")

    # ---- demographics ----------------------------------------------------------------------
    part = attach_demographics(paths, seats, rep)
    summ, lines = summarize_demographics(part, args.top_k)
    rep.append("\n" + "=" * 100 + "\nDEMOGRAPHICS (one row per participant = player seat of a selected team)\n"
               + "=" * 100)
    rep.append("Prolific placeholders CONSENT_REVOKED / DATA_EXPIRED and empty values count as missing; "
               "'Prefer not to say' is kept as a category.")
    rep += lines
    rep.append("\nDraft for Methods (Participants):\n" + methods_sentence(summ))

    cols = ["round", "map", "pair", "walk", "cut", "game_id", "team_rank", "seat", "player_id"]
    cols += (["prolific_id"] if args.keep_prolific_ids else []) + list(DEMO_VARS)
    part[cols].to_csv(f"{stem}_participants.csv", index=False)
    summ.to_csv(f"{stem}_demographics.csv", index=False)
    Path(f"{stem}_demographics_table.tex").write_text(demographics_latex(summ) + "\n", encoding="utf-8")
    rep.append(f"\nFiles: {stem.name}_participants.csv, {stem.name}_demographics.csv, "
               f"{stem.name}_demographics_table.tex")

    Path(f"{stem}_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    print(f"\nReport -> {stem}_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
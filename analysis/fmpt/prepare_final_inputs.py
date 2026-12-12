"""Prepare RQ1/RQ2 inputs from the delivered ZIPs and the final game assignments."""

import argparse
from collections import Counter, defaultdict
import csv
import io
import math
from pathlib import Path
import shutil
from statistics import median
from zipfile import ZipFile


EXPECTED = {
    "ff_vs_st": {"train": (666, 378), "validation": (148, 104), "test": (136, 96)},
    "darvish_ff_sl": {"train": (294, 319), "validation": (57, 67), "test": (58, 62)},
    "st_vs_sl": {"train": (197, 325), "validation": (40, 61), "test": (43, 62)},
    "ff_vs_sl": {"train": (142, 149), "validation": (26, 31), "test": (30, 32)},
    "ff_vs_si": {"train": (142, 96), "validation": (26, 27), "test": (30, 18)},
    "sl_vs_si": {"train": (149, 96), "validation": (31, 27), "test": (32, 18)},
}
COHORT_PAIRS = {
    "darvish_ff_st": ("ff_vs_st",),
    "darvish_ff_sl": ("ff_vs_sl",),
    "darvish_st_sl": ("st_vs_sl",),
    "cueto": ("ff_vs_sl", "ff_vs_si", "sl_vs_si"),
}
ENABLED = {"true", "1"}
SPLITS = {"train", "validation", "test"}


def zip_entry(archive, suffix):
    paths = [p for p in archive.namelist() if p.endswith("/" + suffix)]
    if len(paths) != 1:
        raise ValueError(f"Expected one entry for {suffix}, found {len(paths)}")
    return paths[0]


def zip_rows(archive, suffix):
    with io.TextIOWrapper(archive.open(zip_entry(archive, suffix)), encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cueto_br_ranges(events, training_games):
    by_season = defaultdict(list)
    for row in events:
        if row["fail"] or row["game_id"] not in training_games or not row["d_pkh_br_ms"]:
            continue
        value = float(row["d_pkh_br_ms"])
        if math.isfinite(value):
            by_season[(row["pitcher_id"], row["season"])].append(value)
    ranges = {}
    for key, values in by_season.items():
        center = median(values)
        scale = max(100, 1.4826 * median(abs(value - center) for value in values))
        ranges[key] = (center - 4 * scale, center + 4 * scale, len(values))
    return ranges


def cueto_br_validity(archive, old_split, new_split):
    events = zip_rows(archive, "s4_events.csv")
    reference = [row for row in zip_rows(archive, "s4_interval_ranges.csv")
                 if row["interval"] == "d_pkh_br_ms"]
    old_ranges = cueto_br_ranges(events, {game for game, split in old_split.items() if split == "train"})
    for row in reference:
        lo, hi, n = old_ranges[tuple(row["group"].rsplit("|", 1))]
        if n != int(row["n"]) or abs(lo - float(row["lower"])) > .051 or abs(hi - float(row["upper"])) > .051:
            raise ValueError("Cueto's archived interval ranges were not reproduced")
    new_games = {game for game, split in new_split.items() if split == "train"}
    if len(new_games) != 96:
        raise ValueError(f"Expected 96 range-fit games, found {len(new_games)}")
    ranges = cueto_br_ranges(events, new_games)
    passes = {}
    for row in events:
        fitted = ranges.get((row["pitcher_id"], row["season"]))
        if not row["fail"] and row["d_pkh_br_ms"] and fitted:
            lo, hi, _ = fitted
            passes[row["video_id"]] = lo <= float(row["d_pkh_br_ms"]) <= hi
    return passes


def prepare(archive, cohort, assignments, output):
    cueto = cohort == "cueto"
    split_entry = "split_manifest_provisional.csv" if cueto else "split_manifest_v2.csv"
    old_split = {row["game_pk"]: row["split"] for row in zip_rows(archive, split_entry)}
    new_split = {**old_split, **assignments}
    passes_br = cueto_br_validity(archive, old_split, new_split) if cueto else {}
    removed = defaultdict(set)
    for pair in COHORT_PAIRS[cohort]:
        source = "yu_darvish_fmpt_v10_st_vs_sl" if pair == "st_vs_sl" else pair
        primary = "include_main" if cueto or pair == "ff_vs_st" else "include_main_same_season"
        rows = zip_rows(archive, f"{source}/pitch_table.csv")
        for row in rows:
            if row["split"] != "excluded_prior_test":
                row["split"] = new_split.get(row["game_pk"], row["split"])
            if cueto and row["include_sens_no_height"].lower() in ENABLED:
                if not passes_br[row["video_id"]]:
                    if row[primary].lower() in ENABLED:
                        removed[row["pitch_type_raw"]].add(row["video_id"])
                    for field in (primary, "include_sens_plant", "include_sens_no_height"):
                        row[field] = "False"
                    row["final_stage"] = "rescued_br_fail"

        classes = pair.upper().split("_VS_")
        main = [row for row in rows if row[primary].lower() in ENABLED]
        counts = Counter((row["split"], row["pitch_type_raw"]) for row in main)
        expected = EXPECTED[cohort if cohort == "darvish_ff_sl" else pair]
        for split, counts_by_class in expected.items():
            assigned = tuple(counts[split, code] for code in classes)
            if assigned != counts_by_class:
                raise ValueError(f"{pair} {split}: expected {counts_by_class}, found {assigned}")
        if sum(sum(v) for v in expected.values()) != len(main):
            raise ValueError(f"{pair}: analyzable rows exist outside the configured splits")
        print(f"{pair}: {expected}")

        dst = output / pair
        write_table(dst / "pitch_table.csv", rows)
        features = ["fmpt_c9_shape.npz", "fmpt_c9_scalar.csv"]
        if cohort == "darvish_ff_sl":
            features.append("pitch_context_M0b.csv")
        for feature in features:
            to_path = dst / "features" / feature
            to_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(zip_entry(archive, f"{source}/features/{feature}")) as src, to_path.open("wb") as target:
                shutil.copyfileobj(src, target)

    if cueto:
        removed_counts = {code: len(ids) for code, ids in removed.items()}
        if removed_counts != {"FF": 8, "SL": 5, "SI": 3}:
            raise ValueError(f"Unexpected Cueto exclusions: {removed_counts}")
        audit = [dict(pitch_type=code, video_id=vid, reason="rescued_br_fail")
                 for code, ids in sorted(removed.items()) for vid in sorted(ids)]
        write_table(output / "split" / "removed_main_pitches.csv", audit)
    write_table(output / "split" / "split_manifest.csv",
                [dict(game_pk=game, split=split) for game, split in sorted(new_split.items())
                 if split in SPLITS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORT_PAIRS, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--game-assignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.game_assignment.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    assignments = {row["game_pk"]: row["split_new"] for row in rows}
    if len(assignments) != len(rows) or not set(assignments.values()) <= SPLITS:
        raise ValueError("Invalid final game assignment")
    with ZipFile(args.archive) as archive:
        prepare(archive, args.cohort, assignments, args.output)


if __name__ == "__main__":
    main()

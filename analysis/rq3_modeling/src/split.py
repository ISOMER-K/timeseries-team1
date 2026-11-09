"""Game- and pitch-level split invariants."""

REQUIRED_SPLITS = ("train", "validation", "test")


class SplitContractError(ValueError):
    """A split manifest is missing or violates the game-level contract."""


def validate_splits(manifests, expected_games=None, expected_pitches=None):
    missing = [name for name in REQUIRED_SPLITS if name not in manifests]
    if missing:
        raise SplitContractError(f"missing split manifests: {', '.join(missing)}")

    result = {}
    for split_name in REQUIRED_SPLITS:
        frame = manifests[split_name]
        required = {"game_pk", "pitch_uid"}
        absent = required - set(frame.columns)
        if absent:
            raise SplitContractError(f"{split_name} missing columns: {', '.join(sorted(absent))}")
        if frame["game_pk"].isna().any() or frame["pitch_uid"].isna().any():
            raise SplitContractError(f"{split_name} contains null game_pk or pitch_uid")
        if frame["pitch_uid"].duplicated().any():
            raise SplitContractError(f"{split_name} contains duplicate pitch_uid")
        result[split_name] = {
            "games": int(frame["game_pk"].nunique()),
            "pitches": int(frame["pitch_uid"].nunique()),
        }
        if expected_games and split_name in expected_games:
            if result[split_name]["games"] != expected_games[split_name]:
                raise SplitContractError(
                    f"{split_name} has {result[split_name]['games']} games; "
                    f"expected {expected_games[split_name]}"
                )
        if expected_pitches and split_name in expected_pitches:
            if result[split_name]["pitches"] != expected_pitches[split_name]:
                raise SplitContractError(
                    f"{split_name} has {result[split_name]['pitches']} pitches; "
                    f"expected {expected_pitches[split_name]}"
                )

    game_owners = {}
    pitch_owners = {}
    for split_name in REQUIRED_SPLITS:
        frame = manifests[split_name]
        for game in frame["game_pk"].unique():
            if game in game_owners:
                raise SplitContractError(
                    f"game_pk overlap: {game} in {game_owners[game]} and {split_name}"
                )
            game_owners[game] = split_name
        for pitch in frame["pitch_uid"].unique():
            if pitch in pitch_owners:
                raise SplitContractError(
                    f"pitch_uid overlap: {pitch} in {pitch_owners[pitch]} and {split_name}"
                )
            pitch_owners[pitch] = split_name
    return result

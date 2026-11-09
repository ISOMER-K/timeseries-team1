"""Input feature guards shared by later RQ3 stages."""

FORBIDDEN_FEATURES = {
    "pitch_uid", "video_id", "game_pk", "zone_source_raw", "zone_id", "outside",
    "zone_x_center", "zone_y_center", "zone_dir", "pitch_result_source", "pitch_result",
    "pitch_type", "batter_mlbam_id", "pitcher_mlbam_id", "pitcher_id", "call",
    "called_strike", "release_speed", "effective_speed", "launch_speed", "hit_distance_sc",
    "plate_x", "plate_z", "pfx_x", "pfx_z", "sz_top", "sz_bot",
}


def validate_feature_columns(columns):
    """Reject known identity, target, outcome, and post-pitch columns."""
    forbidden = sorted(set(columns) & FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError("forbidden model input columns: " + ", ".join(forbidden))


def validate_context_allowlist(columns, allowlist):
    """Enforce a pre-pitch allowlist and the global forbidden-column guard."""
    validate_feature_columns(columns)
    unexpected = sorted(set(columns) - set(allowlist))
    if unexpected:
        raise ValueError("context columns outside pre-pitch allowlist: " + ", ".join(unexpected))

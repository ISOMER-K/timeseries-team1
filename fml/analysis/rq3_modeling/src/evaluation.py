"""Paired-comparison cohort checks."""


def paired_ids(left_ids, right_ids):
    left = list(left_ids)
    right = list(right_ids)
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("paired comparison inputs must have unique pitch IDs")
    common = set(left) & set(right)
    if not common:
        raise ValueError("paired comparison has no shared pitch IDs")
    return [pitch for pitch in left if pitch in common]

"""Scope checks for prefix-only, train-fitted DTW references."""


def validate_template_scope(template_ids, train_ids, evaluation_ids=()):
    template = set(template_ids)
    train = set(train_ids)
    evaluation = set(evaluation_ids)
    if not template:
        raise ValueError("DTW template must contain at least one training pitch")
    outside = template - train
    if outside:
        raise ValueError("DTW template contains pitch IDs outside training: " + ", ".join(sorted(outside)))
    overlap = template & evaluation
    if overlap:
        raise ValueError("DTW template overlaps evaluation pitch IDs: " + ", ".join(sorted(overlap)))

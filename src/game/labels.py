"""YOLO class-name helpers shared by the game logic and the overlay."""

CUEBALL_LABELS = {"cueball", "cue_ball", "white", "whiteball", "white_ball"}


def _norm_label(label: str) -> str:
    return label.lower().replace(" ", "").replace("-", "_")


def is_cueball(label: str) -> bool:
    """White cue ball (not the 'cue' stick class)."""
    return _norm_label(label) in CUEBALL_LABELS


def is_cue_stick(label: str) -> bool:
    return _norm_label(label) == "cue"

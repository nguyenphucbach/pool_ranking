"""Ball count: balls on the table (cue ball included) + potted object balls = TOTAL, always.

10-ball: 10 object balls + the cue ball = 11 (9-ball would be 10).
"""


class BallCount:
    def __init__(self, total: int = 11, settle_frames: int = 20) -> None:
        self.TOTAL = total
        self.settle_frames = settle_frames  # ~1.3 s at stride 2: how long a disagreeing count must hold
        self.offset = 0  # correction to the detected pots (missed or false pots found by recounting)
        self._last: int | None = None
        self._same = 0
        self._after_shot = False  # balls only leave the table in a shot
        self.mismatch_hold_frames = 15  # ~1 s: shorter disagreements are detection flicker
        self._mismatch_frames = 0
        self.seen = 0  # last observed count (for the HUD)

    def new_rack(self) -> None:
        self.offset = 0
        self._last, self._same = None, 0
        self._after_shot = False

    def potted(self, detected_pots: int) -> int:
        return max(0, min(self.TOTAL - 1, detected_pots + self.offset))

    def on_table(self, detected_pots: int) -> int:
        return self.TOTAL - self.potted(detected_pots)

    @property
    def mismatch(self) -> bool:
        """The seen count has disagreed with on_table for at least mismatch_hold_frames."""
        return self._mismatch_frames >= self.mismatch_hold_frames

    def _check(self, observed: int, detected_pots: int, frame_id: int) -> None:
        """Log when seen starts / stops disagreeing with on_table (after it holds, so flicker stays quiet)."""
        self.seen = observed
        expected = self.on_table(detected_pots)
        was = self.mismatch
        self._mismatch_frames = self._mismatch_frames + 1 if observed != expected else 0
        if self.mismatch and not was:
            print(f"[MISMATCH] seen {observed} balls, expected {expected} at frame {frame_id}")
        elif was and not self.mismatch:
            print(f"[MATCH] seen {observed} balls again at frame {frame_id}")

    def update(self, observed: int, detected_pots: int, *, settled: bool, frame_id: int,
               by_identity: bool = False) -> None:
        """Recount when the table is settled (no shot running).

        observed: balls seen or hidden on the table right now (cue ball included). If it holds the same
        value for settle_frames and disagrees with TOTAL - potted, potted is corrected to TOTAL - observed:
          * more balls than expected: a pot was false (the ball is back) - always corrected;
          * fewer balls: a pot was missed - only in the first settled stretch after a shot, since balls
            leave the table only in a shot (two touching balls seen as one must not count as a pot), unless
            the count is by_identity (each ball known by color, so a touching pair is not lost).
        """
        self._check(observed, detected_pots, frame_id)
        if not settled:
            self._last, self._same = None, 0
            self._after_shot = True
            return
        if observed == self._last:
            self._same += 1
        else:
            self._last, self._same = observed, 1
        if self._same < self.settle_frames:
            return
        want = max(0, min(self.TOTAL - 1, self.TOTAL - observed))
        have = self.potted(detected_pots)
        if want < have or (want > have and (self._after_shot or by_identity)):
            self.offset = want - detected_pots
            print(f"[RECOUNT] potted {have} -> {want} ({observed} balls on table) at frame {frame_id}")
            self._mismatch_frames = 0
        self._after_shot = False

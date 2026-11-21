"""9-ball ball count: balls on the table (cue ball included) + potted object balls = 10, always."""


class NineBallCount:
    TOTAL = 10  # 9 object balls + the cue ball

    def __init__(self, settle_frames: int = 30) -> None:
        self.settle_frames = settle_frames  # ~2 s at stride 2: how long a disagreeing count must hold
        self.offset = 0  # correction to the detected pots (missed or false pots found by recounting)
        self._last: int | None = None
        self._same = 0
        self._after_shot = False  # balls only leave the table in a shot

    def new_rack(self) -> None:
        self.offset = 0
        self._last, self._same = None, 0
        self._after_shot = False

    def potted(self, detected_pots: int) -> int:
        return max(0, min(self.TOTAL - 1, detected_pots + self.offset))

    def on_table(self, detected_pots: int) -> int:
        return self.TOTAL - self.potted(detected_pots)

    def update(self, observed: int, detected_pots: int, *, settled: bool, frame_id: int) -> None:
        """Recount when the table is settled (no shot running).

        observed: balls seen or hidden on the table right now (cue ball included). If it holds the same
        value for settle_frames and disagrees with 10 - potted, potted is corrected to 10 - observed:
          * more balls than expected: a pot was false (the ball is back) - always corrected;
          * fewer balls: a pot was missed - only in the first settled stretch after a shot, since balls
            leave the table only in a shot (two touching balls seen as one must not count as a pot).
        """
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
        if want < have or (want > have and self._after_shot):
            self.offset = want - detected_pots
            print(f"[RECOUNT] potted {have} -> {want} ({observed} balls on table) at frame {frame_id}")
        self._after_shot = False

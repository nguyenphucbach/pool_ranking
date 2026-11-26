"""offline.discover: which videos are worth analyzing."""
import numpy as np

from offline import discover as D
from offline import store


def test_titles_of_long_pool_matches_pass_and_carom_snooker_or_highlights_do_not():
    hour = 3600
    assert D.title_check("TRỰC TIẾP Giải Bi-a Lỗ Phân Hạng – Nguyễn A (C) vs Trần B (D)", hour) is None
    assert D.title_check("Giải Pool 9 Bi CLB 99 – Vòng 1", hour) is None
    assert "carom" in D.title_check("Giải Carom 3 Băng – Pool Arena", hour)
    assert "3 bang" in D.title_check("Giải Bida 3 Băng hạng C", hour)
    assert "highlight" in D.title_check("HIGHLIGHT | Pool 9 bi", hour)
    assert D.title_check("Giải bida mở rộng", hour) == "title does not say pool"
    assert D.title_check("Pool 9 bi", 600).startswith("shorter")
    assert D.title_check("(BÀN 6) 𝐆𝐈𝐀̉𝐈 𝐏𝐎𝐎𝐥 𝟗 𝐁𝐈 𝐋𝐀̂̀𝐍 𝟐", hour) is None  # styled letters
    assert D.title_check("Full trận | Nam Xoăn (H) vs Sang (H) | EMI CLUB", hour) is None  # ranks, no "pool"


def test_ranks_are_read_from_the_title_in_order():
    assert D.title_ranks("NGUYỄN HOÀNG (G) - KHOA NGUYỄN (H), 𝐆𝐈𝐀̉𝐈 𝐏𝐎𝐎𝐥 𝟗 𝐁𝐈") == ["G", "H"]
    assert D.title_ranks("Tuấn (c+) vs Minh (K) | Vòng 1 (Bàn 2)") == ["C+", "K"]
    assert D.title_ranks("Giải Pool 9 Bi (TPHCM)") == []


def frames(change):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 200, (54, 96, 3)).astype(np.uint8)
    out = [base.copy() for _ in range(4)]
    for f in out[1::2]:
        f[: int(54 * change)] = 255 - f[: int(54 * change)]
    return out


def test_one_fixed_camera_keeps_the_picture_and_a_broadcast_does_not():
    assert D.stillness(frames(0.1)) > D.FIXED_SHARE  # a player moves: 10% of the picture changes
    assert D.stillness(frames(0.7)) < D.FIXED_SHARE  # another camera


def test_checked_videos_are_queued_once():
    db = store.connect(":memory:")
    v = {"id": "abc", "url": "https://www.youtube.com/watch?v=abc", "title": "t", "duration": 3600.0,
         "status": "candidate", "reason": None, "stillness": 0.85, "balls": 9, "query": "q"}
    store.save_video(db, v)
    store.save_video(db, {**v, "status": "rejected", "reason": "x"})
    assert store.known_videos(db) == {"abc"}
    assert db.execute("SELECT status, reason FROM videos").fetchall() == [("rejected", "x")]
    store.save_video(db, {**v, "ranks": "G,H"})
    assert db.execute("SELECT ranks FROM videos").fetchall() == [("G,H",)]

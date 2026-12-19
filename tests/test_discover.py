"""offline.discover: which videos are worth analyzing."""
import numpy as np

from offline import discover as D
from offline import store


def test_titles_of_long_pool_matches_pass_and_carom_snooker_or_highlights_do_not():
    hour = 3600
    assert D.title_check("TRỰC TIẾP Giải Bi-a Lỗ Phân Hạng – Nguyễn A (C) vs Trần B (D)", hour) is None
    assert D.title_check("Giải Pool 9 Bi CLB 99 – Vòng 1", hour) == "no two players named"
    assert "carom" in D.title_check("Giải Carom 3 Băng – Pool Arena", hour)
    assert "3 bang" in D.title_check("Giải Bida 3 Băng hạng C", hour)
    assert "highlight" in D.title_check("HIGHLIGHT | Pool 9 bi", hour)
    assert D.title_check("Giải bida mở rộng", hour) == "title does not say pool"
    assert D.title_check("LIVE 🔴 QUANG KON vs TIẾN HÀ TU | WR1", hour, pool_channel=True) is None
    assert D.title_check("A vs B | Pool 9 bi", 600).startswith("shorter")
    assert D.title_check("(BÀN 6) 𝐆𝐈𝐀̉𝐈 𝐏𝐎𝐎𝐥 𝟗 𝐁𝐈 𝐋𝐀̂̀𝐍 𝟐", hour) == "no two players named"  # a table's whole day
    assert D.title_check("𝐊𝐇𝐎𝐀 (H) - 𝐋𝐎̛̣𝐈 (G) | 𝐏𝐎𝐎𝐋 𝟗 𝐁𝐈", hour) is None  # styled letters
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


def test_a_rank_in_parentheses_may_have_spaces():
    assert D.title_ranks("Bán kết 2 - Quốc Trung ( G) vs Bảo Huy ( G)") == ["G", "G"]


def test_the_ranks_of_the_whole_match_or_tournament_are_read_from_the_title():
    assert D.title_level("Giải nội bộ hạng E,F 9Balls | Tùng (E) vs Kim Hoàng (F)") == ["E", "F"]
    assert D.title_level("GIẢI WOP 9 BALLS OPEN HẠNG E - F | LÊ GIA E VS THANH TÙNG") == ["E", "F"]
    assert D.title_level("NGỌC XĂM - THẮNG CÒI, Hạng D, 10 bi, chạm 20") == ["D"]
    assert D.title_level("Hà Thành - Hoàng Tễu, đồng cơ hạng C, 10 bi") == ["C"]
    assert D.title_level("[S4] BẢNG C | PHẠM NGUYÊN VS THÀNH NHÂN | LEC |  9 - BALL OPEN F-G-H-I 2026") == [
        "F", "G", "H", "I"]
    assert D.title_level("🏆 𝐇𝐎𝐀𝐍𝐆 𝐒𝐀𝐎 𝐒𝐏𝐄𝐂𝐈𝐀𝐋 𝐎𝐏𝐄𝐍 | 𝟏𝟎 𝐁𝐀𝐋𝐋 | 𝐃 - 𝐄 - 𝐅  | LIVE") == ["D", "E", "F"]
    assert D.title_level("Mạnh Tùng vs Phương Nam | 10 BI NAM | GIẢI VĐQG VÒNG CHUNG KẾT 2021") == ["QG"]
    assert D.title_level("Linh Tam Điệp - Mạnh Xoăn | Pool 10 Ball Vô Địch Quốc Gia V1 2019") == ["QG"]
    # "9 - BALL", a board ("BẢNG C") or a name are no ranks
    assert D.title_level("[S6] BẢNG D | KIM NGAN PHAN VS TRUNG HIẾU | 9 - BALL") == []
    assert D.title_level("Giải phân hạng: Toàn 22 - Đình Hà 23") == []


def test_styled_letters_glued_to_the_next_word_are_kept_apart():
    assert D.title_level("𝐕𝐄𝐍𝐔𝐒 9 𝐁𝐀𝐋𝐋 | 𝐇𝐀̣𝐍𝐆 𝐅-𝐆-𝐇𝗖𝗛𝗨𝗡𝗚 𝗞𝗘̂́𝗧:LÂM PHÚ THỌ (G) vs TI HÍ (F)") == ["F", "G", "H"]


def test_a_doubles_match_is_rejected():
    assert D.title_check("DŨNG MOI + VĂN SINH vs MẠNH TE + HUY C300 9 ball - Race to 19", 3600) == "two players a side"
    assert D.title_check("Tuấn (C+) vs Minh (K) | Pool 9 bi", 3600) is None


def test_national_and_international_events_are_not_looked_at():
    for t in ["Mạnh Tùng vs Phương Nam | 10 BI NAM | GIẢI VĐQG VÒNG CHUNG KẾT 2021",
              "🔴 TRỰC TIẾP: Aloysius Yapp vs Lo Ho Sum 🏆 UNIVERSAL OPEN HCMC 2026",
              "LIVE 🔴 DƯƠNG QUỐC HOÀNG - KIÊN PHÁP | BÁN KẾT 10 BALL NAM 🏆 Đại hội TDTT lần thứ X 2026"]:
        assert D.title_check(t, 3600, pool_channel=True) == "professional players (no rank A-K)"
    assert D.title_check("Full trận | Phú Đỗ (H) vs Hà An (G) | EMI BILLIARDS CLUB CHAMPIONSHIP", 3600) is None
    assert not D.professional("[S4] BẢNG C | PHẠM NGUYÊN VS THÀNH NHÂN | LEC |  9 - BALL OPEN F-G-H-I 2026")


def test_a_given_link_is_judged_by_its_length_and_frames_not_its_title(monkeypatch):
    monkeypatch.setattr(D, "sample_frames", lambda *a, **k: [])
    post = {"id": "1", "url": "u", "title": "Kèo hay tối nay anh em ơi", "duration": 3600, "given": True}
    assert D.check(dict(post), None)["reason"] == "could not read frames"  # title passed, frames looked at
    assert D.check(dict(post, duration=60), None)["reason"].startswith("shorter than")
    assert D.check(dict(post, given=False), None)["reason"] is not None  # a searched one: its title counts


def test_a_facebook_live_is_titled_by_its_post_text():
    post = "🔴 TRỰC TIẾP: Hùng (C) vs Nam (D)\n🏆 Giải hạng C D\n\n#bida #pool"
    assert D.title_of({"title": "Facebook Live", "description": post}) == "🔴 TRỰC TIẾP: Hùng (C) vs Nam (D) | 🏆 Giải hạng C D"
    assert D.title_ranks(D.title_of({"title": "Facebook Live", "description": post})) == ["C", "D"]
    assert D.title_of({"title": "A (G) vs B (H)", "description": post}) == "A (G) vs B (H)"
    assert D.title_of({"title": "Facebook Live", "description": None}) == "Facebook Live"

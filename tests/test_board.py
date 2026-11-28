"""offline.board: the scoreboard's score boxes and names from OCR reads (no OCR run here)."""
from offline import board as B


def det(f, box, text):
    return {"f": f, "box": box, "text": text, "conf": 0.9}


def reads(box, values):
    """One read per frame of the same box, with these values."""
    return [det(f, box, str(v)) for f, v in enumerate(values)]


def test_reads_at_the_same_place_are_grouped_and_rare_ones_dropped():
    dets = reads((100, 100, 120, 130), [2] * 10) + [det(3, (500, 100, 520, 130), "7")]
    gs = B.groups(dets, 10)
    assert len(gs) == 1 and len(gs[0]["dets"]) == 10


def test_a_score_read_with_its_name_is_split_off():
    name, score = B.split_score(det(0, (100, 50, 200, 70), "HUY C300 1"))
    assert name["text"] == "HUY C300" and score["text"] == "1"
    assert score["box"][0] > 180 and score["box"][2] == 200  # the right end
    assert B.split_score(det(0, (0, 0, 10, 10), "HUY C300"))[1] is None
    assert B.split_score(det(0, (0, 0, 10, 10), "RACE TO 20"))[1] is None


def test_the_two_scores_are_found_and_a_shot_clock_is_not():
    top = reads((1750, 55, 1785, 95), [3] * 6 + [4] * 4)
    bottom = reads((1750, 145, 1785, 185), [2] * 10)
    clock = reads((1540, 85, 1590, 125), [40, 33, 25, 14, 36, 21, 30, 12, 8, 39])
    pair = B.score_pair(B.groups(bottom + clock + top, 10), race_to=9)
    assert [g["box"] for g in pair] == [(1750, 55, 1785, 95), (1750, 145, 1785, 185)]  # A is the top one


def test_scores_rising_in_most_samples_of_a_long_match_are_still_scores():
    top = reads((268, 592, 278, 623), [8, 8, 9, 10, 10, 10, 10, 10, 10, 11, 12, 12, 12, 12, 13, 13, 13, 14, 14, 14])
    bottom = reads((267, 630, 278, 663), [8, 9, 9, 9, 9, 10, 10, 11, 11, 11, 11, 12, 13, 14, 14, 15, 16, 16, 16, 17])
    pair = B.score_pair(B.groups(top + bottom, 20), race_to=20)
    assert pair is not None and [g["box"][1] for g in pair] == [592, 630]


def test_a_row_of_scores_puts_a_on_the_left_and_numbers_above_the_race_are_not_scores():
    right = reads((1210, 930, 1240, 965), [1] * 10)
    left = reads((670, 930, 700, 965), [0] * 10)
    year = reads((900, 930, 930, 965), [26] * 10)  # in the same row, but above "RACE TO 11"
    pair = B.score_pair(B.groups(right + year + left, 10), race_to=11)
    assert [g["box"][0] for g in pair] == [670, 1210]


def test_no_pair_when_the_digits_do_not_line_up():
    a = reads((100, 100, 130, 140), [1] * 10)
    b = reads((400, 300, 430, 340), [2] * 10)
    assert B.score_pair(B.groups(a + b, 10), race_to=9) is None


def test_a_thin_one_gets_a_box_wide_enough_to_watch_and_no_taller():
    x1, y1, x2, y2 = B.box_of({"dets": reads((1214, 930, 1220, 970), [1] * 5)})
    assert x2 - x1 >= (0.6 + 2 * B.ROOM) * 40 - 1 and (x1 + x2) / 2 == 1217
    assert (y1, y2) == (930, 970)  # past the board's edge, the scene shows through


def test_each_score_gets_the_nearest_name_read_most_often():
    boxes = [(237, 621, 255, 645), (237, 661, 255, 685)]
    names = B.groups([det(f, (104, 620, 218, 646), "SINH MÓM") for f in range(10)]
                     + [det(f, (114, 660, 222, 686), "HUY C300" if f % 3 else "HUY C3oo") for f in range(10)], 10)
    assert B.names_near(boxes, names) == ["SINH MÓM", "HUY C300"]


def test_a_name_in_line_with_its_score_beats_a_nearer_logo_under_the_board():
    boxes = [(504, 598, 532, 622), (747, 596, 778, 622)]
    names = B.groups([det(f, (216, 600, 400, 620), "Shane Van Boening") for f in range(10)]
                     + [det(f, (340, 640, 460, 660), "aramith") for f in range(10)]
                     + [det(f, (978, 600, 1060, 620), "Ko Pin Yi") for f in range(10)], 10)
    assert B.names_near(boxes, names) == ["Shane Van Boening", "Ko Pin Yi"]
    no_b = [g for g in names if g["dets"][0]["text"] != "Ko Pin Yi"]
    assert B.names_near(boxes, no_b) == ["Shane Van Boening", None]  # not the logo


def test_ranks_from_the_title_go_to_the_board_names_whatever_the_order():
    names = ["KHOA NGUYEN", "NGUYỄN HOÀNG"]
    assert B.title_ranks("NGUYỄN HOÀNG (G) - KHOA NGUYỄN (H), GIẢI POOL 9 BI", names) == ["H", "G"]
    assert B.title_ranks("Khoa Nguyễn (c+) vs Nguyễn Hoàng (K) | Vòng 1", names) == ["C+", "K"]


def test_no_ranks_when_the_title_has_none_or_the_names_do_not_match():
    assert B.title_ranks("Giải Pool 9 Bi (TPHCM)", ["A B", "C D"]) == [None, None]
    assert B.title_ranks("Tuấn (C) vs Minh (K)", ["SINH MÓM", "HUY C300"]) == [None, None]
    assert B.title_ranks("Tuấn (C) vs Minh (K)", [None, None]) == [None, None]


def test_a_rank_shown_after_a_board_name_is_split_off():
    assert B.split_rank("NGUYỄN HOÀNG (G)") == ("NGUYỄN HOÀNG", "G")
    assert B.split_rank("KHOA NGUYỄN (h+)") == ("KHOA NGUYỄN", "H+")
    assert B.split_rank("DƯƠNG QUÓC HOANG (TPHCM)") == ("DƯƠNG QUÓC HOANG (TPHCM)", None)  # a city, not a rank
    assert B.split_rank(None) == (None, None)


def test_a_point_is_one_score_going_up_by_one():
    assert B.point([2, 2], [3, 2]) == 0
    assert B.point([3, 2], [3, 3]) == 1
    assert B.point([None, None], [0, 1]) is None  # the board appearing
    assert B.point([5, 3], [None, None]) is None  # the board hidden
    assert B.point([2, 2], [4, 2]) is None  # two points apart: a misread, or a rack missed on both sides
    assert B.point([2, 2], [3, 3]) is None

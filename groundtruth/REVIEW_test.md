# Test clips: the user's review (2026-12-20)

Looked at 3 frames per clip with the found table outline and YOLO's balls drawn.

| # | Clip | Table outline | Camera | Verdict |
|---|---|---|---|---|
| 1 | -43c6SGe7bQ_1115-1715 | wrong after the switch to the overhead camera | switches to overhead | MOVED to the tuning set: switches to the overhead camera from 322 s |
| 2 | GGxC57tJfPQ_1119-1719 | ok | ok | keep |
| 3 | HoXkSAuDrJI_1271-1871 | very good | narrow angle, far | keep |
| 4 | I7KPbKr8sV0_1098-1698 | ok | switches to overhead 4 times | MOVED to the tuning set |
| 5 | PyjPYEN7i_s_698-1298 | very wrong | overhead | keep; fix table finding |
| 6 | cSY48lLDF5w_891-1491 | wrong | good angle | keep; fix table finding |
| 7 | p4cb-ACGrC0_2461-3061 | - | too narrow, looks broken | DROP from test |
| 8 | qxEPjLh8U2A_895-1495 | wrong | ok | keep; fix table finding |
| 9 | test_21_1440-2400 | - | broadcast, camera changes all the time | DROP: not the kind of video to analyze |
| 10 | test_daihoi_3000-3600 | very ok | ok | keep |
| 11 | test_hbsf_2100-2700 | very ok | ok | keep |
| 12 | test_pool2_600-1080 | wrong on the overhead camera | tournament, changes camera | DROPPED: 41 camera cuts in 8 min (end view, side, close-ups, crowd, overhead, replays) |
| 13 | test_pool_extract3_6000-6480 | very ok | ok | keep |
| 14 | yCdOimPmaX4_1324-1924 | fairly ok | ok | keep |
| 15 | zkr9M_4tJKs_952-1552 | a bit off | ok, a little far | keep; fix table finding |

Videos with many camera angles are not worth analyzing.

Dropped clips (7, 9, 12) moved to groundtruth/dropped/. Test score on the 12 clips left: strict F1 0.797 (R 0.770, P 0.825).

Rule (the user, 2026-12-20): test clips come from one fixed camera only, overhead or angled, never switching (ranking
will use a club's fixed camera). A clip that switches camera now and then leaves the test set and joins the tuning
set; tuning clips may switch. Checked all 12: 1 and 4 switch (moved); in 10, 11, 13 only people pass in front.
Test score on the 10 clips left (records with the current table finder): strict F1 0.893 (R 0.878, P 0.908);
balls potted on the break right in 72% of breaks.

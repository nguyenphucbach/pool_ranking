from offline import facebook


def test_a_page_s_video_links_are_kept_once_each_without_reels_or_tracking():
    hrefs = ["https://www.facebook.com/club/videos/123/?__cft__=x", "https://www.facebook.com/61560/videos/123",
             "https://www.facebook.com/reel/456", "https://www.facebook.com/watch/?v=789&ref=y",
             "https://www.facebook.com/club/photos/1", None]
    assert facebook.video_links(hrefs) == ["https://www.facebook.com/club/videos/123",
                                           "https://www.facebook.com/watch/?v=789"]

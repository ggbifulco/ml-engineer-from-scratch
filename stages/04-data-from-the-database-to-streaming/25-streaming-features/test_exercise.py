from helpers import load

ex = load(__file__)

import random


def test_window_edges():
    f = ex.SlidingFeatures(size=600, lateness=60)
    for i, (t, a) in enumerate([(0, 20), (300, 15), (600, 30)]):
        assert f.add(i, "ada", t, a) is True
    assert f.value("ada", 599) == (2, 35)
    assert f.value("ada", 600) == (2, 45)
    assert f.value("ada", 899) == (2, 45)
    assert f.value("bruno", 600) == (0, 0)


def test_repeated_events_count_once():
    f = ex.SlidingFeatures(600, 60)
    assert f.add("x", "ada", 10, 5) is True
    assert f.add("x", "ada", 10, 5) is False
    assert f.value("ada", 20) == (1, 5)
    assert f.refused == 0


def test_late_events():
    f = ex.SlidingFeatures(600, 60)
    f.add(1, "ada", 1000, 1)
    assert f.add(2, "bruno", 940, 7) is True
    assert f.add(3, "bruno", 939, 7) is False
    assert f.refused == 1
    assert f.value("bruno", 1000) == (1, 7)
    assert f.value("ada", 950) == (0, 0)


def test_late_event_does_not_move_the_clock_back():
    f = ex.SlidingFeatures(600, 60)
    f.add(1, "a", 1000, 1)
    f.add(2, "a", 950, 1)
    assert f.add(3, "a", 930, 1) is False


def test_memory_stays_small_and_answers_stay_right():
    r, f, seen = random.Random(0), ex.SlidingFeatures(100, 20), []
    for i in range(5000):
        t, key, a = i + r.randrange(-15, 1), r.randrange(4), r.randrange(1, 9)
        assert f.add(i, key, t, a) is True
        seen.append((t, key, a))
        if i % 500 == 499:
            assert f.forget() <= 160
            now = f.newest - r.randrange(0, 21)
            for k in range(4):
                want = [a for t, q, a in seen if q == k and now - 100 < t <= now]
                assert f.value(k, now) == (len(want), sum(want))
            assert f.add(i, key, t, a) is False


def test_forget_does_not_allow_a_second_count():
    f = ex.SlidingFeatures(10, 5)
    f.add("old", "a", 0, 1)
    f.add("new", "a", 100, 1)
    assert f.forget() == 1
    assert f.add("old", "a", 0, 1) is False
    assert f.value("a", 100) == (1, 1)

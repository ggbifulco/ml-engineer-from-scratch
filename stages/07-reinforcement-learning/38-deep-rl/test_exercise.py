from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_the_oldest_pages_go():
    diary = ex.ReplayBuffer(3)
    for i in range(5):
        diary.add(i)
    assert sorted(diary.sample(3)) == [2, 3, 4]
    assert len(diary.sample(10)) == 3


def test_sample_is_random_and_without_repeats():
    diary = ex.ReplayBuffer(100)
    for i in range(100):
        diary.add(i)
    a, b = diary.sample(20), diary.sample(20)
    assert len(set(a)) == 20 and a != b


def test_surprise_of_a_single_step():
    got = ex.advantages([0.0], [-.5], [-.2], [False], [True])
    assert got == pytest.approx([.302])


def test_a_fall_has_no_future():
    got = ex.advantages([-1.0], [-.7], [99.0], [True], [True])
    assert got == pytest.approx([-.3])


def test_time_running_out_still_has_a_value():
    got = ex.advantages([0.0], [0.0], [-.4], [False], [True], gamma=.5)
    assert got == pytest.approx([-.2])


def test_the_blame_goes_back_but_not_into_the_previous_game():
    got = ex.advantages([0, 0, 0, -1], [0] * 4, [0] * 4, [False] * 3 + [True],
                        [False, True, False, True], gamma=1, lam=.5)
    assert got == pytest.approx([0, 0, -.5, -1])


def test_ppo_brake():
    log = np.log
    assert ex.ppo_gain(log([.75]), log([.5]), [1.0]) == pytest.approx(1.2)
    assert ex.ppo_gain(log([.25]), log([.5]), [1.0]) == pytest.approx(.5)
    assert ex.ppo_gain(log([.75]), log([.5]), [-1.0]) == pytest.approx(-1.5)
    assert ex.ppo_gain(log([.25]), log([.5]), [-1.0]) == pytest.approx(-.8)


def test_preference_loss():
    assert ex.preference_loss([1.0], [1.0]) == pytest.approx(np.log(2))
    assert ex.preference_loss([3.0], [1.0]) == pytest.approx(-np.log(1 / (1 + np.exp(-2))))
    assert ex.preference_loss([0.0], [2000.0]) == pytest.approx(2000)

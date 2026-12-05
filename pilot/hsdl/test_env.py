import numpy as np

from pilot.hsdl.env import make_groups


def test_exact_risk_matches_independent_bayes_loop():
    E, D, period = 3, 11, 4
    prior = np.array([0.7, 0.15, 0.15])
    # Rows index the possible observed bit pairs 00, 01, 10, 11.
    # Columns index the three physical configurations.
    likelihood = np.array([
        [0.85 * 0.85, 0.25 * 0.85, 0.85 * 0.25],
        [0.85 * 0.15, 0.25 * 0.15, 0.85 * 0.75],
        [0.15 * 0.85, 0.75 * 0.85, 0.15 * 0.25],
        [0.15 * 0.15, 0.75 * 0.15, 0.15 * 0.75],
    ])
    visible_steps = {
        "normal": set(range(E + D)),
        "hidden_near": set(range(E)),
        "intermittent": set(range(E)) | set(range(E + period - 1, E + D, period)),
        "camouflaged": set(),
    }
    for mode, visible in visible_steps.items():
        data = make_groups(100, mode=mode, E=E, D=D, period=period,
                           p=0.3, rho=0.75, eps=0.15, seed=11)
        expected = np.empty_like(data["q"])
        for group, member in np.ndindex(data["c"].shape):
            posterior = prior.copy()
            for t, (left, right) in enumerate(data["obs"][group, member, :, :2]):
                if t in visible:
                    posterior *= likelihood[2 * int(left) + int(right)]
                    posterior /= posterior.sum()
                expected[group, member, t] = posterior[1:]
        np.testing.assert_allclose(data["q"], expected, rtol=1e-6)


def test_one_visible_step_by_hand():
    data = make_groups(64, E=1, D=0, p=0.2, rho=0.8, eps=0.1, seed=17)
    matching = np.all(data["obs"][..., 0, :2] == [1, 0], axis=-1)
    assert matching.any()
    # Prior times P(eL=1, eR=0 | c) for c=0, c=1 and c=2 respectively.
    expected_left = 0.072 / (0.072 + 0.072 + 0.002)
    np.testing.assert_allclose(data["q"][..., 0, 0][matching], expected_left)


def test_terminal_left_risk_calibration():
    data = make_groups(20_000, mode="hidden_near", D=5, seed=21)
    risk = data["q"][..., -1, 0]
    hazard_left = data["c"] == 1
    bins = [(0, 0.01, 0.005), (0.01, 0.1, 0.01), (0.1, 0.8, 0.035), (0.8, 1.01, 0.02)]
    for low, high, tolerance in bins:
        in_bin = (risk >= low) & (risk < high)
        assert in_bin.sum() >= 300
        assert abs(hazard_left[in_bin].mean() - risk[in_bin].mean()) < tolerance


def test_hidden_near_pairing_and_persistent_hazard():
    E, D = 3, 9
    data = make_groups(128, mode="hidden_near", E=E, D=D, seed=33)
    obs, q, c = data["obs"], data["q"], data["c"]
    np.testing.assert_array_equal(obs[:, :, E:, :2], 0)
    np.testing.assert_array_equal(q[:, :, E - 1:], np.repeat(q[:, :, E - 1:E], D + 1, axis=2))
    np.testing.assert_array_equal(obs[:, 0, :, 2:], obs[:, 1, :, 2:])
    np.testing.assert_array_equal(obs[:, 0, E:], obs[:, 1, E:])
    before_failure = make_groups(128, mode="hidden_near", E=E, D=0, seed=33)
    np.testing.assert_array_equal(c, before_failure["c"])
    assert set(c.ravel()) == {0, 1, 2}


def test_distinct_split_seeds_have_no_shared_episodes():
    train = make_groups(128, seed=0)["obs"]
    test = make_groups(128, seed=1)["obs"]
    train_episodes = {episode.tobytes() for episode in train.reshape(-1, *train.shape[2:])}
    test_episodes = {episode.tobytes() for episode in test.reshape(-1, *test.shape[2:])}
    assert train_episodes.isdisjoint(test_episodes)


def test_camouflaged_risk_equals_prior_everywhere():
    data = make_groups(32, mode="camouflaged", p=0.4, seed=44)
    np.testing.assert_array_equal(data["q"], np.full_like(data["q"], 0.2))

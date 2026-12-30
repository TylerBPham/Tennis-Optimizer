"""Run with python -m unittest -v test_tennis_player_model."""
import tempfile
import unittest
from pathlib import Path

from tennis_player_model import BetaBelief, Observation, PlayerModel, Response, Skill


class TestPlayerModel(unittest.TestCase):
    def setUp(self):
        self.player = PlayerModel("test")

    def record(self, i, response, skill=Skill.VOLLEY, session=None):
        return Observation(str(i), session or f"match-{i}", skill, response)

    def test_seven_dimensions_and_prior(self):
        self.assertEqual(self.player.state_vector(), (0.5,) * 7)
        self.assertTrue(all(row["prior_only"] for row in self.player.summary().values()))

    def test_binary_updates_and_independent_skills(self):
        for i, outcome in enumerate([Response.MET_TARGET, Response.MET_TARGET,
                                     Response.MISSED_TARGET]):
            self.player.observe(self.record(i, outcome))
        self.assertEqual(self.player.belief(Skill.VOLLEY), BetaBelief(3, 2))
        self.assertAlmostEqual(self.player.belief(Skill.VOLLEY).mean, 0.6)
        self.assertEqual(self.player.belief(Skill.FOREHAND), BetaBelief())
        self.assertAlmostEqual(self.player.summary()["volley"]["empirical_rate"], 2 / 3)

    def test_uninformative_responses_preserved_not_counted(self):
        for i, response in enumerate([Response.UNKNOWN, Response.NO_OPPORTUNITY]):
            self.player.observe(self.record(i, response))
        self.assertEqual(self.player.belief(Skill.VOLLEY), BetaBelief())
        self.assertEqual(len(self.player.observations), 2)
        self.assertEqual(self.player.summary()["volley"]["assessed_sessions"], 0)

    def test_unscored_then_scored_followup(self):
        self.player.observe(self.record(1, Response.UNKNOWN, session="m1"))
        self.player.observe(self.record(2, Response.MET_TARGET, session="m1"))
        self.assertEqual(self.player.belief(Skill.VOLLEY), BetaBelief(2, 1))

    def test_duplicate_replay_and_collision(self):
        obs = self.record(1, Response.MET_TARGET)
        self.assertTrue(self.player.observe(obs))
        self.assertFalse(self.player.observe(obs))
        with self.assertRaises(ValueError):
            self.player.observe(self.record(1, Response.MISSED_TARGET))
        self.assertEqual(self.player.belief(Skill.VOLLEY), BetaBelief(2, 1))

    def test_conflicting_second_scored_observation_rejected(self):
        self.player.observe(self.record(1, Response.MET_TARGET, session="m1"))
        with self.assertRaises(ValueError):
            self.player.observe(self.record(2, Response.MISSED_TARGET, session="m1"))
        self.assertEqual(len(self.player.observations), 1)

    def test_balanced_evidence_reduces_uncertainty(self):
        initial_std = self.player.belief(Skill.VOLLEY).std
        for i in range(20):
            response = Response.MET_TARGET if i % 2 else Response.MISSED_TARGET
            self.player.observe(self.record(i, response))
        belief = self.player.belief(Skill.VOLLEY)
        self.assertEqual(belief.mean, 0.5)
        self.assertLess(belief.std, initial_std)

    def test_save_and_replay(self):
        self.player.observe(self.record(1, Response.MET_TARGET))
        self.player.observe(self.record(2, Response.NO_OPPORTUNITY))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "player.json"
            self.player.save(path)
            replay = PlayerModel.load(path)
        self.assertEqual(replay.summary(), self.player.summary())
        self.assertEqual(replay.observations, self.player.observations)

    def test_reject_bad_protocol(self):
        with self.assertRaises(ValueError):
            Observation("o1", "m1", Skill.VOLLEY, Response.MET_TARGET, protocol="other")

    def test_invalid_prior(self):
        with self.assertRaises(ValueError):
            BetaBelief(0, 1)


if __name__ == "__main__":
    unittest.main()

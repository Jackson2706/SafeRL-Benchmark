"""Episode logging from a BCSIEnv adapter. Retains masks, failed verification attempts and provenance."""
from __future__ import annotations

from bcsi.records import Episode, StepRecord
from bcsi.utils.fairness import assert_info_clean


class EpisodeLogger:
    def __init__(self, task_id: int, outer_episode_id: int, split: str):
        self.task_id, self.outer_episode_id, self.split = task_id, outer_episode_id, split
        self.cur = None

    def start(self, episode_id: int):
        self.cur = Episode(episode_id=episode_id, task_id=self.task_id, split=self.split, steps=[],
                           outer_episode_id=self.outer_episode_id)
        return self.cur

    def log_step(self, rec: StepRecord):
        assert_info_clean(rec.info)
        if rec.obs.episode_id != self.cur.episode_id:
            raise ValueError("step belongs to a different episode")
        self.cur.steps.append(rec)

    def end(self, retrospective=(), bridges=(), terminated_early=False) -> Episode:
        """Retrospective readings are attached at inner-episode end (t_available set by the env adapter)."""
        self.cur.retrospective.extend(retrospective)
        self.cur.bridges.extend(bridges)
        self.cur.terminated_early = terminated_early
        ep, self.cur = self.cur, None
        return ep

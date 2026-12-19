"""Bound online updates by newly admitted, complete episodes between blocks."""


class EpisodeUpdateGate:
    def __init__(self, block_steps=50, episodes_per_block=10, state=None):
        if block_steps < 1 or episodes_per_block < 1:
            raise ValueError('Positive block steps and episode count required')
        self.block_steps = block_steps
        self.episodes_per_block = episodes_per_block
        self.remaining_steps = block_steps
        self.completed_blocks = 0
        self.waiting_ids = set()
        self.seen = set()
        if state:
            if (state['block_steps'], state['episodes_per_block']) != (block_steps, episodes_per_block):
                raise ValueError('Resume pacing configuration differs from checkpoint')
            self.remaining_steps = state['remaining_steps']
            self.completed_blocks = state['completed_blocks']
            self.waiting_ids = set(state['waiting_episode_ids'])
            self.seen = set(state['seen_episode_ids'])

    @property
    def waiting(self):
        return self.remaining_steps == 0

    def admit(self, episode_id, outcome):
        """Call only after validation and insertion into the replay pools."""
        if episode_id in self.seen:
            return
        self.seen.add(episode_id)
        if self.waiting and outcome in ('success', 'failure'):
            self.waiting_ids.add(episode_id)
            if len(self.waiting_ids) >= self.episodes_per_block:
                self.remaining_steps = self.block_steps
                self.waiting_ids.clear()

    def updated(self):
        if self.waiting:
            raise RuntimeError('Learner update attempted while waiting for episodes')
        self.remaining_steps -= 1
        if self.waiting:
            self.completed_blocks += 1

    def progress(self):
        return dict(block_steps=self.block_steps, episodes_per_block=self.episodes_per_block,
                    remaining_steps=self.remaining_steps, completed_blocks=self.completed_blocks,
                    waiting=self.waiting, episodes_received=len(self.waiting_ids),
                    episodes_needed=max(0, self.episodes_per_block-len(self.waiting_ids)) if self.waiting else 0)

    def snapshot(self):
        return dict(self.progress(), waiting_episode_ids=sorted(self.waiting_ids),
                    seen_episode_ids=sorted(self.seen))

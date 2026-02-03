import torch
from collections import defaultdict, deque


class MultiAgentReplayBuffer:
    def __init__(
        self,
        max_size: int,
        device: str = "cpu",
    ):
        self.max_size = max_size
        self.device = torch.device(device)

        self.buffer = defaultdict(lambda: deque(maxlen=max_size))
        self.size = 0

    def add(self, agent_id, s, a, r, s_next, done):
        """
        Store a transition for one agent.
        All inputs are converted to torch tensors on device.
        """
        transition = (
            torch.as_tensor(s, dtype=torch.float32, device=self.device),
            torch.as_tensor(a, dtype=torch.long, device=self.device),
            torch.as_tensor(r, dtype=torch.float32, device=self.device),
            torch.as_tensor(s_next, dtype=torch.float32, device=self.device),
            torch.as_tensor(done, dtype=torch.float32, device=self.device),
        )

        self.buffer[agent_id].append(transition)
        self.size = min(self.size + 1, self.max_size)

    def sample_all(self):
        """
        Return full trajectories per agent (on-policy style, paper-aligned).

        Returns:
            dict[agent_id] -> dict with stacked tensors
        """
        batch = {}

        for agent_id, transitions in self.buffer.items():
            if len(transitions) == 0:
                continue

            s, a, r, s_next, d = zip(*transitions)

            batch[agent_id] = {
                "states": torch.stack(s),
                "actions": torch.stack(a),
                "rewards": torch.stack(r),
                "next_states": torch.stack(s_next),
                "dones": torch.stack(d),
            }

        return batch

    def is_full(self):
        return self.size >= self.max_size

    def clear(self):
        self.buffer.clear()
        self.size = 0

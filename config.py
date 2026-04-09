from dataclasses import dataclass

@dataclass
class GroupingConfig:
    max_tasks: int = 6
    random_state: int = 42

    gamma: float = 0.95
    lr: float = 1e-3
    batch_size: int = 64
    replay_size: int = 10000
    target_update_every: int = 20

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: float = 0.995

    episodes: int = 400

    reward_clip_min: float = -1.5
    reward_clip_max: float = 2.0

    eps_num: float = 1e-8
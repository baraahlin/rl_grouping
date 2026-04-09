import numpy as np

class FeatureGroupingEnv:
    def __init__(self, stats, max_tasks=6, reward_clip=(-1.5, 2.0), random_state=42):
        self.stats = stats
        self.max_tasks = max_tasks
        self.reward_clip = reward_clip
        self.rng = np.random.default_rng(random_state)

        self.d = stats.n_features_
        self.reset_episode_counters()

    def reset_episode_counters(self):
        self.episodes_completed = 0
        self.usage_count = np.zeros(self.d, dtype=float)

    def reset(self):
        self.feature_order = self.rng.permutation(self.d)
        self.step_idx = 0
        self.tasks = [[] for _ in range(self.max_tasks)]
        self.assigned_features = []
        self.assignment = np.full(self.d, fill_value=-1, dtype=int)  # -1 discard/unassigned
        return self._get_state(self.feature_order[self.step_idx])

    def _global_redundancy(self, feat_idx):
        if len(self.assigned_features) == 0:
            return 0.0
        return float(self.stats.abs_corr_[feat_idx, self.assigned_features].mean())

    def _task_similarity(self, feat_idx, task_idx):
        members = self.tasks[task_idx]
        if len(members) == 0:
            return 0.0
        e_i = self.stats.feature_profiles_[feat_idx]
        prototype = self.stats.feature_profiles_[members].mean(axis=0)

        num = np.dot(e_i, prototype)
        den = (np.linalg.norm(e_i) * np.linalg.norm(prototype)) + 1e-8
        return float(num / den)

    def _usage_score(self, feat_idx):
        if self.episodes_completed == 0:
            return 0.0
        return float(self.usage_count[feat_idx] / self.episodes_completed)

    def _get_state(self, feat_idx):
        r_i = self.stats.relevance_[feat_idx]
        q_i = self._global_redundancy(feat_idx)
        h_i = self._usage_score(feat_idx)
        c_i = self.stats.class_contrib_[feat_idx]

        sims = [self._task_similarity(feat_idx, k) for k in range(self.max_tasks)]

        state = np.array([r_i, q_i, h_i, c_i] + sims, dtype=np.float32)
        return state

    def _local_redundancy(self, feat_idx, task_idx):
        members = self.tasks[task_idx]
        if len(members) == 0:
            return 0.0
        return float(self.stats.abs_corr_[feat_idx, members].mean())

    def step(self, action):
        feat_idx = self.feature_order[self.step_idx]
        r_i = self.stats.relevance_[feat_idx]
        q_i = self._global_redundancy(feat_idx)
        c_i = self.stats.class_contrib_[feat_idx]

        if action < self.max_tasks:
            task_idx = action
            s_ik = self._task_similarity(feat_idx, task_idx)
            red_local = self._local_redundancy(feat_idx, task_idx)
            comp_k = (len(self.tasks[task_idx]) + 1) / self.d

            reward = (
                1.0 * r_i
                + 0.8 * c_i
                + 0.6 * s_ik
                - 0.7 * red_local
                - 0.2 * comp_k
            )

            self.tasks[task_idx].append(feat_idx)
            self.assigned_features.append(feat_idx)
            self.assignment[feat_idx] = task_idx
            self.usage_count[feat_idx] += 1

        else:
            reward = (
                0.6 * (1.0 - r_i)
                + 0.4 * q_i
                + 0.4 * (1.0 - c_i)
            )
            self.assignment[feat_idx] = -1

        reward = float(np.clip(reward, *self.reward_clip))

        self.step_idx += 1
        done = self.step_idx >= self.d

        if done:
            self.episodes_completed += 1
            next_state = np.zeros(4 + self.max_tasks, dtype=np.float32)
        else:
            next_feat = self.feature_order[self.step_idx]
            next_state = self._get_state(next_feat)

        info = {
            "feature_idx": feat_idx,
            "assignment": self.assignment.copy(),
            "tasks": [t.copy() for t in self.tasks]
        }

        return next_state, reward, done, info
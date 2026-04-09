import numpy as np
from config import GroupingConfig
from feature_stats import FeatureStats
from grouping_env import FeatureGroupingEnv
from dqn_agent import DQNAgent

def train_grouping(X_train, y_train):
    cfg = GroupingConfig()

    stats = FeatureStats(random_state=cfg.random_state).fit(X_train, y_train)
    env = FeatureGroupingEnv(
        stats,
        max_tasks=cfg.max_tasks,
        reward_clip=(cfg.reward_clip_min, cfg.reward_clip_max),
        random_state=cfg.random_state
    )

    state_dim = 4 + cfg.max_tasks
    action_dim = cfg.max_tasks + 1

    agent = DQNAgent(
        input_dim=state_dim,
        output_dim=action_dim,
        lr=cfg.lr,
        gamma=cfg.gamma,
        replay_size=cfg.replay_size,
        batch_size=cfg.batch_size,
        eps_start=cfg.eps_start,
        eps_end=cfg.eps_end,
        eps_decay=cfg.eps_decay
    )

    best_reward = -np.inf
    best_assignment = None
    best_tasks = None

    episode_rewards = []

    for ep in range(cfg.episodes):
        state = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            agent.train_step()

            state = next_state
            total_reward += reward

        if ep % cfg.target_update_every == 0:
            agent.update_target()

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if total_reward > best_reward:
            best_reward = total_reward
            best_assignment = info["assignment"]
            best_tasks = info["tasks"]

    return {
        "best_reward": best_reward,
        "best_assignment": best_assignment,
        "best_tasks": best_tasks,
        "episode_rewards": episode_rewards,
        "stats": stats,
        "agent": agent
    }
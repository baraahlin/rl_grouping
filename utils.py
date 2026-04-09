# utils.py

import numpy as np


def set_seed(seed=42):
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize_tasks(tasks):
    """
    Returns simple stats about grouping
    """
    sizes = [len(t) for t in tasks if len(t) > 0]

    if len(sizes) == 0:
        return {
            "num_tasks": 0,
            "avg_size": 0,
            "max_size": 0,
            "min_size": 0
        }

    return {
        "num_tasks": len(sizes),
        "avg_size": float(np.mean(sizes)),
        "max_size": int(np.max(sizes)),
        "min_size": int(np.min(sizes))
    }


def print_task_summary(tasks):
    stats = summarize_tasks(tasks)

    print("\n=== Task Summary ===")
    print(f"Active tasks: {stats['num_tasks']}")
    print(f"Avg size: {stats['avg_size']:.2f}")
    print(f"Max size: {stats['max_size']}")
    print(f"Min size: {stats['min_size']}")
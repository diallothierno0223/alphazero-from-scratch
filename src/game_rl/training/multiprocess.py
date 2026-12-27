from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import torch

from collections import deque
from pathlib import Path

import torch

from game_rl.mcts.mcts import MCTS
from game_rl.models.model import PolicyValueNet
from game_rl.training.self_play import self_play

def _worker_self_play(args):
    state_dict, input_shape, action_size, n_games, n_sims, c, add_noise, alpha, epsilon, game, seed = args

    # 1. Brider PyTorch dans CE processus
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    # 2. Reconstruire réseau + MCTS locaux (évite les soucis de pickle sur net.predict)
    net = PolicyValueNet(input_shape, action_size)
    net.load_state_dict(state_dict)
    net.eval()
    mcts = MCTS(net.predict, c)

    # Graine distincte par worker pour diversifier les parties
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 3. Retourne une simple liste (picklable)
    return self_play(mcts, n_games, n_sims, add_noise=add_noise, alpha=alpha, epsilon=epsilon, game=game)

def parallel_self_play(net, ref, n_workers, games_per_iter, n_sims, c, add_noise, alpha, epsilon, game, it):
    # Extraire les poids sur CPU avant d'envoyer aux workers
    state_dict = {k: v.cpu() for k, v in net.state_dict().items()}

    # Répartir games_per_iter (ex: 100 -> 25, 25, 25, 25)
    base, rem = divmod(games_per_iter, n_workers)
    chunks = [base + (1 if i < rem else 0) for i in range(n_workers)]

    tasks = [
        (state_dict, ref.input_shape, ref.action_size, n_games, n_sims, c, add_noise, alpha, epsilon, game, it * 1000 + i)
        for i, n_games in enumerate(chunks) if n_games > 0
    ]

    ctx = mp.get_context("spawn")
    merged = []
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
        for worker_examples in ex.map(_worker_self_play, tasks):
            merged.extend(worker_examples)
    return merged
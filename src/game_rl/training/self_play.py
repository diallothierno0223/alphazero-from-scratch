import numpy as np
from game_rl.games.morpion import Morpion
from game_rl.games.ultimateTTT import UTTT


def self_play(mcts, n_games, n_sims, temp_moves=4, add_noise = True, alpha=1, epsilon=0.25, game="UTTT"):
    """Joue n_games parties contre lui-même et renvoie les exemples (état, pi, z)."""
    examples = []

    for _ in range(n_games):
        if game == "MORPION":
            board = Morpion()
        else : 
            board = UTTT()
        history = []                                  # (état, pi, joueur)

        while not board.is_end():
            pi = mcts.search(n_sims, board, add_noise = add_noise, alpha=alpha, epsilon=epsilon)
            history.append((board.encode(), pi, board.current_player))

            # Exploration au début de partie, puis coup le plus visité
            if len(board.history) < temp_moves:
                move = np.random.choice(board.action_size, p=pi)
            else:
                move = np.argmax(pi)
            board.play(int(move))

        winner = board.get_winner()                   # 1, -1 ou 0
        for state, pi, player in history:
            z = float(winner * player)
            for s, p in board.symmetries(state, pi):
                examples.append((s, p, z))

    return examples


def self_play_batch(mcts, n_games, n_sims, temp_moves=4, add_noise=True, alpha=1, epsilon=0.25, game="UTTT"):
    """Joue n_games parties en parallèle (batch) et renvoie les exemples (état, pi, z)."""
    examples = []

    if game == "MORPION":
        boards = [Morpion() for _ in range(n_games)]
    else:
        boards = [UTTT() for _ in range(n_games)]

    histories = [[] for _ in range(n_games)]
    active_idx = list(range(n_games))

    while active_idx:
        active_boards = [boards[i] for i in active_idx]
        pis = mcts.batch_search(n_sims, active_boards, add_noise=add_noise, alpha=alpha, epsilon=epsilon)

        next_active_idx = []
        for i, pi in zip(active_idx, pis):
            board = boards[i]
            histories[i].append((board.encode(), pi, board.current_player))

            # Exploration au début de partie, puis coup le plus visité
            if len(board.history) < temp_moves:
                move = np.random.choice(board.action_size, p=pi)
            else:
                move = np.argmax(pi)
            board.play(int(move))

            if board.is_end():
                winner = board.get_winner()  # 1, -1 ou 0
                for state, hist_pi, player in histories[i]:
                    z = float(winner * player)
                    for s, p in board.symmetries(state, hist_pi):
                        examples.append((s, p, z))
            else:
                next_active_idx.append(i)

        active_idx = next_active_idx

    return examples
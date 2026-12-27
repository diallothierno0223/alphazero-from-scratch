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
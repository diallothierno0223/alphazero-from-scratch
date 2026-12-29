import numpy as np
from game_rl.games.morpion import Morpion
from game_rl.games.ultimateTTT import UTTT
from game_rl.mcts.node import Node


def new_board(game="UTTT"):
    if game == "MORPION":
        return Morpion()
    return UTTT()


def choose_move(board, pi, temp_moves):
    # Exploration au début de partie, puis coup le plus visité
    if len(board.history) < temp_moves:
        return int(np.random.choice(board.action_size, p=pi))
    return int(np.argmax(pi))


def add_examples(examples, board, history):
    """Partie terminée : chaque position reçoit z = résultat du point de vue du joueur qui devait jouer."""
    winner = board.get_winner()                   # 1, -1 ou 0
    for state, pi, player in history:
        z = float(winner * player)                # player vaut 1 ou -1
        for s, p in board.symmetries(state, pi):
            examples.append((s, p, z))


def self_play(mcts, n_games, n_sims, temp_moves=10, add_noise = True, alpha=1, epsilon=0.25, game="UTTT"):
    """Joue n_games parties contre lui-même (une à la fois) et renvoie les exemples (état, pi, z)."""
    examples = []

    for _ in range(n_games):
        board = new_board(game)
        history = []                                  # (état, pi, joueur)
        racine = Node()

        while not board.is_end():
            pi = mcts.search(n_sims, board, add_noise = add_noise, alpha=alpha, epsilon=epsilon, racine=racine)
            history.append((board.encode(), pi, board.current_player))

            move = choose_move(board, pi, temp_moves)
            board.play(move)
            racine = racine.child(move) or Node()     # on garde le sous-arbre du coup joué

        add_examples(examples, board, history)

    return examples


def self_play_batch(mcts, n_games, n_sims, temp_moves=10, add_noise=True, alpha=1, epsilon=0.25, game="UTTT",
                    n_parallel=None, reuse_tree=True):
    """Joue n_games parties, n_parallel à la fois, toutes les feuilles MCTS étant évaluées en un seul batch.

    Dès qu'une partie se termine, une nouvelle prend sa place : le batch reste plein au lieu de
    se vider petit à petit (sinon la fin d'itération ne tourne qu'avec quelques parties).
    reuse_tree : on repart du sous-arbre du coup joué au lieu de reconstruire l'arbre à chaque coup."""
    if n_parallel is None:
        n_parallel = n_games

    examples = []
    boards, histories, racines = [], [], []
    started = 0
    while started < min(n_games, n_parallel):
        boards.append(new_board(game))
        histories.append([])
        racines.append(Node())
        started += 1

    while boards:
        pis = mcts.batch_search(n_sims, boards, add_noise=add_noise, alpha=alpha, epsilon=epsilon, racines=racines)

        next_boards, next_histories, next_racines = [], [], []
        for board, history, racine, pi in zip(boards, histories, racines, pis):
            history.append((board.encode(), pi, board.current_player))

            move = choose_move(board, pi, temp_moves)
            board.play(move)

            if board.is_end():
                add_examples(examples, board, history)
                if started < n_games:                       # une nouvelle partie remplace celle-ci
                    next_boards.append(new_board(game))
                    next_histories.append([])
                    next_racines.append(Node())
                    started += 1
            else:
                child = racine.child(move) if reuse_tree else None
                next_boards.append(board)
                next_histories.append(history)
                next_racines.append(child if child is not None else Node())

        boards, histories, racines = next_boards, next_histories, next_racines

    return examples

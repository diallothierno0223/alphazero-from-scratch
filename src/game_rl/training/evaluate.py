import numpy as np
from game_rl.games.morpion import Morpion
from game_rl.games.ultimateTTT import UTTT
from game_rl.training.self_play import new_board


_cache = {}


def evaluate_vs_random(mcts, n_games=50, n_sims=50, game="UTTT"):
    """Renvoie (victoires, nuls, défaites) de l'agent contre un joueur aléatoire.
    Les n_games parties sont jouées en parallèle : les coups de l'agent passent par un seul batch_search."""
    boards = [new_board(game) for _ in range(n_games)]
    agents = [1 if g % 2 == 0 else -1 for g in range(n_games)]   # l'agent alterne X et O

    while True:
        active = [g for g in range(n_games) if not boards[g].is_end()]
        if not active:
            break

        # Coups du joueur aléatoire
        for g in active:
            if boards[g].current_player != agents[g]:
                boards[g].play(int(np.random.choice(np.flatnonzero(boards[g].get_valid_moves()))))

        # Coups de l'agent, tous en même temps
        agent_turn = [g for g in active if not boards[g].is_end() and boards[g].current_player == agents[g]]
        if agent_turn:
            pis = mcts.batch_search(n_sims, [boards[g] for g in agent_turn])
            for g, pi in zip(agent_turn, pis):
                boards[g].play(int(np.argmax(pi)))

    wins = draws = losses = 0
    for board, agent in zip(boards, agents):
        result = board.get_winner() * agent # type: ignore
        if result > 0:
            wins += 1
        elif result == 0:
            draws += 1
        else:
            losses += 1

    return wins, draws, losses


def _negamax(board):
    """Value exacte de la position, du point de vue du joueur qui doit jouer."""
    key = (tuple(board.board.tolist()), board.current_player)
    if key in _cache:
        return _cache[key]

    if board.is_end():
        value = board.get_winner() * board.current_player   # -1 (perdu) ou 0 (nul)
    else:
        value = -2
        for move in np.flatnonzero(board.get_valid_moves()):
            board.play(int(move))
            value = max(value, -_negamax(board))             # ce qui est bon pour l'adversaire est mauvais pour moi
            board.undo()

    _cache[key] = value
    return value


def minimax_move(board):
    """Un coup optimal, tiré au hasard parmi les coups de même valeur."""
    best_value, best_moves = -2, []
    for move in np.flatnonzero(board.get_valid_moves()):
        board.play(int(move))
        value = -_negamax(board)
        board.undo()
        if value > best_value:
            best_value, best_moves = value, [int(move)]
        elif value == best_value:
            best_moves.append(int(move))
    return int(np.random.choice(best_moves))


def evaluate_vs_minimax(mcts, n_games=50, n_sims=100, show_losses=True):
    """Renvoie (victoires, nuls, défaites) de l'agent contre un minimax parfait."""
    wins = draws = losses = 0

    for g in range(n_games):
        board = Morpion()
        agent = 1 if g % 2 == 0 else -1
        moves = []                                    # coups de la partie, dans l'ordre

        while not board.is_end():
            if board.current_player == agent:
                move = int(np.argmax(mcts.search(n_sims, board)))
            else:
                move = minimax_move(board)
            board.play(move)
            moves.append(move)

        result = board.get_winner() * agent  # type: ignore
        if result > 0:
            wins += 1
        elif result == 0:
            draws += 1
        else:
            losses += 1
            if show_losses:
                _show_game(moves, agent)

    return wins, draws, losses


def _show_game(moves, agent):
    """Rejoue et affiche une partie coup par coup."""
    side = "X" if agent == 1 else "O"
    print(f"\n----- Partie perdue (agent = {side}) : {moves} -----")
    replay = Morpion()
    for i, move in enumerate(moves):
        who = "agent" if replay.current_player == agent else "minimax"
        replay.play(move)
        print(f"Coup {i + 1} ({who}) : case {move}")
        replay.display()
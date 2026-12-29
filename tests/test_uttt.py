from game_rl.games.ultimateTTT import UTTT
from game_rl.games.morpion import Morpion
from game_rl.mcts.mcts import MCTS
from game_rl.mcts.node import Node
from game_rl.training.buffer import ReplayBuffer
from game_rl.training.self_play import self_play_batch
import numpy as np
import pytest


def uniform_model(x) :
    """Faux réseau : politique uniforme et valeur nulle."""
    return np.ones((len(x), 81)) / 81, np.zeros(len(x))


def test_players_are_plus_minus_one() :
    b = UTTT()
    assert b.current_player == 1
    b.play(40)
    assert b.current_player == -1
    b.undo()
    assert b.current_player == 1
    assert b.get_valid_moves().all()


def test_winner_matches_macro() : 
    rng = np.random.default_rng(1)
    for _ in range(20) : 
        b = UTTT()
        while not b.is_end() : 
            b.play(int(rng.choice(np.flatnonzero(b.get_valid_moves()))))
        x_line = any((b.macro[0] & m) == m for m in UTTT.WIN_MASKS)
        o_line = any((b.macro[1] & m) == m for m in UTTT.WIN_MASKS)
        assert b.get_winner() == (1 if x_line else -1 if o_line else 0)
        if b.get_winner() != 0 : 
            assert b.get_winner() == -b.current_player   # celui qui vient de jouer a gagné
        assert not b.get_valid_moves().any()


def _position_with_winning_move(seed) : 
    """Partie aléatoire jusqu'à une position où un coup gagne immédiatement."""
    rng = np.random.default_rng(seed)
    b = UTTT()
    while not b.is_end() : 
        winning = []
        for m in np.flatnonzero(b.get_valid_moves()) : 
            b.play(int(m))
            if b.get_winner() == -b.current_player : 
                winning.append(int(m))
            b.undo()
        if winning : 
            return b, winning
        b.play(int(rng.choice(np.flatnonzero(b.get_valid_moves()))))
    return None, None


def test_mcts_finds_winning_move_uttt() : 
    mcts = MCTS(uniform_model, 1.5)
    found = 0
    for seed in range(20) : 
        b, winning = _position_with_winning_move(seed)
        if b is None : 
            continue
        found += 1
        pi = mcts.search(400, b)
        assert int(np.argmax(pi)) in winning
    assert found > 0


def test_undo_restores_state() :
    b = UTTT()
    rng = np.random.default_rng(0)
    for _ in range(30) :
        if b.is_end() :
            break
        b.play(int(rng.choice(np.flatnonzero(b.get_valid_moves()))))
    enc, valid, player = b.encode().copy(), b.get_valid_moves().copy(), b.current_player
    if b.is_end() :
        return
    b.play(int(np.flatnonzero(b.get_valid_moves())[0]))
    b.undo()
    assert np.array_equal(b.encode(), enc)
    assert np.array_equal(b.get_valid_moves(), valid)
    assert b.current_player == player


def test_mcts_finds_winning_move_morpion() :
    m = Morpion()
    for move in [0, 3, 1, 4] :     # X peut gagner en 2
        m.play(move)
    mcts = MCTS(lambda x : (np.ones((len(x), 9)) / 9, np.zeros(len(x))), 1.5)
    pi = mcts.search(200, m)
    assert np.argmax(pi) == 2


def test_dirichlet_noise_is_applied() :
    mcts = MCTS(uniform_model, 1.5)
    racine = Node()
    mcts.search(2, UTTT(), add_noise=True, racine=racine)
    assert not np.allclose(racine.p, racine.p[0])    # priors uniformes + bruit → plus uniformes


def test_tree_reuse() :
    mcts = MCTS(uniform_model, 1.5)
    b = UTTT()
    racine = Node()
    pi = mcts.search(50, b, racine=racine)
    move = int(np.argmax(pi))
    sub = racine.child(move)
    assert sub is not None and sub.n > 0
    n_before = sub.n
    b.play(move)
    mcts.search(10, b, racine=sub)
    assert sub.n == n_before + 10


def test_self_play_values() :
    mcts = MCTS(uniform_model, 1.5)
    examples = self_play_batch(mcts, 3, 4, game="UTTT", n_parallel=2)
    assert len(examples) > 0
    zs = {z for _, _, z in examples}
    assert zs <= {-1.0, 0.0, 1.0}
    for s, p, z in examples :
        assert s.shape == (5, 9, 9) and p.shape == (81,)
        assert abs(p.sum() - 1) < 1e-6


def test_replay_buffer_wraps() :
    buf = ReplayBuffer(5, (1, 3, 3), 9)
    examples = [(np.full((1, 3, 3), i % 2), np.ones(9) / 9, float(i)) for i in range(8)]
    buf.extend(examples)
    assert len(buf) == 5
    assert sorted(buf.state_dict()["zs"].tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]

    other = ReplayBuffer(5, (1, 3, 3), 9)
    other.load_state_dict(examples)              # ancien format : liste de tuples
    assert np.array_equal(other.state_dict()["zs"], buf.state_dict()["zs"])

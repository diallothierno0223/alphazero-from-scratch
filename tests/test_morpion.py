from morpion_rl.games.morpion import Morpion
import numpy as np 
import pytest

def test_initialisation() : 
    m = Morpion()
    assert m.current_player == 1
    assert np.sum(m.board) == 0
    assert len(m.history) == 0
    assert m._result is None


def test_copy() : 
    m = Morpion()
    c = m.copy()
    c.play(1)

    assert c.current_player != m.current_player
    assert c.history != m.history
    assert any(c.board != m.board) 

def test_play() : 
    m = Morpion()

    with pytest.raises(ValueError) : 
        m.play(-1)

    m.play(0)

    with pytest.raises(ValueError) : 
        m.play(0)

    for i in range(1, 7) : m.play(i)

    with pytest.raises(ValueError) : 
        m.play(7)

    assert m._result != None



def test_compute_winner() : 
    m = Morpion()
    init = m.board.copy()
    x_win = np.array([1, -1, 1, -1, 1, -1, 1, 0, 0])
    o_win = np.array([1, 1, -1, 1, -1, 0, -1, 0, 0])
    null_win = np.array([1, 1, -1, -1, 1, 1, 1, -1, -1])

    assert m._compute_winner() is None

    m.board = x_win
    m.current_player = -1
    assert m._compute_winner() == 1

    m.board = o_win
    m.current_player = 1
    assert m._compute_winner() == -1

    m.board = null_win
    assert m._compute_winner() == 0


def test_get_valid_moves() : 
    m = Morpion()
    assert all(m.get_valid_moves())

    m.play(0)
    valid = np.ones(9, dtype=bool)
    valid[0] = False
    assert all(m.get_valid_moves() == valid)

    m._result = 1
    assert all(m.get_valid_moves() == np.zeros(9, dtype=bool))


def test_encode():
    m = Morpion()
    m.play(4)                      # X joue au centre, c'est au tour de O
    e = m.encode()

    assert e.shape == (1, 3, 3)
    assert e[0, 1, 1] == -1        # pion de X = adversaire pour O

    m.play(0)                      # O joue en haut à gauche, c'est au tour de X
    e = m.encode()

    assert e[0, 1, 1] == 1         # pion de X = le sien
    assert e[0, 0, 0] == -1        # pion de O = adversaire


def test_undo_after_win():
    m = Morpion()
    for move in [0, 3, 1, 4, 2]:   # X aligne la ligne du haut
        m.play(move)
    assert m.get_winner() == 1

    m.undo()

    assert m._result is None
    assert m.current_player == 1
    assert m.board[2] == 0
    m.play(2)                      # doit être de nouveau autorisé
    assert m.get_winner() == 1


def test_undo_empty():
    m = Morpion()
    with pytest.raises(IndexError):
        m.undo()
from .base import Base
import numpy as np
import copy

class Morpion(Base) : 
    def __init__(self):
        super().__init__()
        self.current_player = 1        # 1 ou -1
        self.history = []
        self.board = np.zeros((9), dtype=int)
        self._result = None

        self.action_size = 9           # nombre total d'actions possibles
        self.input_shape = (1, 3, 3)   # forme du tenseur d'entrée du réseau


    def copy(self) : 
        return copy.deepcopy(self)

    def play(self, move):
        if not(-1 < move < 9) :
            raise ValueError(f"move = {move} is invalid, move need to be 0 <= move <= 8")

        if self.board[move] != 0 : 
            raise ValueError(f"move = {move} is invalid, this box is already used")

        if self._result != None : 
            raise ValueError("Game is already end !")
        
        self.board[move] = self.current_player
        self.history.append(move)
        self.current_player *= -1
        self._result = self._compute_winner()

    def undo(self):
        if len(self.history) > 0 : 
            move = self.history.pop()
            self.board[move] = 0
            self.current_player *= -1
            self._result = None
        else : 
            raise IndexError("undo is impossible :  no one play at this time !")

    def _compute_winner(self):
        A = self.board.reshape((3, 3))
        winner = None 
        if any(np.abs(A.sum(axis=0)) == 3) or any(np.abs(A.sum(axis=1)) == 3) or np.abs(np.trace(A)) == 3 or np.abs(np.trace(np.fliplr(A))) == 3 :
            winner = self.current_player * -1
        elif np.all(self.board != 0) : 
            winner = 0

        return winner

    def display(self) -> None:
        symbols = {1: "X", -1: "O", 0: "."}
        for row in self.board.reshape(3, 3):
            print(" ".join(symbols[int(v)] for v in row))
        print()

    def get_valid_moves(self) -> np.ndarray:
        if self._result != None : 
            return np.zeros(self.action_size, dtype=bool)
        return self.board == 0

    def encode(self) -> np.ndarray:
        return self.current_player * self.board.reshape(self.input_shape) 

    def symmetries(self, state: np.ndarray, pi: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        board = state[0]                  # (3, 3), on retire le canal
        pi_2d = pi.reshape(3, 3)          # pi remis en grille, case i ↔ (i // 3, i % 3)

        results = []
        for k in range(4):                # 0°, 90°, 180°, 270°
            b = np.rot90(board, k)
            p = np.rot90(pi_2d, k)
            for flip in (False, True):    # sans / avec miroir
                if flip:
                    b2, p2 = np.fliplr(b), np.fliplr(p)
                else:
                    b2, p2 = b, p
                results.append((b2[np.newaxis].copy(), p2.flatten().copy()))
        return results


if __name__ == "__main__":
    m = Morpion()
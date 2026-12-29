from abc import ABC, abstractmethod 
from typing import Self
import numpy as np

class Base(ABC) : 

    _result : int | None
    current_player: int            # 1 ou -1
    action_size: int               # nombre total d'actions possibles
    input_shape: tuple[int, ...]   # forme du tenseur d'entrée du réseau


    @abstractmethod
    def copy(self) -> Self : 
        """This method return a copy of the objet base (self)"""
        pass

    @abstractmethod
    def play(self, move : int) -> None : 
        pass

    @abstractmethod
    def get_valid_moves(self) -> np.ndarray : 
        """mask of true false de la taille du nombre d'action"""
        pass
    
    @abstractmethod
    def undo(self) -> None : 
        pass

    @abstractmethod
    def _compute_winner(self) -> int| None : 
        """1 for X, -1 for o, 0 for null and None for in progress"""
        pass



    @abstractmethod
    def encode(self) -> np.ndarray:
        """État vu par current_player (ses pions = 1), de forme input_shape."""
        pass

    @abstractmethod
    def display(self) -> None:
        """Affiche le plateau dans le terminal (debug)."""
        pass

    @abstractmethod
    def symmetries(self, state: np.ndarray, pi: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Renvoie toutes les versions équivalentes (state, pi) d'un exemple,
        l'original compris. Un jeu sans symétrie renvoie [(state, pi)]."""
        pass

    def get_winner(self) -> int | None:
        return self._result

    def is_end(self) -> bool : 
        return self._result is not None


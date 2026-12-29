import math

import numpy as np


class Node :
    """Noeud de l'arbre MCTS.

    Les statistiques des enfants sont rangées dans des tableaux numpy (un indice par coup légal)
    pour calculer le score PUCT de tous les enfants en une seule opération vectorisée.
    Le noeud enfant (objet Node) n'est créé que lorsqu'il est visité pour la première fois.
    """

    def __init__(self) :
        self.n = 0              # nombre de visites de ce noeud
        self.moves = None       # coups légaux (np.ndarray d'entiers), None tant que le noeud n'est pas développé
        self.p = None           # prior de chaque enfant
        self.child_n = None     # nombre de visites de chaque enfant
        self.child_w = None     # somme des valeurs de chaque enfant (du point de vue de ce noeud)
        self.children = {}      # {indice dans moves : Node}


    def is_leaf(self) :
        return self.moves is None


    def expand(self, p : np.ndarray, mask : np.ndarray) :
        self.moves = np.flatnonzero(mask)
        self.p = p[self.moves].astype(np.float64)
        self.child_n = np.zeros(len(self.moves))
        self.child_w = np.zeros(len(self.moves))


    def choose_children(self, c) : # la verif is leaf se fait dans mcts
        q = self.child_w / np.maximum(self.child_n, 1)          # Q = 0 pour un enfant jamais visité
        u = c * self.p * (max(1.0, math.sqrt(self.n)) / (1 + self.child_n))
        i = int(np.argmax(q + u))

        if i not in self.children :
            self.children[i] = Node()
        return i, int(self.moves[i]), self.children[i]


    def child(self, move) :
        """Sous-arbre atteint en jouant move, ou None s'il n'a jamais été visité."""
        if self.moves is None :
            return None
        i = np.flatnonzero(self.moves == move)
        if len(i) == 0 :
            return None
        return self.children.get(int(i[0]))

import numpy as np 


class Node : 
    def __init__(self, p, n=0, w=0) : 
        self.p = p
        self.n = n
        self.w = w
        self.children = {} # {move : Node}


    def compute_q(self) : 
        return self.w / self.n if self.n != 0 else 0.0


    def is_leaf(self) : 
        return len(self.children.keys()) == 0

    def choose_children(self, c) : # la verif is leaf se fait dans mcts
        best_move = None
        best_score = -np.inf
        r_n_p = np.sqrt(self.n)
        for move, child in self.children.items() :
            score = child.compute_q() + c * child.p * (np.max([1, r_n_p]) / (1 + child.n))
            if score > best_score :
                best_move = move
                best_score = score
        return best_move, self.children[best_move]

    
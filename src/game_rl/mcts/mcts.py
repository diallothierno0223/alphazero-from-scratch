from game_rl.games.base import Base
from game_rl.mcts.node import Node

import numpy as np

class MCTS: 
    def __init__(self, model, c) : 
        self.model = model
        self.c = c

    def select(self, racine : Node, board : Base) :
        path = [racine]
        node = racine
        while not node.is_leaf() : 
            move, node = node.choose_children(self.c)
            board.play(move)                            # type: ignore                     
            path.append(node)

        return node, path

    def evaluate(self, board : Base) : 
        if board.is_end() : 
            winner = board.get_winner()
            assert winner is not None
            return board.get_valid_moves(), winner * board.current_player  
        else : 
            p, v = self.model(board.encode())

            if p.sum() <= 0 : 
                p = np.ones(board.action_size) / board.action_size

            p[~board.get_valid_moves()] = 0
            p = p / (1e-10 + p.sum())
            return (p, v) 
            

    def expand(self, node : Node, p : np.ndarray, mask : np.ndarray)  : 
        for move, proba in enumerate(p) : 
            if mask[move]: 
                node.children[move] = Node(proba)


    def backpropagate(self, path : list, v, board : Base) : 
        for node in reversed(path) : 
            v = -v
            node.n += 1
            node.w += v

        for i in range(len(path) - 1) : 
            board.undo()

    def format_result(self, node : Node, board : Base) : 
        N = np.zeros(board.action_size) 
        for move, child in node.children.items() : 
            N[move] = child.n

        N = N / N.sum()  
        return N

    def search(self, n, board : Base, epsilon = 0.25, alpha = 1, add_noise = False) : 
        if n < 2: 
            raise ValueError(f"Nombre de simulation trop petit : {n} doit etre supérieur ou egal a 2")

        if board.is_end() : 
            raise ValueError("Partie déjà terminé !")

        
        racine = Node(1) 

        for _ in range(n) : 
            node, path = self.select(racine, board)
            p, v = self.evaluate(board)
            
            if not board.is_end() :
                valid_move = board.get_valid_moves() 
                if add_noise and node is racine: 
                    derichlet = np.full(board.action_size, alpha, dtype=np.float32)
                    derichlet[~valid_move] = 1e-10
                    derichlet = np.random.dirichlet(derichlet)
                    p = (1 - epsilon) * p + epsilon * derichlet
                    p = p / p.sum()

                self.expand(node, p, valid_move)

            self.backpropagate(path, v, board)

        N = self.format_result(racine, board)
        return N


    def evaluate_batch(self, boards : list[Base]) : 
        if len(boards) < 1 : 
            raise ValueError("le Borads est vide")
        ps, vs, bs, pos_i = [], [], [], []
        for pos, board in enumerate(boards) : 
            if board.is_end() : 
                winner = board.get_winner()
                assert winner is not None
                ps.append(board.get_valid_moves())
                vs.append(winner * board.current_player)
            else : 
                pos_i.append(pos)
                bs.append(board.encode())
                ps.append(None) 
                vs.append(None)

        if bs: 
            pm, vm = self.model(np.array(bs))
            for pos, p, v in zip(pos_i, pm, vm) : 
                if p.sum() <= 0 : 
                    p = np.ones(boards[pos].action_size) / boards[pos].action_size

                p[~boards[pos].get_valid_moves()] = 0
                p = p / (1e-10 + p.sum())

                ps[pos] = p.copy()
                vs[pos] = v.copy()

        return ps, vs
                
    def batch_search(self, n, boards : list[Base], epsilon = 0.25, alpha = 1, add_noise = False) : 
        if n < 2: 
            raise ValueError(f"Nombre de simulation trop petit : {n} doit etre supérieur ou egal a 2")

        active_idx = []
        for i, b in enumerate(boards) : 
            if not b.is_end() : 
                active_idx.append(i)

        racines = [Node(1) for _ in range(len(boards))]
        
        for _ in range(n) : 
            if not active_idx : 
                break

            nodes = []
            paths = []

            for i in active_idx : 
                node, path = self.select(racines[i], boards[i])
                nodes.append(node)
                paths.append(path)

            ps, vs = self.evaluate_batch(boards)

            for i, node, path in zip(active_idx, nodes, paths) : 
                racine = racines[i]
                board = boards[i]
                if not board.is_end() :
                    p = ps[i]
                    valid_move = board.get_valid_moves() 
                    if add_noise and node is racine: 
                        derichlet = np.full(board.action_size, alpha, dtype=np.float32)
                        derichlet[~valid_move] = 1e-10
                        derichlet = np.random.dirichlet(derichlet)
                        p = (1 - epsilon) * p + epsilon * derichlet
                        p = p / p.sum()

                    self.expand(node, ps[i], valid_move)

                self.backpropagate(path, vs[i], board)

        Ns = []
        for racine, board in zip(racines, boards) : 
            Ns.append(self.format_result(racine, board))


        return Ns

        
                
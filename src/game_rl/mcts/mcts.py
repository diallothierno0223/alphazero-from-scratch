from game_rl.games.base import Base
from game_rl.mcts.node import Node

import numpy as np

class MCTS:
    def __init__(self, model, c) :
        self.model = model
        self.c = c

    def select(self, racine : Node, board : Base) :
        """Descend jusqu'à une feuille en jouant les coups sur board.
        Renvoie (feuille, chemin des noeuds, indices des coups choisis)."""
        path = [racine]
        idxs = []
        node = racine
        while not node.is_leaf() :
            i, move, node = node.choose_children(self.c)
            board.play(move)                            # type: ignore
            path.append(node)
            idxs.append(i)

        return node, path, idxs


    def evaluate_batch(self, boards : list[Base]) :
        """Évalue toutes les positions en un seul appel au réseau.
        Renvoie (ps, vs, masks) : p et mask valent None pour une position terminale."""
        if len(boards) < 1 :
            raise ValueError("le Borads est vide")

        ps = [None] * len(boards)
        vs = [0.0] * len(boards)
        masks = [None] * len(boards)
        bs, pos_i = [], []
        for pos, board in enumerate(boards) :
            if board.is_end() :
                winner = board.get_winner()
                assert winner is not None
                vs[pos] = winner * board.current_player   # -1 (le joueur qui doit jouer a perdu) ou 0
            else :
                pos_i.append(pos)
                bs.append(board.encode())

        if bs:
            pm, vm = self.model(np.stack(bs))
            for pos, p, v in zip(pos_i, pm, vm) :
                mask = boards[pos].get_valid_moves()
                p = p * mask
                if p.sum() <= 0 :
                    p = mask.astype(np.float64)
                p = p / p.sum()

                ps[pos] = p
                vs[pos] = float(v)
                masks[pos] = mask

        return ps, vs, masks


    def add_noise(self, node : Node, alpha, epsilon) :
        """Bruit de Dirichlet sur les priors d'un noeud développé (la racine)."""
        derichlet = np.random.dirichlet(np.full(len(node.moves), alpha))
        node.p = (1 - epsilon) * node.p + epsilon * derichlet


    def expand(self, node : Node, p : np.ndarray, mask : np.ndarray)  :
        node.expand(p, mask)


    def backpropagate(self, path : list, idxs : list, v, board : Base) :
        # v est la valeur pour le joueur qui doit jouer dans la feuille : on change de signe à chaque niveau
        for node in path :
            node.n += 1

        for node, i in zip(reversed(path[:-1]), reversed(idxs)) :
            v = -v
            node.child_w[i] += v
            node.child_n[i] += 1

        for _ in idxs :
            board.undo()


    def format_result(self, node : Node, board : Base) :
        N = np.zeros(board.action_size)
        N[node.moves] = node.child_n
        N = N / N.sum()
        return N


    def search(self, n, board : Base, epsilon = 0.25, alpha = 1, add_noise = False, racine = None) :
        racines = None if racine is None else [racine]
        return self.batch_search(n, [board], epsilon=epsilon, alpha=alpha, add_noise=add_noise, racines=racines)[0]


    def batch_search(self, n, boards : list[Base], epsilon = 0.25, alpha = 1, add_noise = False, racines = None) :
        """Lance n simulations sur chaque plateau, toutes les feuilles étant évaluées en un seul batch.

        racines : liste de Node à réutiliser (un par plateau, typiquement le sous-arbre du coup
        précédent). None → nouveaux arbres. Renvoie la liste des politiques pi (visites normalisées)."""
        if n < 2:
            raise ValueError(f"Nombre de simulation trop petit : {n} doit etre supérieur ou egal a 2")

        if any(b.is_end() for b in boards) :
            raise ValueError("Partie déjà terminé !")

        if racines is None :
            racines = [Node() for _ in range(len(boards))]

        # Arbre réutilisé : la racine est déjà développée, on bruite ses priors maintenant
        if add_noise :
            for racine in racines :
                if not racine.is_leaf() :
                    self.add_noise(racine, alpha, epsilon)

        for _ in range(n) :
            nodes, paths, idxs = [], [], []
            for racine, board in zip(racines, boards) :
                node, path, idx = self.select(racine, board)
                nodes.append(node)
                paths.append(path)
                idxs.append(idx)

            ps, vs, masks = self.evaluate_batch(boards)

            for k, (node, path, idx) in enumerate(zip(nodes, paths, idxs)) :
                if ps[k] is not None :
                    self.expand(node, ps[k], masks[k])
                    if add_noise and node is racines[k] :
                        self.add_noise(node, alpha, epsilon)

                self.backpropagate(path, idx, vs[k], boards[k])

        Ns = []
        for racine, board in zip(racines, boards) :
            Ns.append(self.format_result(racine, board))

        return Ns

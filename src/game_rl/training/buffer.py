import numpy as np


class ReplayBuffer :
    """Buffer circulaire d'exemples (état, pi, z) rangés dans des tableaux numpy préalloués.

    Les états sont stockés en int8 (les encodages valent -1, 0 ou 1) : 4 fois moins de mémoire
    qu'en float32, et le tirage d'un mini-batch est une simple indexation numpy.
    Quand le buffer est plein, les exemples les plus anciens sont écrasés.
    """

    def __init__(self, max_size : int, input_shape : tuple, action_size : int) :
        self.max_size = max_size
        self.states = np.zeros((max_size, *input_shape), dtype=np.int8)
        self.pis = np.zeros((max_size, action_size), dtype=np.float32)
        self.zs = np.zeros(max_size, dtype=np.float32)
        self.pos = 0     # prochaine case à écrire
        self.size = 0    # nombre d'exemples valides


    def __len__(self) :
        return self.size


    def extend(self, examples : list) :
        """Ajoute une liste de tuples (état, pi, z)."""
        if not examples :
            return
        states, pis, zs = zip(*examples)
        self._add(np.array(states), np.array(pis), np.array(zs))


    def _add(self, states, pis, zs) :
        states_int = states.astype(np.int8)
        if not np.array_equal(states_int, states) :
            raise ValueError("ReplayBuffer stocke les états en int8 : l'encodage doit être entier dans [-128, 127]")

        n = len(zs)
        if n > self.max_size :                 # on ne garde que les plus récents
            states_int, pis, zs = states_int[-self.max_size:], pis[-self.max_size:], zs[-self.max_size:]
            n = self.max_size

        idx = (self.pos + np.arange(n)) % self.max_size
        self.states[idx] = states_int
        self.pis[idx] = pis
        self.zs[idx] = zs

        self.pos = (self.pos + n) % self.max_size
        self.size = min(self.size + n, self.max_size)


    def sample(self, batch_size : int) :
        """Tire batch_size exemples au hasard (avec remise)."""
        idx = np.random.randint(0, self.size, batch_size)
        return self.states[idx], self.pis[idx], self.zs[idx]


    def state_dict(self) -> dict :
        """Exemples valides, du plus ancien au plus récent (pour la sauvegarde)."""
        idx = np.arange(self.pos - self.size, self.pos) % self.max_size
        return {"states": self.states[idx], "pis": self.pis[idx], "zs": self.zs[idx]}


    def load_state_dict(self, data) :
        self.pos, self.size = 0, 0
        if isinstance(data, dict) :
            self._add(data["states"], data["pis"], data["zs"])
        else :                                  # ancien format : liste de tuples (état, pi, z)
            self.extend(list(data))

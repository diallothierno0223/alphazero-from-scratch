from game_rl.games.base import Base
import copy
import numpy as np 


class UTTT(Base) : 

    FULL_SMALL_BOARD = 0b111111111
    FULL_BOARD = (1 << 81) - 1
    WIN_MASKS = [
        # Lignes
        0b000000111,  # (cases 0, 1, 2)
        0b000111000,  # (cases 3, 4, 5)
        0b111000000,  # (cases 6, 7, 8)
        # Colonnes
        0b001001001,  # (cases 0, 3, 6)
        0b010010010,  # (cases 1, 4, 7)
        0b100100100,  # (cases 2, 5, 8)
        # Diagonales
        0b100010001,  # (cases 0, 4, 8)
        0b001010100,  # (cases 2, 4, 6)
    ]

    def __init__(self) : 
        self.current_player = 1 # 1 for X and -1 for O (même convention que Base et Morpion)
        self.history = []
        self.history_macro = []  # 0 ou 1 et dans undo, utiliser XOR ou & = ~ pour annuler le bit du board 
        self.board = [0, 0]
        self.macro = [0, 0]
        

        self._result = None
        self._valid = None  # cache du masque des coups valides (recalculé après play / undo)

        self.action_size = 81
        self.input_shape = (5, 9, 9) # les layer sont map X, map O, map valid move, map macro X map macro O


    def copy(self):
        return copy.deepcopy(self)

    def _me(self) : 
        """Indice du bitboard du joueur courant : 0 pour X, 1 pour O."""
        return 0 if self.current_player == 1 else 1

    def _compute_is_valid_move_mask(self) : 
        if self._valid is None : 
            self._valid = self._compute_valid()
        return self._valid

    def _compute_valid(self) : 
        if not self.history:
            valid = self.FULL_BOARD
        else:
            occupe = self.board[0] | self.board[1]
            gagnes = self.macro[0] | self.macro[1]
            zone = self.history[-1] % 9

            if (gagnes >> zone) & 1 or ((occupe >> (zone * 9)) & 0x1FF) == 0x1FF:
                mask = self.FULL_BOARD
                tmp = gagnes
                while tmp:
                    lsb = tmp & -tmp
                    idx = lsb.bit_length() - 1
                    mask &= ~(self.FULL_SMALL_BOARD << (idx * 9))
                    tmp ^= lsb
            else:
                mask = self.FULL_SMALL_BOARD << (zone * 9)

            valid = mask & ~occupe

        return valid

    def get_valid_moves(self) -> np.ndarray:
        if self._result is not None : 
            return np.zeros(self.action_size, dtype=bool)
        valid = self._compute_is_valid_move_mask()

        raw_bytes = valid.to_bytes(11, byteorder="little")
        arr = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8), bitorder="little")[:81]
        return arr.astype(bool)  # si ta docstring demande bien un masque True/False


    def _compute_win_sub_board(self, zone) : 
        sub = (self.board[self._me()] >> (zone * 9)) & 0x1FF
        return any((sub & mask) == mask for mask in self.WIN_MASKS)

    def _compute_winner(self):
        winner = None
        if any((self.macro[0] & mask) == mask for mask in self.WIN_MASKS) : 
            winner = 1
        elif any((self.macro[1] & mask) == mask for mask in self.WIN_MASKS) :
            winner = -1
        elif self._compute_is_valid_move_mask() == 0 : 
            winner = 0

        return winner


    def play(self, move):
        if not(-1 < move < 81) :
            raise ValueError(f"move = {move} is invalid, move need to be 0 <= move <= 80")

        if self._result is not None : 
            raise ValueError("Game is already end !")

        valid = self._compute_is_valid_move_mask()
        if not((valid) & (1 << move)): 
            raise ValueError(f"move = {move} is invalid, this box is already used")

        # play and add history in big board 
        me = self._me()
        self.board[me] = self.board[me] | (1 << move)
        self.history.append(move)

        # verif win and update subboard
        zone = move // 9
        res_sub = int(self._compute_win_sub_board(zone))
        self.macro[me] |= (res_sub << zone)
        self.history_macro.append(res_sub)

        # switch player
        self.current_player *= -1
        self._valid = None

        # compute global winner
        self._result = self._compute_winner()


    def undo(self) -> None:
        if not self.history : 
            raise IndexError("undo is impossible :  no one play at this time !")

        self.current_player *= -1

        move = self.history.pop()
        won = self.history_macro.pop()
        zone =  move //  9

        me = self._me()
        self.board[me] &= ~(1 << move)
        self.macro[me] &= ~(won << zone)

        self._result = None
        self._valid = None

    def _bits_to_grid(self, mask: int) -> np.ndarray:
        """Convertit un bitboard 81 bits (9 sous-plateaux de 9 bits) en grille 2D (9, 9)."""
        raw = mask.to_bytes(11, byteorder="little")
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:81]
        # Réorganise les 9 blocs de 9 bits en vraie grille spatiale 9x9
        return bits.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)

    def _macro_to_grid(self, macro: int) -> np.ndarray:
        """Convertit un macro 9 bits en grille (9, 9) où chaque sous-plateau gagné est rempli de 1."""
        raw = macro.to_bytes(2, byteorder="little")
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:9]
        # Étend chaque bit (3, 3) en un bloc de taille 3x3 -> (9, 9)
        return bits.reshape(3, 3).repeat(3, axis=0).repeat(3, axis=1)

    def encode(self) -> np.ndarray:
        me = self._me()
        opp = me ^ 1

        valid_mask = self._compute_is_valid_move_mask()

        state = np.empty(self.input_shape, dtype=np.float32)
        state[0] = self._bits_to_grid(self.board[me])
        state[1] = self._bits_to_grid(self.board[opp])
        state[2] = self._bits_to_grid(valid_mask)
        state[3] = self._macro_to_grid(self.macro[me])
        state[4] = self._macro_to_grid(self.macro[opp])

        return state


    def display(self) -> None:
        x_grid = self._bits_to_grid(self.board[0])
        o_grid = self._bits_to_grid(self.board[1])
        valid_grid = self._bits_to_grid(self._compute_is_valid_move_mask())

        print(f"\nJoueur courant : {'X (1)' if self.current_player == 1 else 'O (-1)'}")
        if self.history:
            last = self.history[-1]
            print(f"Dernier coup : {last} (zone {last // 9}, case {last % 9}) -> prochaine zone : {last % 9}")

        print()
        for r in range(9):
            if r in (3, 6):
                print("------+-------+------")
            row_chars = []
            for c in range(9):
                if c in (3, 6):
                    row_chars.append("|")
                if x_grid[r, c]:
                    row_chars.append("X")
                elif o_grid[r, c]:
                    row_chars.append("O")
                elif valid_grid[r, c]:
                    row_chars.append("·")  # coup jouable
                else:
                    row_chars.append(" ")
            print(" ".join(row_chars))
        print()


    def symmetries(self, state: np.ndarray, pi: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        # Passe pi de l'ordre (zone * 9 + cell) vers la vraie grille 2D (9, 9)
        pi_grid = pi.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)

        results = []
        for k in range(4):
            # Rotation de k * 90° sur les axes spatiaux
            s_rot = np.rot90(state, k=k, axes=(1, 2))
            p_rot = np.rot90(pi_grid, k=k)

            # Repasse p_rot de la grille 2D (9, 9) vers l'ordre (zone * 9 + cell)
            p_flat = p_rot.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(81)
            results.append((s_rot.copy(), p_flat.copy()))

            # Symétrie miroir horizontale
            s_flip = np.flip(s_rot, axis=2)
            p_flip = np.fliplr(p_rot)

            p_flip_flat = p_flip.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(81)
            results.append((s_flip.copy(), p_flip_flat.copy()))

        return results
# AlphaZero from scratch ♟️

An AlphaZero-style agent written from scratch in Python and PyTorch. It learns to play using only the rules of the game: no human games and no hand-written strategy, just **Monte Carlo Tree Search**, a **neural network** and **self-play**.

I am building it one game at a time, from the simplest to the hardest:

- [x] **Phase 1: tic-tac-toe.** Solved: the agent draws every evaluation game against a perfect minimax player.
- [ ] **Phase 2: ultimate tic-tac-toe**
- [ ] **Phase 3: chess**

Tic-tac-toe comes first because its perfect strategy is known: if the agent loses to minimax, there is a bug or it has not learned enough.

## Results

One full training run with the default settings (20 iterations of 100 self-play games, about 10 minutes on a 2-core CPU):

| Iteration | vs random player (W / D / L) | vs perfect minimax (W / D / L) |
| --- | --- | --- |
| 5 | 46 / 4 / 0 | 0 / 50 / 0 |
| 10 | 50 / 0 / 0 | 0 / 50 / 0 |
| 15 | 48 / 2 / 0 | 0 / 50 / 0 |
| 20 | 49 / 1 / 0 | 0 / 50 / 0 |

- Each cell covers 50 games, and the agent alternates between X and O.
- A draw is the best possible result against minimax, since a perfect player never loses at tic-tac-toe.
- Against minimax, the agent only gets **2 simulations per move**, so it relies almost entirely on what the network has learned, not on search.

Training is not seeded, so results vary slightly from one run to the next.

## How it works

```mermaid
flowchart LR
    A[Self-play<br/>MCTS + network] -->|state, π, z| B[Replay buffer]
    B --> C[Train the network]
    C -->|better policy and value| A
    C --> D[Evaluate<br/>vs random and minimax]
```

### 1. The network

A small policy-value network (about 76,000 parameters) looks at the board from the point of view of the player to move:

- **Input:** a 1 × 3 × 3 tensor (`1` = my pieces, `-1` = opponent, `0` = empty)
- **Body:** a convolution with 64 filters, then a dense layer with 128 units
- **Policy head:** a probability for each of the 9 moves
- **Value head:** the expected result, between -1 (loss) and 1 (win)

### 2. The search (MCTS)

For each move, the agent runs simulations made of three steps:

1. **Select** a path down the tree with the PUCT rule, which balances good moves and unexplored ones:

$$\text{score}(a) = Q(a) + c \cdot P(a) \cdot \frac{\sqrt{N}}{1 + N(a)}$$

2. **Evaluate and expand** the position reached: the network gives the move probabilities and the value. There are no random rollouts. Finished games use their real result.
3. **Backpropagate** the value up the tree, flipping its sign at every level because the players alternate.

The visit counts at the root give **π**, a better policy than the one the network proposed.

### 3. Self-play

The agent plays against itself and records `(state, π, z)`, where **z** is the final result for the player to move. To keep the games varied:

- Dirichlet noise is added to the move probabilities at the root of the tree;
- the first 4 moves are sampled from π, then the most visited move is played.

Each position is stored in its **8 symmetric versions** (4 rotations, with and without a mirror), which gives 8 times more data for free.

### 4. Training

The network learns to predict π and z from the last 50,000 examples:

$$\text{loss} = -\sum_a \pi(a) \log p(a) + (z - v)^2$$

The optimiser is AdamW, with a learning rate of 1e-3 and a weight decay of 1e-4.

## Getting started

You need [uv](https://docs.astral.sh/uv/) and Python 3.13+. No GPU is required.

```bash
git clone https://github.com/diallothierno0223/alphazero-from-scratch.git
cd alphazero-from-scratch
uv sync
```

**Train the agent** (evaluated and saved every 5 iterations in `checkpoints/`):

```bash
uv run python main.py
```

**Resume a training run** from the last checkpoint:

```bash
uv run python -c "from main import main; main(resume='latest.pt')"
```

**Run the tests:**

```bash
uv run pytest
```

### Main settings

These are the parameters of `main()` in [main.py](main.py):

| Parameter | Default | Role |
| --- | --- | --- |
| `n_iterations` | 20 | Number of self-play + training cycles |
| `games_per_iter` | 100 | Self-play games per iteration |
| `n_sims` | 100 | MCTS simulations per move |
| `c` | 1.5 | Exploration constant in PUCT |
| `alpha`, `epsilon` | 1.0, 0.25 | Shape and weight of the Dirichlet noise |
| `max_buffer` | 50,000 | Size of the replay buffer |

## Project structure

```text
├── main.py                  # training loop
├── src/morpion_rl/
│   ├── games/
│   │   ├── base.py          # interface that every game implements
│   │   └── morpion.py       # tic-tac-toe rules, encoding and symmetries
│   ├── mcts/
│   │   ├── node.py          # tree node and PUCT score
│   │   └── mcts.py          # select, evaluate, expand, backpropagate
│   ├── models/
│   │   └── model.py         # policy-value network
│   └── training/
│       ├── self_play.py     # generates training examples
│       ├── trainer.py       # loss and optimisation
│       ├── evaluate.py      # matches against random and minimax players
│       └── checkpoint.py    # save and resume
└── tests/                   # tests of the game rules
```

*"Morpion" is the French word for tic-tac-toe. Code comments are in French.*

The search only talks to the abstract `Base` class (`play`, `undo`, `get_valid_moves`, `encode`...), so it does not depend on the game. This is what will make it reusable for ultimate tic-tac-toe and chess.

## Differences from the original AlphaZero

This is a learning project that runs on a laptop, so some parts are simplified:

- a small convolutional network instead of a deep residual one;
- games played one after the other instead of thousands in parallel;
- a new search tree for each move, instead of reusing the previous one;
- data augmentation with symmetries, as in AlphaGo Zero (AlphaZero dropped it to stay general).

## Next steps

- Ultimate tic-tac-toe: new rules and encoding, larger network
- Faster self-play, with network evaluations grouped in batches
- Chess

## References

- Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, 2017, [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)
- Silver et al., *Mastering the game of Go without human knowledge*, Nature, 2017

## Author

**Thierno Diallo**, Data Science & AI engineering student at ESILV and Data Scientist apprentice at Stellantis · [Portfolio](https://diallo-thierno-portfolio.vercel.app/en) · [LinkedIn](https://www.linkedin.com/in/thierno-diallo-4b35601bb/)
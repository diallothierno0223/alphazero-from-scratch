from collections import deque
from pathlib import Path
import time

import torch

from game_rl.games.morpion import Morpion
from game_rl.games.ultimateTTT import UTTT
from game_rl.mcts.mcts import MCTS
from game_rl.models.model import PolicyValueNet
from game_rl.training.self_play import self_play, self_play_batch
from game_rl.training.trainer import train
from game_rl.training.evaluate import evaluate_vs_random, evaluate_vs_minimax
from game_rl.training.checkpoint import save_checkpoint, load_checkpoint

from game_rl.training.multiprocess import parallel_self_play

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def main(n_iterations=70, games_per_iter=64, n_sims=200, c=1.5,
         add_noise=True, alpha=1.0, epsilon=0.25, max_buffer=500000,
         eval_every=10, save_every=10, resume=None, game = "UTTT"):
    if game == "MORPION" : 
        ref = Morpion()  # juste pour lire les tailles
    else :  
        ref = UTTT()              

    net = PolicyValueNet(ref.input_shape, ref.action_size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    mcts = MCTS(net.predict, c)

    if resume is not None:
        buffer, start_it = load_checkpoint(CKPT_DIR, resume, net, optimizer, max_buffer)
        print(f"Reprise depuis {resume} : itération {start_it}, buffer de {len(buffer)} exemples")
    else:
        buffer, start_it = deque(maxlen=max_buffer), 0

    for it in range(start_it, start_it + n_iterations):
        start = time.time()
        # examples = parallel_self_play(
        #     net, ref, n_workers=4, games_per_iter=games_per_iter,
        #     n_sims=n_sims, c=c, add_noise=add_noise, alpha=alpha,
        #     epsilon=epsilon, game=game, it=it,
        # )
        # buffer.extend(examples)
        
        buffer.extend(self_play_batch(mcts, games_per_iter, n_sims,
                                add_noise=add_noise, alpha=alpha, epsilon=epsilon, game=game))  # type: ignore

        # buffer.extend(self_play(mcts, games_per_iter, n_sims,
        #                                 add_noise=add_noise, alpha=alpha, epsilon=epsilon, game=game))  # type: ignore
        end = time.time()
        print(f"temps : {end - start}")
        

        print(f"\n=== Itération {it + 1} : {len(buffer)} exemples ===")
        train(net, optimizer, buffer, epochs=4, batch_size=64)

        if it % eval_every == 0:
            w, d, l = evaluate_vs_random(mcts, n_sims=n_sims, game=game)
            print(f"Contre aléatoire : {w} V / {d} N / {l} D")

            if game == "MORPION" : 
                w, d, l = evaluate_vs_minimax(mcts, n_sims=2, show_losses=False)
                print(f"Contre minimax   : {w} V / {d} N / {l} D")

        if (it + 1) % save_every == 0:
            save_checkpoint(net, optimizer, buffer, it + 1, CKPT_DIR, f"checkpoint-{it + 1}.pt")
            save_checkpoint(net, optimizer, buffer, it + 1, CKPT_DIR, "latest.pt")


if __name__ == "__main__":
    main()                                # premier entraînement
    # main(resume="latest.pt")            # pour reprendre
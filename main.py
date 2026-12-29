from pathlib import Path
import time

import torch

from game_rl.mcts.mcts import MCTS
from game_rl.models.model import PolicyValueNet
from game_rl.training.self_play import self_play, self_play_batch, new_board
from game_rl.training.buffer import ReplayBuffer
from game_rl.training.trainer import train
from game_rl.training.evaluate import evaluate_vs_random, evaluate_vs_minimax
from game_rl.training.checkpoint import save_checkpoint, load_checkpoint

from game_rl.training.multiprocess import parallel_self_play

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def main(n_iterations=70, games_per_iter=256, n_parallel=128, n_sims=200, c=1.5,
         add_noise=True, alpha=1.0, epsilon=0.25, temp_moves=10, max_buffer=500000,
         train_steps=1000, batch_size=512,
         eval_every=10, save_every=10, resume=None, game = "UTTT", device=None):
    ref = new_board(game)  # juste pour lire les tailles

    # GPU si disponible, sinon CPU (ou forcer avec device="cpu" / "cuda")
    if device is None :
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"Device : {device}")

    net = PolicyValueNet(ref.input_shape, ref.action_size).to(device)   # .to() AVANT l'optimizer et le chargement
    if device.type == "cuda" :
        net = net.to(memory_format=torch.channels_last)   # convolutions plus rapides sur GPU (tensor cores)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    mcts = MCTS(net.predict, c)
    buffer = ReplayBuffer(max_buffer, ref.input_shape, ref.action_size)

    if resume is not None:
        start_it = load_checkpoint(CKPT_DIR, resume, net, optimizer, buffer)
        print(f"Reprise depuis {resume} : itération {start_it}, buffer de {len(buffer)} exemples")
    else:
        start_it = 0

    for it in range(start_it, start_it + n_iterations):
        start = time.time()
        # examples = parallel_self_play(
        #     net, ref, n_workers=4, games_per_iter=games_per_iter,
        #     n_sims=n_sims, c=c, add_noise=add_noise, alpha=alpha,
        #     epsilon=epsilon, game=game, it=it,
        # )
        # buffer.extend(examples)

        buffer.extend(self_play_batch(mcts, games_per_iter, n_sims, temp_moves=temp_moves,
                                add_noise=add_noise, alpha=alpha, epsilon=epsilon, game=game,
                                n_parallel=n_parallel))  # type: ignore

        # buffer.extend(self_play(mcts, games_per_iter, n_sims, temp_moves=temp_moves,
        #                                 add_noise=add_noise, alpha=alpha, epsilon=epsilon, game=game))  # type: ignore
        t_self_play = time.time() - start

        print(f"\n=== Itération {it + 1} : {len(buffer)} exemples ===")
        start = time.time()
        train(net, optimizer, buffer, n_steps=train_steps, batch_size=batch_size)
        t_train = time.time() - start
        print(f"temps : self-play {t_self_play:.1f}s | entraînement {t_train:.1f}s")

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
    # main(device="cpu")                  # forcer le CPU

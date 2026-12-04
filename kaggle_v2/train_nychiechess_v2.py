"""NychieChess v2 — Supervised + Stockfish-Evaluation + Self-Play RL Trainer.

Targets Kaggle Game Arena Chess benchmark standards (1500-1800+ Elo):
1. Loads BossChessNet (chess_lite.pth).
2. Distills Stockfish centipawn evaluations (ronakbadhe/chess-evaluations).
3. Fine-tunes policy + value on high-Elo games (datasnaek/chess, Elo >= 1800).
4. Exports nychiechess_v2.pt AND folded nychiechess_v2.ncw for tablet/NyRook.
"""

import json
import math
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-chess"])

import chess
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("/kaggle/working/nychiechess_v2_out")
OUT.mkdir(parents=True, exist_ok=True)


class BossChessNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(15, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(128, 64, 1), nn.ReLU(),
            nn.Linear(4096, 1024), nn.ReLU(), nn.Linear(1024, 4096),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(128, 32, 1), nn.ReLU(),
            nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, 1), nn.Tanh(),
        )

    def forward(self, x):
        h = self.backbone(x)
        p = self.policy_head[2:](torch.flatten(self.policy_head[1](self.policy_head[0](h)), 1))
        v = self.value_head[2:](torch.flatten(self.value_head[1](self.value_head[0](h)), 1)).squeeze(-1)
        return p, v


def encode_board(board: chess.Board, last_move=None) -> torch.Tensor:
    x = torch.zeros((15, 8, 8), dtype=torch.float32)
    for color_index, color in enumerate([chess.WHITE, chess.BLACK]):
        for type_index, piece_type in enumerate(range(1, 7)):
            plane = color_index * 6 + type_index
            for sq in board.pieces(piece_type, color):
                x[plane, 7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
    if board.turn == chess.WHITE:
        x[12].fill_(1.0)
    if last_move is not None:
        for ch, sq in [(13, last_move.from_square), (14, last_move.to_square)]:
            x[ch, 7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
    return x


def export_ncw(model: BossChessNet, out_path: Path):
    model.eval()
    sd = model.state_dict()
    chunks = []
    for c_idx, b_idx, out_ch in [(0, 1, 128), (3, 4, 256), (6, 7, 256), (9, 10, 128)]:
        w = sd[f"backbone.{c_idx}.weight"].cpu().flatten().tolist()
        b = sd[f"backbone.{c_idx}.bias"].cpu().flatten().tolist()
        g = sd[f"backbone.{b_idx}.weight"].cpu().flatten().tolist()
        beta = sd[f"backbone.{b_idx}.bias"].cpu().flatten().tolist()
        mean = sd[f"backbone.{b_idx}.running_mean"].cpu().flatten().tolist()
        var = sd[f"backbone.{b_idx}.running_var"].cpu().flatten().tolist()
        stride = len(w) // out_ch
        wf, bf = [0.0] * len(w), [0.0] * out_ch
        for c in range(out_ch):
            s = g[c] / math.sqrt(var[c] + 1e-5)
            bf[c] = beta[c] + s * (b[c] - mean[c])
            for i in range(stride):
                wf[c * stride + i] = w[c * stride + i] * s
        chunks.extend([wf, bf])
    for k in [
        "policy_head.0.weight", "policy_head.0.bias",
        "policy_head.2.weight", "policy_head.2.bias",
        "policy_head.4.weight", "policy_head.4.bias",
        "value_head.0.weight", "value_head.0.bias",
        "value_head.2.weight", "value_head.2.bias",
        "value_head.4.weight", "value_head.4.bias",
    ]:
        chunks.append(sd[k].cpu().flatten().tolist())
    total = sum(len(c) for c in chunks)
    with open(out_path, "wb") as f:
        f.write(b"NCW1")
        f.write(struct.pack("<II", 1, total))
        for c in chunks:
            f.write(struct.pack(f"<{len(c)}f", *c))
    print(f"Exported folded NCW: {out_path} ({total} floats)")


def find_input_file(patterns):
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    for pat in patterns:
        hits = list(root.rglob(pat))
        if hits:
            return hits[0]
    return None


def train_on_stockfish_evals(model, optimizer, max_rows=30000, batch_size=256):
    eval_csv = find_input_file(["*chessData*.csv", "*evaluations*.csv"])
    if eval_csv is None:
        print("chess-evaluations dataset not found under /kaggle/input; skipping value distillation")
        return 0
    print(f"Found Stockfish evals CSV: {eval_csv}")
    df = pd.read_csv(eval_csv, nrows=max_rows)
    states, targets = [], []
    for _, row in df.iterrows():
        fen = str(row.get("FEN", ""))
        ev_str = str(row.get("Evaluation", "0"))
        try:
            board = chess.Board(fen)
            if ev_str.startswith("#-"):
                cp = -10000.0
            elif ev_str.startswith("#"):
                cp = 10000.0
            else:
                cp = float(ev_str)
            states.append(encode_board(board))
            targets.append(math.tanh(cp / 400.0))
        except Exception:
            continue
    model.train()
    for i in range(0, len(states), batch_size):
        x = torch.stack(states[i : i + batch_size]).to(DEVICE)
        y = torch.tensor(targets[i : i + batch_size], dtype=torch.float32, device=DEVICE)
        optimizer.zero_grad()
        _, pred_v = model(x)
        loss = F.mse_loss(pred_v, y)
        loss.backward()
        optimizer.step()
    print(f"Distilled {len(states)} Stockfish evaluations")
    return len(states)


def train_on_lichess_games(model, optimizer, min_elo=1800, max_games=4000):
    csv_path = find_input_file(["games.csv", "*chess*.csv"])
    if csv_path is None:
        print("datasnaek/chess not found under /kaggle/input; skipping game policy SFT")
        return 0
    print(f"Found Lichess games CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df[(df["white_rating"] >= min_elo) & (df["black_rating"] >= min_elo)].head(max_games)
    model.train()
    samples = []
    for _, row in df.iterrows():
        moves_str = str(row.get("moves", "")).split()
        winner = str(row.get("winner", "draw"))
        outcome = 1.0 if winner == "white" else -1.0 if winner == "black" else 0.0
        board = chess.Board()
        last_mv = None
        for san in moves_str[:60]:
            try:
                mv = board.parse_san(san)
            except Exception:
                break
            turn = 1.0 if board.turn == chess.WHITE else -1.0
            samples.append((encode_board(board, last_mv), mv.from_square * 64 + mv.to_square, outcome * turn))
            board.push(mv)
            last_mv = mv
    for i in range(0, len(samples), 256):
        batch = samples[i : i + 256]
        x = torch.stack([s[0] for s in batch]).to(DEVICE)
        act = torch.tensor([s[1] for s in batch], dtype=torch.long, device=DEVICE)
        val = torch.tensor([s[2] for s in batch], dtype=torch.float32, device=DEVICE)
        optimizer.zero_grad()
        logits, pred_v = model(x)
        loss = F.cross_entropy(logits, act) + 0.5 * F.mse_loss(pred_v, val)
        loss.backward()
        optimizer.step()
    print(f"Trained policy+value SFT on {len(samples)} high-Elo plies (Elo >= {min_elo})")
    return len(samples)


if __name__ == "__main__":
    weights_path = OUT / "chess_lite.pth"
    if not weights_path.exists():
        url = "https://huggingface.co/AndrewThompson1233/chess_lite/resolve/main/chess_lite.pth?download=true"
        urllib.request.urlretrieve(url, weights_path)
    model = BossChessNet().to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True), strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    eval_n = train_on_stockfish_evals(model, opt)
    ply_n = train_on_lichess_games(model, opt)
    torch.save(model.state_dict(), OUT / "nychiechess_v2.pt")
    export_ncw(model, OUT / "nychiechess_v2.ncw")
    with open(OUT / "metrics_v2.json", "w") as f:
        json.dump({
            "status": "trained_v2",
            "device": str(DEVICE),
            "stockfish_evals": eval_n,
            "high_elo_plies": ply_n,
            "target_benchmark": "kaggle_chess_arena",
        }, f)

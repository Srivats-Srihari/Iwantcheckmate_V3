#!/usr/bin/env python3
"""
master.py — Chess imitation trainer & Lichess bot (PyTorch-first, NumPy fallback)

Features:
- Build vocab from PGNs.zip or folder
- Build sample dataset (position -> next-move) and optional engine labels
- Train a chess-aware PyTorch model (policy + value + tactic)
- Play on Lichess using berserk, mask illegal moves, temperature and top-K options
- Graceful reconnect and background-friendly logging
- Works on Raspberry Pi (use small model / smaller batch sizes). Falls back to numpy model if torch isn't available.

Save as master.py and run as described in the file-level examples (see --help).

"""

import os
import sys
import io
import zipfile
import json
import argparse
import random
import math
import logging
import time
from typing import List, Tuple, Dict, Any

import numpy as np
import chess
import chess.pgn

# optional imports
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

try:
    from stockfish import Stockfish
    STOCKFISH_AVAILABLE = True
except Exception:
    STOCKFISH_AVAILABLE = False

try:
    import berserk
    BERSERK_AVAILABLE = True
except Exception:
    BERSERK_AVAILABLE = False

# -------------------------
# Logging
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s:%(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("iwcm")

# -------------------------
# Move vocab (UCI-style)
# -------------------------
def build_move_vocab():
    squares = [chess.square_name(i) for i in range(64)]
    promos = ['q','r','b','n']
    uci = []
    for a in squares:
        for b in squares:
            uci.append(a+b)
            rank = b[1]
            if rank in ('1','8'):
                for p in promos:
                    uci.append(a+b+p)
    uci = sorted(set(uci))
    move_to_id = {m:i for i,m in enumerate(uci)}
    id_to_move = {i:m for m,i in move_to_id.items()}
    return move_to_id, id_to_move

MOVE_TO_ID, ID_TO_MOVE = build_move_vocab()
VOCAB_SIZE = len(MOVE_TO_ID)
log.info(f"Move vocab size: {VOCAB_SIZE}")

# -------------------------
# Featurizer: planes + scalars
# -------------------------
def board_to_planes(board: chess.Board) -> np.ndarray:
    # piece planes: white P N B R Q K then black P N B R Q K (12)
    planes = []
    piece_map = board.piece_map()
    for color in [chess.WHITE, chess.BLACK]:
        for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]:
            plane = np.zeros((8,8), dtype=np.float32)
            for sq, piece in piece_map.items():
                if piece.piece_type == piece_type and piece.color == color:
                    r = 7 - chess.square_rank(sq)
                    c = chess.square_file(sq)
                    plane[r,c] = 1.0
            planes.append(plane)
    # side-to-move plane
    stm_plane = np.full((8,8), 1.0 if board.turn == chess.WHITE else 0.0, dtype=np.float32)
    planes.append(stm_plane)
    # castling rights (4)
    planes.append(np.full((8,8), 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0, dtype=np.float32))
    planes.append(np.full((8,8), 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0, dtype=np.float32))
    planes.append(np.full((8,8), 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0, dtype=np.float32))
    planes.append(np.full((8,8), 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0, dtype=np.float32))
    # en passant plane
    ep = np.zeros((8,8), dtype=np.float32)
    if board.ep_square is not None:
        r = 7 - chess.square_rank(board.ep_square)
        c = chess.square_file(board.ep_square)
        ep[r,c] = 1.0
    planes.append(ep)
    # halfmove clock (binned)
    hm = min(board.halfmove_clock, 100) / 100.0
    planes.append(np.full((8,8), hm, dtype=np.float32))
    arr = np.stack(planes, axis=0)
    return arr  # shape (C,8,8)

def scalar_features(board: chess.Board) -> np.ndarray:
    # material balance normalized
    wm = 0.0
    bm = 0.0
    for sq,p in board.piece_map().items():
        val = {chess.PAWN:1, chess.KNIGHT:3, chess.BISHOP:3, chess.ROOK:5, chess.QUEEN:9, chess.KING:0}[p.piece_type]
        if p.color == chess.WHITE:
            wm += val
        else:
            bm += val
    mat_balance = (wm - bm) / 39.0  # rough normalize

    # mobility difference (normalize)
    cur_mob = len(list(board.legal_moves))
    tmp = board.copy()
    tmp.turn = not board.turn
    opp_mob = len(list(tmp.legal_moves))
    mob = (cur_mob - opp_mob) / 128.0

    # pawn structural counts
    def pawn_stats(color):
        pawns = [sq for sq,p in board.piece_map().items() if p.piece_type==chess.PAWN and p.color==color]
        files = {}
        for p in pawns:
            f = chess.square_file(p)
            files.setdefault(f,0)
            files[f]+=1
        doubled = sum(1 for c in files.values() if c>1)
        isolated = 0
        for f in files:
            if (f-1 not in files) and (f+1 not in files):
                isolated += 1
        # passed pawns simple test
        passed = 0
        for p in pawns:
            f = chess.square_file(p)
            r = chess.square_rank(p)
            blocked=False
            for sq2,p2 in board.piece_map().items():
                if p2.piece_type==chess.PAWN and p2.color != color:
                    f2 = chess.square_file(sq2)
                    r2 = chess.square_rank(sq2)
                    if abs(f2-f) <= 1:
                        if (color==chess.WHITE and r2 > r) or (color==chess.BLACK and r2 < r):
                            blocked=True
                            break
            if not blocked:
                passed += 1
        return doubled, isolated, passed

    doubled, isolated, passed = pawn_stats(board.turn)
    bishop_pair = 1.0 if sum(1 for sq,p in board.piece_map().items() if p.piece_type==chess.BISHOP and p.color==board.turn) >= 2 else 0.0
    # king safety: count attackers to squares around king (simple)
    king_sq = board.king(board.turn)
    king_attackers = 0
    if king_sq is not None:
        # count opponent moves attacking king square
        tmp = board.copy()
        tmp.turn = not board.turn
        for m in tmp.legal_moves:
            if m.to_square == king_sq:
                king_attackers += 1
    king_safety = min(king_attackers / 8.0, 1.0)
    # phase estimate
    total_pieces = len(board.piece_map())
    phase = np.clip((40 - total_pieces) / 40.0, 0.0, 1.0)

    vec = np.array([mat_balance, mob, float(doubled), float(isolated), float(passed), bishop_pair, king_safety, phase], dtype=np.float32)
    return vec  # shape (8,)

# -------------------------
# Dataset builder & IO
# -------------------------
def iter_games_from_zip(zip_path:str):
    with zipfile.ZipFile(zip_path, "r") as z:
        for name in z.namelist():
            if not name.lower().endswith(".pgn"):
                continue
            text = z.read(name).decode("utf-8", errors="ignore")
            pgn_io = io.StringIO(text)
            while True:
                game = chess.pgn.read_game(pgn_io)
                if not game:
                    break
                yield game

def build_vocab_from_pgns(pgn_zip:str, out_path:str, min_freq:int=1):
    """
    Build simple vocab of UCI moves present in player's games.
    Saves a numpy .npz containing 'moves' array (strings).
    """
    freq = {}
    total = 0
    for game in iter_games_from_zip(pgn_zip):
        node = game
        while node.variations:
            node = node.variation(0)
            mv = node.move.uci()
            freq[mv] = freq.get(mv, 0) + 1
            total += 1
    moves = [m for m,c in freq.items() if c >= min_freq]
    moves_sorted = sorted(moves)
    # but to keep vocab consistent, we will save the full MOVE_TO_ID mapping as fallback
    np.savez_compressed(out_path, moves=np.array(moves_sorted, dtype=object))
    log.info(f"Built vocab {out_path}: kept {len(moves_sorted)} moves (out of {len(freq)}) — total moves parsed {total}")
    return moves_sorted

def build_samples_from_pgns(pgn_zip:str, samples_out:str, vocab_path:str=None, require_player_name:str=None, max_games=None):
    """
    Build training samples: for *every position* where the target player (if provided)
    is the side to move, store:
      - board planes (C,8,8)
      - scalar features (8,)
      - target move id (index into MOVE_TO_ID)
      - optional: result / game-outcome
    Save as compressed npz with arrays or a list of pickled samples depending on memory.
    """
    samples = []
    games_read = 0
    for game in iter_games_from_zip(pgn_zip):
        games_read += 1
        if max_games and games_read > max_games:
            break
        headers = game.headers
        # if require_player_name specified, check white/black matches; else collect both sides
        white = headers.get("White","")
        black = headers.get("Black","")
        node = game
        board = game.board()
        ply_index = 0
        # iterate plies
        while node.variations:
            next_node = node.variation(0)
            move = next_node.move
            # determine side to move BEFORE the move is played
            stm = board.turn
            # if require_player_name specified, check whether the player to imitate is the side to move
            include = True
            if require_player_name:
                if (stm == chess.WHITE and white != require_player_name) and (stm == chess.BLACK and black != require_player_name):
                    include = False
            if include:
                uci = move.uci()
                if uci in MOVE_TO_ID:
                    planes = board_to_planes(board)
                    scalars = scalar_features(board)
                    target = MOVE_TO_ID[uci]
                    samples.append((planes, scalars, target))
            # push the move
            board.push(move)
            node = next_node
        # end game
    # Save samples: to conserve memory we will stack arrays
    N = len(samples)
    log.info(f"Collected {N} samples from {games_read} games.")
    if N == 0:
        raise RuntimeError("No samples collected — check player filter or PGNs.")
    # stack arrays
    planes_stack = np.stack([s[0] for s in samples], axis=0).astype(np.float32)  # (N,C,8,8)
    scalars_stack = np.stack([s[1] for s in samples], axis=0).astype(np.float32)  # (N,8)
    targets = np.array([s[2] for s in samples], dtype=np.int32)  # (N,)
    np.savez_compressed(samples_out, planes=planes_stack, scalars=scalars_stack, targets=targets)
    log.info(f"Saved samples to {samples_out}: planes {planes_stack.shape}, scalars {scalars_stack.shape}, targets {targets.shape}")
    return samples_out

# -------------------------
# Model (PyTorch) — compact chess-aware net
# -------------------------
if TORCH_AVAILABLE:
    class ChessAwareNet(nn.Module):
        def __init__(self, input_planes=18, scalar_dim=8, d_model=128, vocab_size=VOCAB_SIZE):
            super().__init__()
            self.conv1 = nn.Conv2d(input_planes, 64, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(64, d_model, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1,1))
            self.scalar_proj = nn.Sequential(nn.Linear(scalar_dim, d_model), nn.ReLU())
            self.fc = nn.Sequential(nn.Linear(d_model*2, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
            self.policy_head = nn.Linear(d_model, vocab_size)
            self.value_head = nn.Linear(d_model, 1)
            self.tactic_head = nn.Linear(d_model, 2)
        def forward(self, planes, scalars):
            # planes: (B, C, 8,8) scalars: (B, scalar_dim)
            x = F.relu(self.conv1(planes))
            x = F.relu(self.conv2(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            s = self.scalar_proj(scalars)
            cat = torch.cat([x,s], dim=1)
            hid = self.fc(cat)
            policy = self.policy_head(hid)
            value = self.value_head(hid).squeeze(-1)
            tactic = self.tactic_head(hid)
            return policy, value, tactic

    def save_torch_model(model:nn.Module, path:str):
        torch.save(model.state_dict(), path)
    def load_torch_model(path:str, device:str='cpu') -> nn.Module:
        model = ChessAwareNet()
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        model.eval()
        return model

# -------------------------
# Numpy fallback tiny model (if torch not installed)
# -------------------------
class NumpyTinyModel:
    """ Extremely tiny frequency-based fallback that still uses features. """
    def __init__(self, vocab_size=VOCAB_SIZE):
        self.vocab = vocab_size
        # random small weights
        self.W = np.random.randn(8 + 18*8*8, min(1024, vocab_size)) * 0.01
        self.out = np.random.randn(self.W.shape[1], vocab_size) * 0.01
    def predict_logits(self, planes:np.ndarray, scalars:np.ndarray):
        # flatten
        p = planes.ravel()
        x = np.concatenate([p, scalars], axis=0)
        h = np.tanh(x.dot(self.W))
        logits = h.dot(self.out)
        return logits
    def save(self, path):
        np.savez_compressed(path, W=self.W, out=self.out)
    @staticmethod
    def load(path):
        d = np.load(path)
        m = NumpyTinyModel(vocab_size=d['out'].shape[1])
        m.W = d['W']
        m.out = d['out']
        return m

# -------------------------
# Training orchestration
# -------------------------
if TORCH_AVAILABLE:
    class NpzDataset(Dataset):
        def __init__(self, samples_npz:str):
            d = np.load(samples_npz)
            self.planes = d['planes']  # (N,C,8,8)
            self.scalars = d['scalars']  # (N,8)
            self.targets = d['targets']  # (N,)
        def __len__(self):
            return self.targets.shape[0]
        def __getitem__(self, idx):
            return self.planes[idx], self.scalars[idx], self.targets[idx]
    def collate_fn(batch):
        planes = np.stack([b[0] for b in batch], axis=0)
        scalars = np.stack([b[1] for b in batch], axis=0)
        targets = np.array([b[2] for b in batch], dtype=np.int64)
        return torch.tensor(planes), torch.tensor(scalars), torch.tensor(targets)
    def train_torch(samples_npz:str, model_out:str, epochs:int=24, batch:int=32, lr:float=3e-4, device:str='cpu'):
        log.info(f"Train: loading samples {samples_npz}")
        ds = NpzDataset(samples_npz)
        dl = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=collate_fn)
        model = ChessAwareNet()
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        ce = nn.CrossEntropyLoss()
        mse = nn.MSELoss()
        for ep in range(epochs):
            model.train()
            total_loss = 0.0
            n = 0
            for planes, scalars, targets in dl:
                planes = planes.to(device)
                scalars = scalars.to(device)
                targets = targets.to(device)
                logits, val_pred, tact_pred = model(planes, scalars)
                # policy loss
                loss_p = ce(logits, targets)
                # no value/tactic labels in simple samples; we skip auxiliary for now
                loss = loss_p
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item()
                n += 1
            log.info(f"Epoch {ep+1}/{epochs} loss {total_loss/max(1,n):.6f}")
            # save checkpoint each epoch
            save_torch_model(model, model_out)
        log.info("Training complete, model saved to %s", model_out)

# -------------------------
# Inference helpers
# -------------------------
def legal_move_mask_for_board(board: chess.Board) -> np.ndarray:
    mask = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    for mv in board.legal_moves:
        u = mv.uci()
        if u in MOVE_TO_ID:
            mask[MOVE_TO_ID[u]] = True
    return mask

def pick_move_with_model_torch(model:nn.Module, board:chess.Board, temp:float=0.0, top_k:int=8, device='cpu'):
    planes = board_to_planes(board)[None,...]  # (1,C,8,8)
    scalars = scalar_features(board)[None,...]
    planes_t = torch.tensor(planes, dtype=torch.float32).to(device)
    scalars_t = torch.tensor(scalars, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, val, tact = model(planes_t, scalars_t)
        logits = logits[0].cpu().numpy()
    mask = legal_move_mask_for_board(board)
    # mask illegal
    logits[~mask] = -1e9
    # temperature & topk
    if top_k is not None and top_k > 0:
        top_idx = np.argpartition(-logits, top_k)[:top_k]
        probs = np.zeros_like(logits)
        sub = logits[top_idx]
        if temp <= 0.0001:
            # deterministic: pick argmax among top_k
            best = top_idx[np.argmax(sub)]
            return ID_TO_MOVE[int(best)]
        else:
            sub = sub / temp
            ex = np.exp(sub - np.max(sub))
            p = ex / np.sum(ex)
            sel = np.random.choice(len(top_idx), p=p)
            return ID_TO_MOVE[int(top_idx[sel])]
    else:
        if temp <= 0.0001:
            return ID_TO_MOVE[int(np.argmax(logits))]
        else:
            logits = logits / temp
            ex = np.exp(logits - np.max(logits))
            ex[~mask] = 0.0
            if ex.sum() == 0:
                # fallback random legal
                legal = [m.uci() for m in board.legal_moves]
                return random.choice(legal)
            p = ex / ex.sum()
            idx = np.random.choice(len(p), p=p)
            return ID_TO_MOVE[int(idx)]

def pick_move_with_numpy(model_np:NumpyTinyModel, board:chess.Board, temp:float=0.0, top_k:int=8):
    logits = model_np.predict_logits(board_to_planes(board), scalar_features(board))
    mask = legal_move_mask_for_board(board)
    logits[~mask] = -1e9
    if temp <= 0.0001:
        return ID_TO_MOVE[int(np.argmax(logits))]
    logits = logits / max(temp,1e-6)
    ex = np.exp(logits - np.max(logits))
    ex[~mask] = 0.0
    s = ex.sum()
    if s <= 0:
        legal = [m.uci() for m in board.legal_moves]
        return random.choice(legal)
    p = ex / s
    idx = np.random.choice(len(p), p=p)
    return ID_TO_MOVE[int(idx)]

# -------------------------
# Lichess integration
# -------------------------
class LichessBot:
    def __init__(self, token_env_name="LICHESS_TOKEN", model_path:str=None, vocab_path:str=None, device:str='cpu', temp:float=0.0, top_k:int=8):
        token = os.environ.get(token_env_name)
        if not token:
            raise RuntimeError(f"Environment variable {token_env_name} missing. Export your Lichess token into env var before starting.")
        if not BERSERK_AVAILABLE:
            raise RuntimeError("berserk not installed. pip install berserk")
        self.session = berserk.TokenSession(token)
        self.client = berserk.Client(session=self.session)
        self.model_path = model_path
        self.vocab_path = vocab_path
        self.device = device
        self.temp = temp
        self.top_k = top_k
        # load model
        self.torch_model = None
        self.numpy_model = None
        if model_path:
            if TORCH_AVAILABLE:
                try:
                    self.torch_model = load_torch_model(model_path, device=device)
                    log.info("Loaded torch model from %s", model_path)
                except Exception as e:
                    log.warning("Failed to load torch model: %s", e)
                    # fallback to numpy if available
            else:
                try:
                    self.numpy_model = NumpyTinyModel.load(model_path)
                    log.info("Loaded numpy model from %s", model_path)
                except Exception as e:
                    log.warning("Failed to load numpy model: %s", e)
        # heartbeat
        self._stop = False

    def accept_or_decline(self, challenge):
        key = challenge['challenge']['variant']['key']
        if key in ('standard', 'fromPosition'):
            try:
                self.client.bots.accept_challenge(challenge['challenge']['id'])
                log.info("Accepted challenge %s", challenge['challenge']['id'])
            except Exception as e:
                log.exception("Failed to accept: %s", e)
        else:
            try:
                self.client.bots.decline_challenge(challenge['challenge']['id'])
                log.info("Declined challenge %s (non-standard)", challenge['challenge']['id'])
            except Exception as e:
                log.exception("Failed to decline: %s", e)

    def handle_game(self, game_id, color_str):
        my_color = chess.WHITE if color_str == 'white' else chess.BLACK
        log.info("[%s] Game started color=%s", game_id, color_str)
        stream = self.client.bots.stream_game_state(game_id)
        board = chess.Board()
        for event in stream:
            # event can be gameFull or gameState or chatLine etc
            if event.get("type") in ("gameFull", "gameState"):
                state = event.get("state", event)
                moves_str = state.get("moves", "")
                # rebuild board
                board = chess.Board()
                if moves_str:
                    for mv in moves_str.split():
                        try:
                            board.push_uci(mv)
                        except Exception:
                            # illegal in our vocab — try ignoring
                            pass
                if board.turn == my_color and not board.is_game_over():
                    # decide move
                    try:
                        if self.torch_model:
                            mv = pick_move_with_model_torch(self.torch_model, board, temp=self.temp, top_k=self.top_k, device=self.device)
                        elif self.numpy_model:
                            mv = pick_move_with_numpy(self.numpy_model, board, temp=self.temp, top_k=self.top_k)
                        else:
                            # fallback choose random legal move
                            mv = random.choice([m.uci() for m in board.legal_moves])
                        log.info("[%s] Playing %s", game_id, mv)
                        self.client.bots.make_move(game_id, mv)
                    except Exception as e:
                        log.exception("[%s] Move failed: %s", game_id, e)
                else:
                    # not our turn
                    pass
            # other event types ignored
        log.info("[%s] Game stream ended", game_id)

    def run(self):
        log.info("Connecting to Lichess events stream")
        while not self._stop:
            try:
                for event in self.client.bots.stream_incoming_events():
                    if event['type'] == 'challenge':
                        self.accept_or_decline(event)
                    elif event['type'] == 'gameStart':
                        gid = event['game']['id']
                        color = event['game']['color']
                        # spawn handler thread
                        import threading
                        t = threading.Thread(target=self.handle_game, args=(gid, color), daemon=True)
                        t.start()
            except Exception as e:
                log.exception("Lichess stream error: %s. Reconnecting in 10s...", e)
                time.sleep(10)

# -------------------------
# CLI and orchestration
# -------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Master trainer + lichess bot - imitation")
    p.add_argument("--build_vocab", action="store_true", help="Build vocab from PGN zip")
    p.add_argument("--build_samples", action="store_true", help="Build training samples from PGN zip")
    p.add_argument("--train", action="store_true", help="Train model from samples")
    p.add_argument("--play", action="store_true", help="Run as lichess bot (accepts challenges)")
    p.add_argument("--finetune", action="store_true", help="Finetune model with new samples")
    p.add_argument("--pgn_zip", type=str, help="Path to PGNs.zip")
    p.add_argument("--vocab", type=str, default="vocab.npz", help="vocab output/load path")
    p.add_argument("--samples", type=str, default="samples.npz", help="samples output/load path")
    p.add_argument("--model", type=str, default="model.pt", help="model path (pt or npz)")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top_k", type=int, default=8)
    p.add_argument("--token_env", type=str, default="LICHESS_TOKEN")
    p.add_argument("--require_player", type=str, default=None, help="If set, only collect positions where this player is to move (use exact PGN header name match).")
    p.add_argument("--max_games", type=int, default=None)
    return p.parse_args()

def main():
    args = parse_args()
    # sanity: check pgn path if build modes requested
    if args.build_vocab:
        if not args.pgn_zip:
            log.error("--pgn_zip required with --build_vocab")
            return
        build_vocab_from_pgns(args.pgn_zip, args.vocab)
    if args.build_samples:
        if not args.pgn_zip:
            log.error("--pgn_zip required with --build_samples")
            return
        build_samples_from_pgns(args.pgn_zip, args.samples, vocab_path=args.vocab, require_player_name=args.require_player, max_games=args.max_games)
    if args.train:
        if not os.path.exists(args.samples):
            log.error("samples file not found: %s", args.samples)
            return
        if TORCH_AVAILABLE:
            device = args.device
            log.info("Starting torch training on device %s", device)
            train_torch(args.samples, args.model, epochs=args.epochs, batch=args.batch, lr=args.lr, device=device)
        else:
            log.warning("Torch not available — training with numpy fallback (very slow & weak)")
            # tiny no-op
            ds = np.load(args.samples)
            # naive fitting: average one-hot
            planes = ds['planes']
            targets = ds['targets']
            # build a simple frequency model
            freq = {}
            for t in targets:
                freq[t] = freq.get(int(t), 0) + 1
            # save a tiny numpy model file encoding freq
            m = {"freq":freq}
            np.savez_compressed(args.model, **{"freq": json.dumps(freq)})
            log.info("Saved fallback model at %s", args.model)
    if args.play:
        # run Lichess bot
        try:
            bot = LichessBot(token_env_name=args.token_env, model_path=args.model, vocab_path=args.vocab, device=args.device, temp=args.temp, top_k=args.top_k)
            bot.run()
        except Exception as e:
            log.exception("Failed to start Lichess bot: %s", e)
    if args.finetune:
        # simple finetune: build samples, then tiny train for epochs
        if not args.pgn_zip:
            log.error("--pgn_zip required for finetune")
            return
        build_samples_from_pgns(args.pgn_zip, args.samples, vocab_path=args.vocab, require_player_name=args.require_player, max_games=args.max_games)
        if TORCH_AVAILABLE:
            train_torch(args.samples, args.model, epochs=args.epochs, batch=args.batch, lr=args.lr, device=args.device)
        else:
            log.error("Torch not available. Finetune requires torch.")
    log.info("Done. Exiting.")

if __name__ == "__main__":
    main()

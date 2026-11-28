# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import argparse
import datetime
import heapq
import logging
import os
import random
from time import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    get_constant_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from rq.model import RQVAE, EmbDataset


def ensure_dir(dir_path):
    os.makedirs(dir_path, exist_ok=True)


def set_color(log, color, highlight=True):
    color_set = ["black", "red", "green", "yellow", "blue", "pink", "cyan", "white"]
    try:
        index = color_set.index(color)
    except:
        index = len(color_set) - 1
    prev_log = "\x1b["
    if highlight:
        prev_log += "1;3"
    else:
        prev_log += "0;3"
    prev_log += str(index) + "m"
    return prev_log + log + "\x1b[0m"


def get_local_time():
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M-%S")
    return cur


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


class Trainer(object):
    def __init__(self, args, model, data_num):
        self.args = args
        self.model = model
        self.logger = logging.getLogger()
        self.lr = args.lr
        self.learner = args.learner
        self.lr_scheduler_type = args.lr_scheduler_type
        self.weight_decay = args.weight_decay
        self.epochs = args.epochs
        self.warmup_steps = args.warmup_epochs * data_num
        self.max_steps = args.epochs * data_num
        self.save_limit = args.save_limit
        self.best_save_heap = []
        self.newest_save_queue = []
        self.eval_step = min(args.eval_step, self.epochs)
        self.device = args.device
        self.device = torch.device(self.device)
        self.ckpt_dir = args.ckpt_dir
        saved_model_dir = "{}".format(get_local_time())
        self.ckpt_dir = os.path.join(self.ckpt_dir, saved_model_dir)
        ensure_dir(self.ckpt_dir)
        self.best_loss = np.inf
        self.best_collision_rate = np.inf
        self.best_loss_ckpt = "best_loss_model.pth"
        self.best_collision_ckpt = "best_collision_model.pth"
        self.optimizer = self._build_optimizer()
        self.scheduler = self._get_scheduler()
        self.model = self.model.to(self.device)

    def _build_optimizer(self):
        params = self.model.parameters()
        learner = self.learner
        learning_rate = self.lr
        weight_decay = self.weight_decay
        if learner.lower() == "adam":
            optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "sgd":
            optimizer = optim.SGD(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "adagrad":
            optimizer = optim.Adagrad(
                params, lr=learning_rate, weight_decay=weight_decay
            )
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(self.device)
        elif learner.lower() == "rmsprop":
            optimizer = optim.RMSprop(
                params, lr=learning_rate, weight_decay=weight_decay
            )
        elif learner.lower() == "adamw":
            optimizer = optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
        else:
            self.logger.warning(
                "Received unrecognized optimizer, set default Adam optimizer"
            )
            optimizer = optim.Adam(params, lr=learning_rate)
        return optimizer

    def _get_scheduler(self):
        if self.lr_scheduler_type.lower() == "linear":
            lr_scheduler = get_linear_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=self.max_steps,
            )
        else:
            lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=self.optimizer, num_warmup_steps=self.warmup_steps
            )
        return lr_scheduler

    def _check_nan(self, loss):
        if torch.isnan(loss):
            raise ValueError("Training loss is nan")

    def _train_epoch(self, train_data, epoch_idx):
        self.model.train()
        total_loss = 0
        total_recon_loss = 0
        iter_data = tqdm(
            train_data,
            total=len(train_data),
            ncols=100,
            desc=set_color(f"Train {epoch_idx}", "pink"),
        )
        for batch_idx, data in enumerate(iter_data):
            data = data.to(self.device)
            self.optimizer.zero_grad()
            (out, rq_loss, indices) = self.model(data)
            (loss, loss_recon) = self.model.compute_loss(out, rq_loss, xs=data)
            self._check_nan(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            total_loss += loss.item()
            total_recon_loss += loss_recon.item()
        return (total_loss, total_recon_loss)

    @torch.no_grad()
    def _valid_epoch(self, valid_data):
        self.model.eval()
        iter_data = tqdm(
            valid_data,
            total=len(valid_data),
            ncols=100,
            desc=set_color("Evaluate   ", "pink"),
        )
        indices_set = set()
        num_sample = 0
        for batch_idx, data in enumerate(iter_data):
            num_sample += len(data)
            data = data.to(self.device)
            indices = self.model.get_indices(data)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            for index in indices:
                code = "-".join([str(int(_)) for _ in index])
                indices_set.add(code)
        collision_rate = (num_sample - len(list(indices_set))) / num_sample
        return collision_rate

    def _save_checkpoint(self, epoch, collision_rate=1, ckpt_file=None):
        ckpt_path = (
            os.path.join(self.ckpt_dir, ckpt_file)
            if ckpt_file
            else os.path.join(
                self.ckpt_dir,
                "epoch_%d_collision_%.4f_model.pth" % (epoch, collision_rate),
            )
        )
        state = {
            "args": self.args,
            "epoch": epoch,
            "best_loss": self.best_loss,
            "best_collision_rate": self.best_collision_rate,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(state, ckpt_path, pickle_protocol=4)
        self.logger.info(set_color("Saving current", "blue") + f": {ckpt_path}")
        return ckpt_path

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, loss, recon_loss):
        train_loss_output = (
            set_color("epoch %d training", "green")
            + " ["
            + set_color("time", "blue")
            + ": %.2fs, "
        ) % (epoch_idx, e_time - s_time)
        train_loss_output += set_color("train loss", "blue") + ": %.4f" % loss
        train_loss_output += ", "
        train_loss_output += (
            set_color("reconstruction loss", "blue") + ": %.4f" % recon_loss
        )
        return train_loss_output + "]"

    def fit(self, data):
        cur_eval_step = 0
        for epoch_idx in range(self.epochs):
            training_start_time = time()
            (train_loss, train_recon_loss) = self._train_epoch(data, epoch_idx)
            training_end_time = time()
            train_loss_output = self._generate_train_loss_output(
                epoch_idx,
                training_start_time,
                training_end_time,
                train_loss,
                train_recon_loss,
            )
            self.logger.info(train_loss_output)
            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()
                collision_rate = self._valid_epoch(data)
                if train_loss < self.best_loss:
                    self.best_loss = train_loss
                    self._save_checkpoint(
                        epoch=epoch_idx, ckpt_file=self.best_loss_ckpt
                    )
                if collision_rate < self.best_collision_rate:
                    self.best_collision_rate = collision_rate
                    cur_eval_step = 0
                    self._save_checkpoint(
                        epoch_idx,
                        collision_rate=collision_rate,
                        ckpt_file=self.best_collision_ckpt,
                    )
                else:
                    cur_eval_step += 1
                valid_end_time = time()
                valid_score_output = (
                    set_color("epoch %d evaluating", "green")
                    + " ["
                    + set_color("time", "blue")
                    + ": %.2fs, "
                    + set_color("collision_rate", "blue")
                    + ": %f]"
                ) % (epoch_idx, valid_end_time - valid_start_time, collision_rate)
                self.logger.info(valid_score_output)
                ckpt_path = self._save_checkpoint(
                    epoch_idx, collision_rate=collision_rate
                )
                now_save = (-collision_rate, ckpt_path)
                if len(self.newest_save_queue) < self.save_limit:
                    self.newest_save_queue.append(now_save)
                    heapq.heappush(self.best_save_heap, now_save)
                else:
                    old_save = self.newest_save_queue.pop(0)
                    self.newest_save_queue.append(now_save)
                    if collision_rate < -self.best_save_heap[0][0]:
                        bad_save = heapq.heappop(self.best_save_heap)
                        heapq.heappush(self.best_save_heap, now_save)
                        if bad_save not in self.newest_save_queue:
                            delete_file(bad_save[1])
                    if old_save not in self.best_save_heap:
                        delete_file(old_save[1])
        return (self.best_loss, self.best_collision_rate)


def train_baseline(argv=None):
    parser = argparse.ArgumentParser(description="Index")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--epochs", type=int, default=5000, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="batch size")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--eval_step", type=int, default=50, help="eval step")
    parser.add_argument("--learner", type=str, default="AdamW", help="optimizer")
    parser.add_argument(
        "--lr_scheduler_type", type=str, default="constant", help="scheduler"
    )
    parser.add_argument("--warmup_epochs", type=int, default=50, help="warmup epochs")
    parser.add_argument(
        "--data_path",
        type=str,
        default="artifacts/index/items.npy",
        help="Input data path.",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="l2 regularization weight"
    )
    parser.add_argument("--dropout_prob", type=float, default=0.0, help="dropout ratio")
    def _str2bool(value: str | bool) -> bool:
        if isinstance(value, bool):
            return value
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "t"}:
            return True
        if lowered in {"false", "0", "no", "n", "f"}:
            return False
        raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")

    parser.add_argument("--bn", type=_str2bool, default=False, help="use bn or not")
    parser.add_argument("--loss_type", type=str, default="mse", help="loss_type")
    parser.add_argument(
        "--kmeans_init", type=_str2bool, default=True, help="use kmeans_init or not"
    )
    parser.add_argument(
        "--kmeans_iters", type=int, default=100, help="max kmeans iters"
    )
    parser.add_argument(
        "--sk_epsilons",
        type=float,
        nargs="+",
        default=[0.0, 0.0, 0.0],
        help="sinkhorn epsilons",
    )
    parser.add_argument("--sk_iters", type=int, default=50, help="max sinkhorn iters")
    parser.add_argument("--device", type=str, default="cuda:0", help="gpu or cpu")
    parser.add_argument(
        "--num_emb_list",
        type=int,
        nargs="+",
        default=[256, 256, 256],
        help="emb num of every vq",
    )
    parser.add_argument(
        "--e_dim", type=int, default=32, help="vq codebook embedding size"
    )
    parser.add_argument(
        "--quant_loss_weight", type=float, default=1.0, help="vq quantion loss weight"
    )
    parser.add_argument(
        "--beta", type=float, default=0.25, help="Beta for commitment loss"
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[2048, 1024, 512, 256, 128, 64],
        help="hidden sizes of every layer",
    )
    parser.add_argument("--save_limit", type=int, default=5)
    parser.add_argument(
        "--ckpt_dir", type=str, default="", help="output directory for model"
    )
    args = parser.parse_args(argv)
    seed = 2024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("=================================================")
    print(args)
    print("=================================================")
    logging.basicConfig(level=logging.DEBUG)
    data = EmbDataset(args.data_path)
    model = RQVAE(
        in_dim=data.dim,
        num_emb_list=args.num_emb_list,
        e_dim=args.e_dim,
        layers=args.layers,
        dropout_prob=args.dropout_prob,
        bn=args.bn,
        loss_type=args.loss_type,
        quant_loss_weight=args.quant_loss_weight,
        beta=args.beta,
        kmeans_init=args.kmeans_init,
        kmeans_iters=args.kmeans_iters,
        sk_epsilons=args.sk_epsilons,
        sk_iters=args.sk_iters,
    )
    print(model)
    data_loader = DataLoader(
        data,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
    )
    trainer = Trainer(args, model, len(data_loader))
    (best_loss, best_collision_rate) = trainer.fit(data_loader)
    print("Best Loss", best_loss)
    print("Best Collision Rate", best_collision_rate)


class ResidualEncoderWrapper(nn.Module):
    def __init__(self, original_encoder):
        super().__init__()
        self.mlp = original_encoder

    def forward(self, x):
        return x + self.mlp(x)


def apply_rqkmeans_plus_strategy(model, codebook_path, device):
    logging.info(
        ">>> [RQ-Kmeans+] Strategy: Applying Residual Connection & Warm-start..."
    )
    if hasattr(model, "encoder"):
        model.encoder = ResidualEncoderWrapper(model.encoder)
        model.encoder.to(device)
        logging.info(
            "    [Structure] Encoder wrapped with Residual Connection (Z = X + MLP(X))"
        )
    else:
        logging.error("    [Error] Could not find 'encoder' in model.")
        return model
    logging.info("    [Init] Applying Zero-Initialization to Encoder's last layer...")
    last_linear = None
    raw_mlp = model.encoder.mlp
    if hasattr(raw_mlp, "mlp_layers"):
        modules = list(raw_mlp.mlp_layers.modules())
    else:
        modules = list(raw_mlp.modules())
    for m in reversed(modules):
        if isinstance(m, nn.Linear):
            last_linear = m
            break
    if last_linear:
        with torch.no_grad():
            last_linear.weight.fill_(0.0)
            if last_linear.bias is not None:
                last_linear.bias.fill_(0.0)
        logging.info(f"    [Init] Zero-init applied to Linear layer: {last_linear}")
    else:
        logging.warning("    [Warning] Could not find last Linear layer to zero-init.")
    if not os.path.exists(codebook_path):
        raise FileNotFoundError(f"{codebook_path} not found")
    logging.info(f"    [Weights] Loading codebooks from {codebook_path}")
    npz_data = np.load(codebook_path)
    target_layers = None
    if hasattr(model, "rq") and hasattr(model.rq, "vq_layers"):
        target_layers = model.rq.vq_layers
    if target_layers:
        success_count = 0
        for i, layer in enumerate(target_layers):
            emb_layer = layer.embedding if hasattr(layer, "embedding") else layer
            key = f"codebook_{i}"
            if key in npz_data:
                centroids = npz_data[key]
                with torch.no_grad():
                    emb_layer.weight.data.copy_(torch.from_numpy(centroids).to(device))
                success_count += 1
                logging.info(f"      -> Loaded Codebook Level {i}")
        if success_count == 0:
            logging.warning("      -> No codebooks loaded! Check .npz keys.")
    else:
        logging.error("    [Error] Could not locate VQ layers.")
    return model


def train_hierarchical(argv=None):
    parser = argparse.ArgumentParser(description="RQ-KMeans+ Implementation")
    parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--epochs", type=int, default=5000, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="batch size")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--data_path", type=str, default="artifacts/index/items.npy")
    parser.add_argument(
        "--pretrained_codebook_path",
        type=str,
        required=True,
        help="Path to RQ-KMeans npz file",
    )
    parser.add_argument("--num_emb_list", type=int, nargs="+", default=[256, 256, 256])
    parser.add_argument(
        "--e_dim", type=int, default=2560, help="Must match input dim for RQ-KMeans+"
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[2048, 1024, 512, 256, 128, 64],
        help="Hidden layers. Note: Last layer will be ignored/adjusted conceptually",
    )
    parser.add_argument("--quant_loss_weight", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--eval_step", type=int, default=50)
    parser.add_argument("--save_limit", type=int, default=5)
    parser.add_argument("--ckpt_dir", type=str, default="")
    parser.add_argument("--learner", type=str, default="AdamW")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr_scheduler_type", type=str, default="constant")
    parser.add_argument("--warmup_epochs", type=int, default=50)
    parser.add_argument("--dropout_prob", type=float, default=0.0)
    def _str2bool(value: str | bool) -> bool:
        if isinstance(value, bool):
            return value
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "t"}:
            return True
        if lowered in {"false", "0", "no", "n", "f"}:
            return False
        raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")

    parser.add_argument("--bn", type=_str2bool, default=False)
    parser.add_argument("--loss_type", type=str, default="mse")
    parser.add_argument("--sk_epsilons", type=float, nargs="+", default=[0.0, 0.0, 0.0])
    parser.add_argument("--sk_iters", type=int, default=50)
    parser.add_argument("--kmeans_init", type=_str2bool, default=False)
    parser.add_argument("--kmeans_iters", type=int, default=100)
    args = parser.parse_args(argv)
    seed = 2024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    print("=================================================")
    print("   RQ-KMeans+: Residual Initialization & Training")
    print("=================================================")
    data = EmbDataset(args.data_path)
    if args.e_dim != data.dim:
        logging.error(
            f"CRITICAL: For RQ-KMeans+ residual connection, 'e_dim' ({args.e_dim}) MUST equal input dimension ({data.dim})."
        )
        logging.error("Please set --e_dim 2560 (or your data dim).")
        exit(1)
    model = RQVAE(
        in_dim=data.dim,
        num_emb_list=args.num_emb_list,
        e_dim=args.e_dim,
        layers=args.layers,
        dropout_prob=args.dropout_prob,
        bn=args.bn,
        loss_type=args.loss_type,
        quant_loss_weight=args.quant_loss_weight,
        beta=args.beta,
        kmeans_init=False,
        kmeans_iters=args.kmeans_iters,
        sk_epsilons=args.sk_epsilons,
        sk_iters=args.sk_iters,
    )
    model = model.to(args.device)
    model = apply_rqkmeans_plus_strategy(
        model, args.pretrained_codebook_path, args.device
    )
    print(model)
    data_loader = DataLoader(
        data,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
    )
    logging.info("Starting RQ-KMeans+ Training...")
    trainer = Trainer(args, model, len(data_loader))
    (best_loss, best_collision_rate) = trainer.fit(data_loader)
    print(
        f"RQ-KMeans+ Final Result -> Loss: {best_loss}, Collision Rate: {best_collision_rate}"
    )


def balanced_kmeans_level_constrained(
    X, K, max_iter=100, tol=1e-07, random_state=None, verbose=False
):
    from k_means_constrained import KMeansConstrained

    start_time = time()
    (n, d) = X.shape
    X = X.astype(np.float32, copy=False)
    min_size = max(1, n // K - 1)
    max_size = n // K + 1
    if verbose:
        print(f"    Starting constrained K-means with K={K}, n={n}, d={d}")
        print(f"    Cluster size constraints: [{min_size}, {max_size}]")
    kmeans = KMeansConstrained(
        n_clusters=K,
        size_min=min_size,
        size_max=max_size,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        n_init=3,
        verbose=verbose,
        n_jobs=16,
    )
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_
    print(
        f"[Time] balanced_kmeans_level_constrained (K={K}): {time() - start_time:.2f}s"
    )
    if verbose:
        (unique, counts) = np.unique(labels, return_counts=True)
        print(
            f"    Cluster sizes: min={counts.min()}, max={counts.max()}, mean={counts.mean():.1f}"
        )
    return (labels, centroids)


def residual_kmeans_constrained(
    X, K, L, max_iter=300, tol=0.0001, random_state=None, verbose=False
):
    total_start = time()
    (n, d) = X.shape
    Ks = [K] * L if isinstance(K, int) else list(K)
    assert len(Ks) == L
    X = X.astype(np.float32, copy=False)
    R = X.copy()
    codes_all = np.empty((L, n), dtype=np.int32)
    codebooks = []
    for l in range(L):
        level_start = time()
        k_l = Ks[l]
        if verbose:
            mse_before = np.mean(R**2)
            print(f"\n=== Level {l + 1}/{L} | K={k_l} ===")
            print(f"  Residual MSE before clustering: {mse_before:.6f}")
        seed_l = (
            None
            if random_state is None
            else int(np.random.RandomState(random_state + l).randint(0, 2**31 - 1))
        )
        (codes_l, C_l) = balanced_kmeans_level_constrained(
            R, k_l, max_iter=max_iter, tol=tol, random_state=seed_l, verbose=verbose
        )
        codes_all[l] = codes_l
        codebooks.append(C_l)
        R -= C_l[codes_l]
        print(f"[Time] Level {l + 1}: {time() - level_start:.2f}s")
        if verbose:
            mse_after = np.mean(R**2)
            print(f"  Residual MSE after Level {l + 1}: {mse_after:.6f}")
    recon = X - R
    print(f"[Time] residual_kmeans_constrained total: {time() - total_start:.2f}s")
    if verbose:
        total_mse = np.mean((X - recon) ** 2)
        print(f"\nFinal reconstruction MSE: {total_mse:.6f}")
    return (codes_all, codebooks, recon)

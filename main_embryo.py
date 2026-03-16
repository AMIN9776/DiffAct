"""
Phase 1 embryo action segmentation: time-only conditioning, no visual features.
Train and evaluate diffusion on valid frames only (after starting, before ending).
"""
import os
import json
import argparse
import csv
import math
import torch
import torch.nn as nn
import numpy as np
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, LambdaLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from embryo_dataset import (
    get_embryo_data_dict,
    load_embryo_splits,
    EmbryoTimeDataset,
    collate_embryo,
    EMBRYO_CLASS_NAMES,
    NUM_EMBRYO_CLASSES,
)
from model import ASDiffusionModelTimeOnly
from utils import set_random_seed, func_eval_embryo


def load_embryo_config(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    if "result_dir" not in cfg:
        cfg["result_dir"] = "result_embryo"
    if "log_train_results" not in cfg:
        cfg["log_train_results"] = True
    if "set_sampling_seed" not in cfg:
        cfg["set_sampling_seed"] = True
    # Optional: enable multi-scale sinusoidal time features in EmbryoTimeDataset.
    if "use_sinusoidal_time" not in cfg:
        cfg["use_sinusoidal_time"] = False
    return cfg


class TrainerEmbryo:
    def __init__(self, time_encoder_params, decoder_params, diffusion_params,
                 num_classes, set_sampling_seed, device):
        self.device = device
        self.num_classes = num_classes
        self.set_sampling_seed = set_sampling_seed
        self.model = ASDiffusionModelTimeOnly(
            time_encoder_params, decoder_params, diffusion_params,
            num_classes, device
        )
        print("Model size:", sum(p.numel() for p in self.model.parameters()))

    def train(self, train_dataset, val_dataset, loss_weights,
              num_epochs, batch_size, learning_rate, weight_decay,
              result_dir, log_freq, log_train_results=True, scheduler_cfg=None):

        self.model.to(self.device)

        # Per-group learning rates: allow time encoder to adapt faster than decoder.
        base_lr = learning_rate
        time_encoder_lr = scheduler_cfg.get("time_encoder_lr", base_lr) if scheduler_cfg else base_lr
        decoder_lr = scheduler_cfg.get("decoder_lr", base_lr * 0.5) if scheduler_cfg else base_lr

        optimizer = optim.Adam(
            [
                {"params": self.model.time_encoder.parameters(), "lr": time_encoder_lr},
                {"params": self.model.decoder.parameters(), "lr": decoder_lr},
            ],
            weight_decay=weight_decay,
        )

        scheduler = None
        if scheduler_cfg:
            sched_type = scheduler_cfg.get("type")
            if sched_type == "ReduceLROnPlateau":
                scheduler = ReduceLROnPlateau(
                    optimizer,
                    mode=scheduler_cfg.get("mode", "max"),
                    factor=scheduler_cfg.get("factor", 0.5),
                    patience=scheduler_cfg.get("patience", 15),
                    min_lr=scheduler_cfg.get("min_lr", 1e-6),
                )
            elif sched_type == "WarmupCosine":
                warmup_epochs = int(scheduler_cfg.get("warmup_epochs", max(1, num_epochs // 10)))
                min_lr_ratio = float(scheduler_cfg.get("min_lr_ratio", 0.05))

                def lr_lambda(epoch):
                    if epoch < warmup_epochs:
                        return epoch / max(warmup_epochs, 1)
                    progress = (epoch - warmup_epochs) / max(num_epochs - warmup_epochs, 1)
                    cosine = 0.5 * (1 + math.cos(math.pi * progress))
                    return min_lr_ratio + (1 - min_lr_ratio) * cosine

                scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
        mse_criterion = nn.MSELoss(reduction="none")
        bce_criterion = nn.BCELoss(reduction="none")

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=1, shuffle=True, num_workers=0,
            collate_fn=collate_embryo
        )

        restore_epoch = -1
        step = 1
        if result_dir and os.path.exists(result_dir):
            latest = os.path.join(result_dir, "latest.pt")
            if os.path.isfile(latest) and os.path.getsize(latest) > 0:
                ckpt = torch.load(latest, map_location=self.device)
                self.model.load_state_dict(ckpt["model"])
                optimizer.load_state_dict(ckpt["optimizer"])
                restore_epoch = ckpt["epoch"]
                step = ckpt["step"]
                if scheduler is not None and "scheduler" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler"])

        if result_dir:
            os.makedirs(result_dir, exist_ok=True)
            logger = SummaryWriter(result_dir)

        best_val_acc = -1.0

        for epoch in range(restore_epoch + 1, num_epochs):
            self.model.train()
            epoch_loss = 0.0
            for batch in train_loader:
                time_feats, labels, boundaries, valid_masks, lengths, patient_ids = batch
                time_feats = time_feats.to(self.device)
                labels = labels.to(self.device)
                boundaries = boundaries.to(self.device)
                valid_masks = valid_masks.to(self.device)

                event_gt = torch.nn.functional.one_hot(
                    labels.clamp(min=0), num_classes=self.num_classes
                ).float().permute(0, 2, 1)
                # Zero out padded positions (label -100)
                event_gt = event_gt * (labels != -100).float().unsqueeze(1)

                loss_dict = self.model.get_training_loss(
                    time_feats, event_gt, boundaries, valid_masks,
                    decoder_ce_criterion=ce_criterion,
                    decoder_mse_criterion=mse_criterion,
                    decoder_boundary_criterion=bce_criterion,
                )

                total_loss = sum(loss_weights[k] * v for k, v in loss_dict.items())
                if result_dir:
                    for k, v in loss_dict.items():
                        logger.add_scalar(f"Train-{k}", (loss_weights[k] * v).item(), step)
                    logger.add_scalar("Train-Total", total_loss.item(), step)

                total_loss = total_loss / batch_size
                optimizer.zero_grad()
                total_loss.backward()
                epoch_loss += total_loss.item()

                if step % batch_size == 0:
                    optimizer.step()
                step += 1

            epoch_loss /= max(len(train_dataset), 1)
            print(f"Epoch {epoch} - Loss {epoch_loss:.4f}")

            if result_dir:
                state = {
                    "model": self.model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "step": step,
                }
                if scheduler is not None:
                    state["scheduler"] = scheduler.state_dict()
                torch.save(state, os.path.join(result_dir, "latest.pt"))

            # Step scheduler once per epoch
            if scheduler is not None and not isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step()

            if epoch % log_freq == 0:
                if result_dir:
                    torch.save(self.model.state_dict(), os.path.join(result_dir, f"epoch-{epoch}.model"))

                val_results = self.evaluate(val_dataset, result_dir=result_dir)
                for k, v in val_results.items():
                    print(f"Epoch {epoch} - Val-{k} {v:.2f}")
                if result_dir:
                    for k, v in val_results.items():
                        logger.add_scalar(f"Val-{k}", v, epoch)
                    np.save(os.path.join(result_dir, f"val_results_epoch{epoch}.npy"), val_results)
                    # Save best checkpoint by Val-Acc (so you can use it after overfitting)
                if val_results["Acc"] > best_val_acc:
                        best_val_acc = val_results["Acc"]
                        torch.save(self.model.state_dict(), os.path.join(result_dir, "best.model"))
                        state = {
                            "model": self.model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch,
                            "step": step,
                            "best_val_acc": best_val_acc,
                        }
                        if scheduler is not None:
                            state["scheduler"] = scheduler.state_dict()
                        torch.save(state, os.path.join(result_dir, "best.pt"))
                        print(f"Epoch {epoch} - New best Val-Acc {best_val_acc:.2f} (saved best.pt / best.model)")
                if scheduler is not None and isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_results["Acc"])
                    if result_dir:
                        current_lr = optimizer.param_groups[0]["lr"]
                        logger.add_scalar("LR", current_lr, epoch)
                        print(f"Epoch {epoch} - LR {current_lr:.2e}")

                if log_train_results:
                    train_results = self.evaluate(train_dataset, result_dir=None)
                    for k, v in train_results.items():
                        print(f"Epoch {epoch} - Train-{k} {v:.2f}")
                    if result_dir:
                        for k, v in train_results.items():
                            logger.add_scalar(f"Train-{k}", v, epoch)

        if result_dir:
            logger.close()

    def evaluate(self, dataset, result_dir=None):
        self.model.eval()
        self.model.to(self.device)
        results = []
        for idx in tqdm(range(len(dataset)), desc="Eval"):
            sample = dataset[idx]
            time_feat = sample["time_feat"].unsqueeze(0).to(self.device)
            T = sample["length"]
            seed = idx if self.set_sampling_seed else None
            with torch.no_grad():
                out = self.model.ddim_sample(time_feat, seed=seed)
            out = out[0].cpu().numpy()
            pred = np.argmax(out, axis=0)[:T]
            label = sample["label"].numpy()[:T]
            valid = sample["valid_mask"].numpy()[:T]
            time_hours = sample["time_hours"].numpy()[:T] if sample["time_hours"].numel() > 0 else np.arange(T, dtype=np.float64)
            results.append({"pred": pred, "label": label, "valid_mask": valid})

            if result_dir:
                pred_dir = os.path.join(result_dir, "prediction")
                os.makedirs(pred_dir, exist_ok=True)
                pred_names = [EMBRYO_CLASS_NAMES[i] for i in pred]
                gt_names = [EMBRYO_CLASS_NAMES[i] for i in label]
                with open(os.path.join(pred_dir, f"{sample['patient_id']}.txt"), "w") as f:
                    f.write("### Frame level recognition: ###\n")
                    f.write(" ".join(pred_names))
                csv_path = os.path.join(pred_dir, f"{sample['patient_id']}.csv")
                with open(csv_path, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["frame_number", "time_hours", "gt", "pred"])
                    for i in range(T):
                        w.writerow([i + 1, float(time_hours[i]) if i < len(time_hours) else "", gt_names[i], pred_names[i]])

        acc, edit, f1s, macro_f1 = func_eval_embryo(results, EMBRYO_CLASS_NAMES)
        return {"Acc": acc, "Edit": edit, "F1@10": f1s[0], "F1@25": f1s[1], "F1@50": f1s[2], "MacroF1": macro_f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/embryo_time_only.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--eval_only", action="store_true", help="Load checkpoint and run evaluation only (no training)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint for --eval_only (default: result_dir/best.model, then result_dir/latest.pt)")
    args = parser.parse_args()

    cfg = load_embryo_config(args.config)
    if args.device >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = cfg["root_data_dir"]
    monotone_dir = os.path.join(root, cfg["monotone_dir"])
    splits_dir = os.path.join(root, cfg["splits_dir"])

    train_patients, val_patients = load_embryo_splits(splits_dir)
    train_data = get_embryo_data_dict(monotone_dir, train_patients)
    val_data = get_embryo_data_dict(monotone_dir, val_patients)
    print(f"Train patients: {len(train_data)}, Val patients: {len(val_data)}")

    use_position = True
    use_sinusoidal = cfg.get("use_sinusoidal_time", False)

    train_dataset = EmbryoTimeDataset(
        train_data,
        NUM_EMBRYO_CLASSES,
        mode="train",
        use_position=use_position,
        use_sinusoidal=use_sinusoidal,
    )
    val_dataset = EmbryoTimeDataset(
        val_data,
        NUM_EMBRYO_CLASSES,
        mode="test",
        use_position=use_position,
        use_sinusoidal=use_sinusoidal,
    )

    # Ensure time_encoder input_dim matches constructed time_feat channels.
    if use_sinusoidal:
        periods = [10.0, 20.0, 40.0, 80.0, 160.0]
        fourier_dim = 2 * len(periods)
        time_feat_dim = fourier_dim + (1 if use_position else 0) + 1  # +pos, +time_raw_scaled
    else:
        time_feat_dim = (2 if use_position else 1) + 1  # time_norm, [pos], time_raw_scaled
    cfg["time_encoder_params"]["input_dim"] = time_feat_dim

    trainer = TrainerEmbryo(
        cfg["time_encoder_params"],
        cfg["decoder_params"],
        cfg["diffusion_params"],
        NUM_EMBRYO_CLASSES,
        cfg["set_sampling_seed"],
        device,
    )

    result_dir = os.path.join(cfg["result_dir"], cfg["naming"])
    os.makedirs(result_dir, exist_ok=True)

    if args.eval_only:
        ckpt_path = args.checkpoint
        if ckpt_path is None:
            best_path = os.path.join(result_dir, "best.model")
            latest_path = os.path.join(result_dir, "latest.pt")
            if os.path.isfile(best_path):
                ckpt_path = best_path
            elif os.path.isfile(latest_path):
                ckpt_path = latest_path
                print("best.model not found, using latest.pt")
            else:
                print(f"Not found: {best_path} or {latest_path}. Train first or pass --checkpoint path/to/epoch-N.model")
                return
        if not os.path.isfile(ckpt_path):
            print(f"Not found: {ckpt_path}")
            return
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "model" in state:
            trainer.model.load_state_dict(state["model"])
        else:
            trainer.model.load_state_dict(state)
        print(f"Loaded {ckpt_path}. Evaluating on validation set...")
        val_results = trainer.evaluate(val_dataset, result_dir=result_dir)
        for k, v in val_results.items():
            print(f"Val-{k} {v:.2f}")
        print("Predictions saved to", os.path.join(result_dir, "prediction"))
        return

    trainer.train(
        train_dataset, val_dataset,
        loss_weights=cfg["loss_weights"],
        num_epochs=cfg["num_epochs"],
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        result_dir=result_dir,
        log_freq=cfg["log_freq"],
        log_train_results=cfg.get("log_train_results", True),
        scheduler_cfg=cfg.get("scheduler"),
    )


if __name__ == "__main__":
    main()

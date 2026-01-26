from dataclasses import dataclass
from functools import partial
from pathlib import Path
import logging
import os
import numpy as np
import math

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from transformers import HfArgumentParser

from ARPFlow.models import UNetModel, DiTModel
from ARPFlow.sampler import PathSampler, GrowSimulatePathSampler, precompute_distance_maps, normalize_keep_grad
from ARPFlow.solver import ModelWrapper, ODESolver, ODEGrowSolver
from ARPFlow.utils import model_size_summary, set_seed

from config import args
from Loss import flow_combined_loss
import data_set

# Logging Configuration
log_path = os.path.abspath('ARPFlow.log')
log_dir = os.path.dirname(log_path)
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

logger = logging.getLogger()
logger.setLevel(logging.INFO)

if not any(isinstance(handler, logging.FileHandler) for handler in logger.handlers):
    file_handler = logging.FileHandler(log_path, mode='a')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

class early_stop():
    def __init__(self, patience, verbose, delta):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if math.isnan(score):
            return
        
        torch.save(model.state_dict(), os.path.join(path, 'ARPFlow_latest.pth'))
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(model.state_dict(), os.path.join(path, 'ARPFlow.pth'))
        self.val_loss_min = val_loss

@dataclass
class ScriptArguments:
    do_train: bool = True
    do_sample: bool = False
    dataset: str = "mnist"
    batch_size: int = 128
    n_epochs: int = 200
    learning_rate: float = 1e-3
    sigma_min: float = 0.0
    seed: int = 42
    pad = (32, 32, 32, 32, 0, 0)
    save_dir: str = "checkpoints"
    horizontal_flip: bool = False
    device: str = args.device
    patience: float = args.patience
    delta: float = args.delta
    save_model: str = args.save_model

def train(args: ScriptArguments):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    set_seed(args.seed)

    train_loader = data_set.train_loader
    valid_loader = data_set.valid_loader
    
    # Model configuration
    num_classes = 1
    input_shape = [192, 256, 256] 
    flow = UNetModel(
        input_shape,
        num_channels=192,
        num_res_blocks=2,
        num_classes=num_classes,
        class_cond=True,
    ).to(device)
    
    optimizer = torch.optim.AdamW(flow.parameters(), lr=args.learning_rate)
    scaler = GradScaler(enabled=device.type == "cuda")
    model_size_summary(flow)
    
    early_stopping = early_stop(patience=args.patience, verbose=True, delta=args.delta)
    
    sample_steps = 10
    step_size = 1 / (sample_steps - 1)
    time_steps = torch.linspace(0, 1, sample_steps).to(device)
    path_sampler = GrowSimulatePathSampler(scale_factor=sample_steps - 1)

    train_epochs_loss, valid_epochs_loss = [], []
    train_loss_history, valid_loss_history = [], []

    for epoch in range(args.n_epochs):
        # Training Phase
        flow.train()
        train_epoch_loss = []
        
        tbar = tqdm(enumerate(train_loader, 0), total=len(train_loader), desc=f"Epoch {epoch} Training")
        for idx, (x_0, x_1, y) in tbar:
            x_0 = F.pad(x_0, args.pad, mode='constant', value=0).to(device)
            x_1 = F.pad(x_1, args.pad, mode='constant', value=0).to(device)
            y = torch.zeros(x_0.shape[0], device=device).long()
            
            x_0, x_1 = (x_0 >= 0.5).float(), (x_1 >= 0.5).float()
            dist_pos, dist_neg = precompute_distance_maps(x_0, x_1)
            
            t = torch.rand(x_1.size(0), device=device, dtype=x_1.dtype)
            x_t, dx_t = path_sampler.sample(x_0, x_1, dist_pos, dist_neg, t)
            
            flow.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                vf_t = flow(t=t, x=x_t, y=y)
                loss = flow_combined_loss(vf_t, dx_t, x_t)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_epoch_loss.append(loss.item())
            train_loss_history.append(loss.item())
            tbar.set_description(f"Epoch {epoch+1} Loss: {np.mean(train_epoch_loss):.4f}")

        avg_train_loss = np.mean(train_epoch_loss)
        logging.info(f"Epoch {epoch}/{args.n_epochs}, Training Loss: {avg_train_loss}")
        train_epochs_loss.append(avg_train_loss)

        # Validation Phase
        flow.eval()
        class WrappedModel(ModelWrapper):
            def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
                return self.model(x=x, t=t, **extras)

        solver = ODEGrowSolver(WrappedModel(flow))
        valid_epoch_loss = []

        with torch.no_grad():
            vbar = tqdm(enumerate(valid_loader, 0), total=len(valid_loader), desc=f"Epoch {epoch} Validation")
            for idx, (x_0, x_1, y) in vbar:
                x_0 = F.pad(x_0, args.pad, mode='constant', value=0).to(device)
                x_1 = F.pad(x_1, args.pad, mode='constant', value=0).to(device)
                y = torch.zeros(x_0.shape[0], device=device).long()
                x_0 = (x_0 >= 0.5).float()

                sol = solver.sample(
                    x_init=x_0,
                    step_size=step_size,
                    method="midpoint",
                    time_grid=time_steps,
                    return_intermediates=True,
                    y=y,
                )
                
                prediction = (sol[-1] >= 0.5).float()
                # Loss calculated on original spatial dimensions
                loss = F.mse_loss(prediction[:, :, 32:224, 32:224], x_1[:, :, 32:224, 32:224])
                
                valid_epoch_loss.append(loss.item())
                valid_loss_history.append(loss.item())
                vbar.set_description(f"Valid Loss: {np.mean(valid_epoch_loss):.4f}")

        avg_valid_loss = np.mean(valid_epoch_loss)
        valid_epochs_loss.append(avg_valid_loss)
        logging.info(f"Epoch {epoch}/{args.n_epochs}, Validation Loss: {avg_valid_loss}")

        early_stopping(avg_valid_loss, model=flow, path=args.save_dir)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    # Save results
    os.makedirs('./loss', exist_ok=True)
    np.save('./loss/train_loss_unet.npy', np.array(train_loss_history))
    np.save('./loss/valid_loss_unet.npy', np.array(valid_loss_history))
    np.save('./loss/train_epochs_loss_unet.npy', np.array(train_epochs_loss))
    np.save('./loss/valid_epochs_loss_unet.npy', np.array(valid_epochs_loss))

    # Plotting
    plt.figure(figsize=(12, 4))
    plt.subplot(121)
    plt.plot(train_loss_history[1:])
    plt.title("Step-wise Training Loss")
    plt.subplot(122)
    plt.plot(train_epochs_loss, '-o', label="Train")
    plt.plot(valid_epochs_loss, '-o', label="Valid")
    plt.title("Epoch-wise Loss")
    plt.legend()
    plt.savefig('./Loss.png')
    plt.show()

if __name__ == "__main__":
    parser = HfArgumentParser(ScriptArguments)
    script_args, *_ = parser.parse_args_into_dataclasses()

    if script_args.do_train:
        train(script_args)
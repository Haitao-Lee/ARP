# coding = utf-8
import argparse
import os
import torch
import torch.nn as nn
import Loss

dir_path = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/')

parser = argparse.ArgumentParser(description="Training configuration")

# Model saving
parser.add_argument('--save_model', default='./checkpoints', help='Directory to save the model checkpoints')

# Training settings
parser.add_argument('--epochs', default=200, help='Number of training epochs')
parser.add_argument('--patience', default=100, help='Early stopping patience')
parser.add_argument('--delta', default=1e-10, help='Minimum change to qualify as improvement')
parser.add_argument('--train_loss', default=Loss.CombinedLoss(), help='Loss function for training')
parser.add_argument('--valid_loss', default=nn.MSELoss(), help='Loss function for validation')
parser.add_argument('--lr', default=2e-5, help='Learning rate')
parser.add_argument('--loss_eps', default=30, help='Epsilon for loss calculation')

# Data directories
parser.add_argument('--train_img_dir', default=f'{dir_path}/dataset/train/img', help='Directory for training images')
parser.add_argument('--train_label_dir', default=f'{dir_path}/dataset/train/label', help='Directory for training labels')
parser.add_argument('--val_img_dir', default=f'{dir_path}/dataset/val/img', help='Directory for validation images')
parser.add_argument('--val_label_dir', default=f'{dir_path}/dataset/val/label', help='Directory for validation labels')
parser.add_argument('--test_img_dir', default=f'{dir_path}/dataset/val/img', help='Directory for test images')
parser.add_argument('--test_label_dir', default=f'{dir_path}/dataset/val/label', help='Directory for test labels')
parser.add_argument('--output', default=f'{dir_path}/exp0506', help='Directory for prediction results')

# Hardware setting
parser.add_argument(
    '--device',
    default=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
    help='Device to use for training (cuda or cpu)'
)

args = parser.parse_args()

print("\n--- Configuration Parameters ---")
for arg, value in vars(args).items():
    print(f"{arg}: {value}")
print("---------------------------------")
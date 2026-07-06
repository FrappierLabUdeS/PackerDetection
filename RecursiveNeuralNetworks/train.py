import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

import numpy as np
from colorama import Fore, Style, init
import time
import argparse
import copy

from sequence_dataset import *
from collate import collate_fn
from model import *
from packer_dataset import create_function_dataset, DATASET_CONFIGURATIONS
from model_handler import ModelHandler


def make_data_loaders(training_set, val_set, batch_size):
    """
    Create DataLoaders for the training and validation datasets.

    Args:
        training_set (torch.utils.data.Dataset): The training dataset.
        val_set (torch.utils.data.Dataset): The validation dataset.
        batch_size (int): Number of samples per batch.

    Returns:
        tuple: (train_loader, val_loader)
            train_loader (torch.utils.data.DataLoader): DataLoader for the
                training set (shuffled).
            val_loader (torch.utils.data.DataLoader): DataLoader for the
                validation set (not shuffled).
    """
    train_dataset = SequenceDataset(training_set)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_dataset = SequenceDataset(val_set)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader

def train_model(device, model, train_loader, val_loader, class_weights, num_epochs, learning_rate, patience, lr_patience):
    """
    Train the model with validation, learning rate scheduling, and early stopping.

    Runs the training loop for up to num_epochs epochs, evaluating on the
    validation set after each epoch. Uses class weights to handle class
    imbalance in the loss function, a learning rate scheduler to reduce the
    learning rate when validation performance plateaus, and early stopping
    to halt training if validation loss fails to improve for a set number
    of epochs. Restores the best-performing model weights before returning.

    Args:
        device (torch.device): Device to run training on (CPU or GPU).
        model (torch.nn.Module): The model to train.
        train_loader (torch.utils.data.DataLoader): DataLoader for the training set.
        val_loader (torch.utils.data.DataLoader): DataLoader for the validation set.
        class_weights (torch.Tensor): Per-class weights used to handle class
            imbalance in the loss function.
        num_epochs (int): Maximum number of training epochs.
        learning_rate (float): Initial learning rate for the optimizer.
        patience (int): Number of epochs to wait for validation improvement
            before triggering early stopping.
        lr_patience (int): Number of epochs to wait for validation improvement
            before reducing the learning rate via the scheduler.

    Returns:
        tuple: (model, history)
            model (torch.nn.Module): The trained model with best validation
                weights loaded.
            history (dict): Dictionary containing per-epoch training and
                validation metrics.
    """
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=lr_patience
    )
    init(autoreset=True)

    best_f1 = float("-inf")
    best_model_state = None
    epochs_without_improvement = 0

    history = {
        "train_loss": [], "val_acc": [], "val_precision": [],
        "val_recall": [], "val_f1": []
    }

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for sequences, labels, filenames, lengths in train_loader:
            sequences, labels, lengths = sequences.to(device), labels.to(device), lengths.to(device)

            optimizer.zero_grad()
            outputs, _ = model(sequences, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(train_loss)

        validate_model(model, device, val_loader, history)
        print(
            f"{Fore.GREEN if history['val_f1'][-1] > best_f1 else Fore.RED}"
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {history['train_loss'][-1]:.4f} | "
            f"Val Acc: {history['val_acc'][-1]:.4f} | "
            f"Precision: {history['val_precision'][-1]:.4f} | "
            f"Recall: {history['val_recall'][-1]:.4f} | "
            f"F1: {history['val_f1'][-1]:.4f}"
            f"{Style.RESET_ALL}"
        )

        scheduler.step(history["val_f1"][-1])

        if history["val_f1"][-1] > best_f1:
            best_f1 = history["val_f1"][-1]
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience or best_f1 > 0.997:
            print(f"Early stopping triggered after epoch {epoch+1}")
            break

    model.load_state_dict(best_model_state)
    return model, history

def validate_model(model, device, val_loader, history=None):
    """
    Evaluate the model on the validation set and compute performance metrics.

    Runs the model in evaluation mode over the validation dataset, computes
    loss and classification metrics (accuracy, precision, recall, F1), and
    optionally appends them to a running history dict for tracking across
    epochs.

    Args:
        model (torch.nn.Module): The model to evaluate.
        device (torch.device): Device to run evaluation on (CPU or GPU).
        val_loader (torch.utils.data.DataLoader): DataLoader for the validation set.
        history (dict, optional): Dictionary tracking metrics across epochs.
            If provided, validation metrics for this call are appended to it.
            Defaults to None.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for sequences, labels, filenames, lengths in val_loader:
            sequences, labels, lengths = sequences.to(device), labels.to(device), lengths.to(device)

            outputs, _ = model(sequences, lengths)

            preds = outputs.argmax(dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    val_acc = (all_preds == all_labels).mean()
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )

    if history:
        history["val_acc"].append(val_acc)
        history["val_precision"].append(precision)
        history["val_recall"].append(recall)
        history["val_f1"].append(f1)

def get_args():
    """
    Parse command-line arguments for the packer detection training application.

    Returns:
        argparse.Namespace: Parsed command-line arguments containing training
            and model configuration options (e.g. batch size, learning rate,
            number of epochs, paths to data).
    """
    parser = argparse.ArgumentParser(
        description="A machine learning training application for packer detection"
    )
    parser.add_argument(
        "--num-epochs", 
        type=int, 
        default=100, 
        help="Maximum number of epochs to train the model"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=32, 
        help="Number of sample per training batch"
    )
    parser.add_argument(
        "--patience", 
        type=int, 
        default=10, 
        help="Maximum number of epoch without improvement before training stops"
    )
    parser.add_argument(
        "--lr-patience", 
        type=int, 
        default=3, 
        help="Maximum number of epoch without improvement before the scheduler reduces the learning rate"
    )
    parser.add_argument(
        "--dataset-config",
        choices=list(DATASET_CONFIGURATIONS.keys()),
        default=list(DATASET_CONFIGURATIONS.keys())[0],
        help="The dataset type to be used during execution"
    )
    parser.add_argument(
        "--max-seq-len", 
        type=int, 
        default=None, 
        help="Maximum sequence lenghts, sequences are cropped after the specified length"
    )
    parser.add_argument(
        "--val-size", 
        type=float, 
        default=0.15, 
        help="Size of the validation set in %%"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=None, 
        help="Seed for splitting the training sets"
    )
    parser.add_argument(
        "--lr", 
        type=float, 
        default=0.01, 
        help="Learning rate for the model"
    )
    parser.add_argument(
        "--m-num-layers", 
        type=int, 
        default=2, 
        help="Number of hidden layers in the model"
    )
    parser.add_argument(
        "--m-hidden-size", 
        type=int, 
        default=128, 
        help="Size of each hidden layers in the model"
    )
    parser.add_argument(
        "--m-e-dim", 
        type=int, 
        default=50, 
        help="Number of dimensions in the model's embedding layer"
    )
    parser.add_argument(
        "--m-bidirectionnal", 
        action="store_true",
        help="Makes the model bidirectionnal if specified"
    )
    parser.add_argument(
        "--cell-type",
        choices=["RNN","GRU","LSTM"],
        default="GRU",
        help="The type of cells the network will use (default: GRU)"
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Model's name for saving"
    )
    return parser.parse_args()

def main():
    """
    Parse arguments, train a packer detection model, and optionally save it to disk.

    Orchestrates the full training pipeline:
        1. Parses command-line arguments via get_args() (run with --help for
           the full list of configurable options).
        2. Loads the dataset pool and randomly splits it into training and
           validation sets, while using a predefined, fixed test set that is
           not part of the random split.
        3. Constructs DataLoaders and initializes the model.
        4. Computes class weights from the training data to address class
           imbalance in the loss function.
        5. Trains the model using train_model(), which applies early stopping
           based on validation performance.
        6. Validates the final model and computes evaluation metrics
           (training loss, validation accuracy, precision, recall, F1-score).
        7. Measures and reports total training time.
        8. If the --name argument is provided, saves the trained model
           weights to disk along with its configuration parameters, allowing
           it to be easily reloaded and evaluated later (e.g. via the
           separate testing/evaluation script).

    Command-line usage:
        python train.py [options]
        Run with --help to see all available arguments.

    Args:
        None (all configuration is read from command-line arguments via
        get_args()).
    """
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    start_time = time.perf_counter()

    dataset_config = DATASET_CONFIGURATIONS[args.dataset_config]
    datasets = create_function_dataset(
        folder_path=dataset_config["folder_path"],
        save_dir=dataset_config["save_dir"],
        max_length=args.max_seq_len,
        val_size=args.val_size,
        seed=args.seed,
        file_find=dataset_config["file_find"],
        json_key=dataset_config["json_key"]
    )
    training_set, validation_set = datasets['train'], datasets['validating']
    train_loader, val_loader = make_data_loaders(training_set, validation_set, args.batch_size)

    model = RecursiveNetwork(
        len(datasets['metadata']['label_map']),
        datasets['metadata']['vocab_size'],
        args.m_num_layers,
        args.m_hidden_size,
        args.m_e_dim,
        args.m_bidirectionnal,
        args.cell_type,
        args.name,
    ).to(device)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(datasets['train']['labels']),
        y=datasets['train']['labels']
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    model, history = train_model(device, model, train_loader, val_loader, class_weights, args.num_epochs, args.lr, args.patience, args.lr_patience)
    validate_model(model, device, val_loader, history)

    end_time = time.perf_counter()
    duration = end_time - start_time
    print(f"Elapsed time: {duration:.4f} seconds")

    if model.name:
        mh = ModelHandler()
        full_dataset_config = {
            **dataset_config,
            "max_seq_len": args.max_seq_len,
            "val_size": args.val_size,
            "seed": args.seed
        }
        mh.save(model, history["val_f1"][-1], full_dataset_config)


if __name__ == "__main__":
    main()
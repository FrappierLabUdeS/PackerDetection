from model_handler import ModelHandler
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.metrics import classification_report
from sequence_dataset import *
from torch.utils.data import DataLoader
from collate import collate_fn
from packer_dataset import load_test_set
import sys


def predict(device, model, loader):
    """
    Run inference on a dataset and collect predictions and true labels.

    Puts the model in evaluation mode and iterates over the given DataLoader,
    generating predictions for each batch without computing gradients.
    Predictions and corresponding ground-truth labels are accumulated across
    all batches.

    Args:
        device (torch.device): Device to run inference on (CPU or GPU).
        model (torch.nn.Module): The trained model to use for prediction.
        loader (torch.utils.data.DataLoader): DataLoader providing the
            input data to predict on.

    Returns:
        tuple: (all_preds, all_labels)
            all_preds (np.ndarray or list): Predicted class labels for all
                samples in the loader.
            all_labels (np.ndarray or list): Ground-truth labels for all
                samples in the loader.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for sequences, labels, filenames, lengths, in loader:
            sequences, labels, lengths = sequences.to(device), labels.to(device), lengths.to(device)
            outputs, _ = model(sequences, lengths)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    return all_preds, all_labels

def get_model_preds_and_labels(model_path):
    """
    Load a trained model from disk and generate predictions on the test set.

    Loads model weights from the given path, then runs inference on the
    test dataset using the predict() function.

    Args:
        model_path (str): Path to the saved model checkpoint file.

    Returns:
        tuple: (all_preds, all_labels)
            all_preds (np.ndarray or list): Predicted class labels for the
                test set.
            all_labels (np.ndarray or list): Ground-truth labels for the
                test set.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mh = ModelHandler()
    model, dataset_config = mh.restore(model_path, device)

    test_dataset = load_test_set(
        folder_path=dataset_config["folder_path"],
        save_dir=dataset_config["save_dir"],
        max_length=dataset_config["max_seq_len"],
        file_find=dataset_config["file_find"],
        json_key=dataset_config["json_key"]
    )

    seq_test_dataset = SequenceDataset(test_dataset)
    test_loader = DataLoader(
        seq_test_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn
    )

    return predict(device, model, test_loader)

def main():
    """
    Evaluate a trained model on the test set and print performance metrics.

    Loads a model from the path given as the first command-line argument,
    generates predictions on the test set, and computes weighted precision,
    recall, F1-score, and overall accuracy. Prints a summary of these
    metrics along with a full per-class classification report to the
    console.

    Command-line usage:
        python script_name.py <model_path>

    Args:
        None (reads model_path from sys.argv[1]).
    """
    preds, labels = get_model_preds_and_labels(sys.argv[1])

    precision_w, recall_w, bf1_w, _ = precision_recall_fscore_support(
        labels, 
        preds, 
        average='weighted',
        zero_division=0
    )
    accuracy = accuracy_score(labels, preds) * 100
    print("\n--- Model Evaluation Results ---")
    print(f"Test Accuracy:          {accuracy:.2f}%")
    print(f"Weighted Precision:     {precision_w:.4f}")
    print(f"Weighted Recall:        {recall_w:.4f}")
    print(f"Weighted BF1-Score:      {bf1_w:.4f}")
    print("------------------------------\n")

    print(classification_report(labels, preds))


if __name__ == "__main__":
    main()
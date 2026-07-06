import torch
from model import *


class ModelHandler():
    """A utility class to handle saving and restoring PyTorch models,

    specifically designed for managing model checkpoints, configurations, and
    metadata.
    """
    def __init__(self):
        pass

    def save(self, model, f1, dataset_config):
        """Saves the model's configuration, state dictionary, and metadata to a
        file.

        The output filename is dynamically generated using the model's score
        (f1) and its name.

        Parameters:
        -----------
        model : torch.nn.Module
            The model instance to be saved. Must have `config` and `name`
            attributes.
        f1 : float
            The F1-score or performance metric, used in the filename.
        dataset_config : dict
            The configuration used to create the dataset samples.
        """
        checkpoint = {
            "model_config": model.config,
            "state_dict": model.state_dict(),
            "dataset_config": dataset_config
        }
        torch.save(checkpoint, f"{model.name}_{f1:.4f}.pth")
        print(f"Model successfully saved to {model.name}_{f1:.4f}.pth")

    def restore(self, path, device):
        """Restores and reinstantiates a saved model from a checkpoint file.

        Parameters:
        -----------
        path : str
            The file path to the saved `.pth` checkpoint.
        device : torch.device or str
            The device (e.g., 'cpu', 'cuda') where the model should be loaded.

        Returns:
        --------
        tuple
            A tuple containing:
            - model (RecursiveNetwork): The fully reloaded model moved to the
            target device.
            - dataset_config (dict): The original configuration used to create the dataset samples.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = RecursiveNetwork(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        return model, checkpoint["dataset_config"]
from torch.utils.data import Dataset
import torch


class SequenceDataset(Dataset):
    """
    A custom PyTorch Dataset for sequential data.
    
    Args:
        data (list): The list of tuples, where each tuple is (label, sequence, filename).
    """
    def __init__(self, data):
        self.sequences = [torch.tensor(s, dtype=torch.long) for s in data['sequences']]
        self.labels = torch.tensor(data['labels'], dtype=torch.long)
        self.filenames = data['files']
    
    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.labels)
    
    def __getitem__(self, idx):
        """
        Retrieves a single sample (label and sequence) at the given index.
        This is where the data is converted to PyTorch Tensors.
        """
        return self.sequences[idx], self.labels[idx], self.filenames[idx]
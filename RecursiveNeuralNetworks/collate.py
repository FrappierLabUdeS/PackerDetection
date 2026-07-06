import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):
    """Custom collate function for a PyTorch DataLoader to handle variable-length
    sequences.

    It takes a batch of tuple data, separates the components, pads the sequences
    to the length of the longest sequence in the batch, and packages them into
    tensors.

    Parameters:
    -----------
    batch : list of tuples
        A list of length `batch_size`, where each element is a tuple of:
        (sequence, label, filename)
        - sequence: A tensor of shape (seq_len,)
        - label: An integer representation of the class/target
        - filename: A string identifying the source file

    Returns:
    --------
    tuple
        A 4-element tuple containing:
        - padded_seqs (Tensor): Padded sequences with shape (batch_size, max_seq_len, ...).
        - labels (Tensor): A 1D LongTensor of labels with shape (batch_size,).
        - filenames (tuple): A tuple of strings containing the source filenames.
        - lengths (Tensor): A 1D LongTensor containing the original lengths of each sequence.
    """
    sequences, labels, filenames = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)

    padded_seqs = pad_sequence(sequences, batch_first=True)

    labels = torch.tensor(labels, dtype=torch.long)
    return padded_seqs, labels, filenames, lengths
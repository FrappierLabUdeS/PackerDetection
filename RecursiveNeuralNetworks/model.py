from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class RecursiveNetwork(nn.Module):
    """A flexible Recurrent Neural Network (RNN/GRU/LSTM) for packer classification

    equipped with a sequence self-attention mechanism and Layer Normalization.

    The model dynamically initializes the recurrent backbone based on the
    `cell_type` parameter and tracks its own initialization arguments in a
    `config` dictionary for easy serialization.
    """
    def __init__(self, num_classes, vocab_size, num_layers, hidden_size, e_dim, bidirectionnal, cell_type, name=None):
        super(RecursiveNetwork, self).__init__()
        self.embedding = nn.Embedding(vocab_size, e_dim)
        
        model_type = nn.GRU
        if cell_type == 'RNN':
            model_type = nn.RNN
        elif cell_type == 'LSTM':
            model_type = nn.LSTM

        self.rnn = model_type(
            e_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.3, bidirectional=bidirectionnal
        )
        self.fc = nn.Linear(hidden_size * 2 if bidirectionnal else hidden_size, num_classes)

        self.attn_w = nn.Parameter(torch.Tensor(hidden_size * 2 if bidirectionnal else hidden_size, 1))
        nn.init.xavier_uniform_(self.attn_w.data)

        self.ln_input = nn.LayerNorm(e_dim)
        self.ln_rnn = nn.LayerNorm(hidden_size * 2 if bidirectionnal else hidden_size)

        self.name = name
        self.config = {
            "num_classes": num_classes,
            "vocab_size": vocab_size,
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "e_dim": e_dim,
            "bidirectionnal": bidirectionnal,
            "cell_type": cell_type,
            "name": name
        }
    
    def forward(self, x, lengths):
        embedded = self.embedding(x)
        embedded = self.ln_input(embedded)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)

        seq_hidden, hidden = self.rnn(packed)
        output_seq, seq_len = pad_packed_sequence(seq_hidden, batch_first=True)

        energy = torch.matmul(output_seq, self.attn_w)
        mask = torch.arange(output_seq.size(1), device=output_seq.device)[None, :] < lengths[:, None].to(output_seq.device)
        energy = energy.masked_fill(~mask.unsqueeze(-1), float('-inf'))

        weights = F.softmax(energy, dim=1)
        context_vector = torch.sum(output_seq * weights, dim=1)
        context_vector = self.ln_rnn(context_vector)

        out = self.fc(context_vector)
        return out, output_seq
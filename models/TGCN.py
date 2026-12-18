import torch
from torch import nn


def calculate_laplacian_with_self_loop(matrix):
    matrix = matrix + torch.eye(matrix.size(0), device=matrix.device)
    inv = matrix.abs().sum(dim=1).clamp_min(1e-12).rsqrt()
    return matrix.T * inv[:, None] * inv[None, :]


class TGCNGraphConvolution(nn.Module):
    def __init__(self, adj, num_gru_units: int, output_dim: int, bias: float = 0.0):
        super().__init__()
        self._num_gru_units = num_gru_units
        self._output_dim = output_dim
        self._bias_init_value = bias
        self.register_buffer(
            "laplacian", calculate_laplacian_with_self_loop(torch.FloatTensor(adj))
        )
        self.weights = nn.Parameter(torch.FloatTensor(self._num_gru_units + 1, self._output_dim))
        self.biases = nn.Parameter(torch.FloatTensor(self._output_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weights)
        nn.init.constant_(self.biases, self._bias_init_value)

    def forward(self, inputs, hidden_state):
        signal = torch.cat((inputs.unsqueeze(-1), hidden_state), dim=-1)
        propagated = self.laplacian @ signal
        return propagated @ self.weights + self.biases


class TGCNCell(nn.Module):
    def __init__(self, adj, input_dim: int, hidden_dim: int):
        super().__init__()
        self._input_dim = input_dim
        self._hidden_dim = hidden_dim
        self.register_buffer("adj", torch.FloatTensor(adj))
        self.graph_conv1 = TGCNGraphConvolution(
            self.adj, self._hidden_dim, self._hidden_dim * 2, bias=1.0
        )
        self.graph_conv2 = TGCNGraphConvolution(self.adj, self._hidden_dim, self._hidden_dim)

    def forward(self, inputs, hidden_state):
        gates = torch.sigmoid(self.graph_conv1(inputs, hidden_state))
        r, u = gates.chunk(2, dim=-1)
        c = torch.tanh(self.graph_conv2(inputs, r * hidden_state))
        return u * hidden_state + (1.0 - u) * c


class TGCN(nn.Module):
    def __init__(self, pre_len, adj, hidden_dim: int, **kwargs):
        super().__init__()
        self.pre_len = pre_len
        self._input_dim = adj.shape[0]
        self._hidden_dim = hidden_dim
        self.register_buffer("adj", torch.FloatTensor(adj))
        self.tgcn_cell = TGCNCell(self.adj, self._input_dim, self._hidden_dim)
        self.regressor = nn.Linear(self._hidden_dim, self.pre_len)

    def forward(self, inputs):
        batch_size, _, num_nodes, seq_len = inputs.shape
        state = inputs.new_zeros(batch_size, num_nodes, self._hidden_dim)
        for step in range(seq_len):
            state = self.tgcn_cell(inputs[:, 0, :, step], state)
        return self.regressor(state).transpose(1, 2).unsqueeze(-1)

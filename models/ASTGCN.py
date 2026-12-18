import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def scaled_Laplacian(W):
    W = W.astype(np.float64)
    L = np.diag(np.abs(W).sum(axis=1)) - W
    lm = np.linalg.eigvalsh(L)[-1]
    return 2 * L / max(lm, 1e-12) - np.eye(len(W))


def cheb_polynomial(L_tilde, K):
    N = L_tilde.shape[0]

    cheb_polynomials = [np.identity(N), L_tilde.copy()]

    for i in range(2, K):
        cheb_polynomials.append(2 * L_tilde * cheb_polynomials[i - 1] - cheb_polynomials[i - 2])

    return cheb_polynomials


class Spatial_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super().__init__()
        self.W1 = nn.Parameter(torch.FloatTensor(num_of_timesteps).to(DEVICE))
        self.W2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_timesteps).to(DEVICE))
        self.W3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.bs = nn.Parameter(torch.FloatTensor(1, num_of_vertices, num_of_vertices).to(DEVICE))
        self.Vs = nn.Parameter(torch.FloatTensor(num_of_vertices, num_of_vertices).to(DEVICE))

    def forward(self, x):
        lhs = torch.matmul(torch.matmul(x, self.W1), self.W2)

        rhs = torch.matmul(self.W3, x).transpose(-1, -2)

        product = torch.matmul(lhs, rhs)

        S = torch.matmul(self.Vs, torch.sigmoid(product + self.bs))

        S_normalized = F.softmax(S, dim=1)

        return S_normalized


class cheb_conv_withSAt(nn.Module):
    def __init__(self, K, cheb_polynomials, in_channels, out_channels):
        super().__init__()
        self.K = K
        self.register_buffer("cheb_polynomials", torch.stack(cheb_polynomials), persistent=False)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = cheb_polynomials[0].device
        self.Theta = nn.ParameterList(
            [
                nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(self.DEVICE))
                for _ in range(K)
            ]
        )

    def forward(self, x, spatial_attention):
        B, N, C, T = x.shape

        signal = x.reshape(B, N, C * T)
        y = x.permute(0, 1, 3, 2)
        y = (y * spatial_attention.diagonal(dim1=1, dim2=2)[:, :, None, None]) @ self.Theta[0]
        for k in range(1, self.K):
            weighted = self.cheb_polynomials[k] * spatial_attention
            rhs = torch.bmm(weighted.transpose(1, 2), signal)
            y = y + rhs.reshape(B, N, C, T).transpose(2, 3) @ self.Theta[k]
        return F.relu(y).transpose(2, 3)


class Temporal_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super().__init__()
        self.U1 = nn.Parameter(torch.FloatTensor(num_of_vertices).to(DEVICE))
        self.U2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_vertices).to(DEVICE))
        self.U3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.be = nn.Parameter(torch.FloatTensor(1, num_of_timesteps, num_of_timesteps).to(DEVICE))
        self.Ve = nn.Parameter(torch.FloatTensor(num_of_timesteps, num_of_timesteps).to(DEVICE))

    def forward(self, x):
        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 2, 1), self.U1), self.U2)

        rhs = torch.matmul(self.U3, x)

        product = torch.matmul(lhs, rhs)

        E = torch.matmul(self.Ve, torch.sigmoid(product + self.be))

        E_normalized = F.softmax(E, dim=1)

        return E_normalized


class ASTGCN_block(nn.Module):
    def __init__(
        self,
        DEVICE,
        in_channels,
        K,
        nb_chev_filter,
        nb_time_filter,
        time_strides,
        cheb_polynomials,
        num_of_vertices,
        num_of_timesteps,
    ):
        super().__init__()
        self.TAt = Temporal_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.SAt = Spatial_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.cheb_conv_SAt = cheb_conv_withSAt(K, cheb_polynomials, in_channels, nb_chev_filter)
        self.time_conv = nn.Conv2d(
            nb_chev_filter,
            nb_time_filter,
            kernel_size=(1, 3),
            stride=(1, time_strides),
            padding=(0, 1),
        )
        self.residual_conv = nn.Conv2d(
            in_channels, nb_time_filter, kernel_size=(1, 1), stride=(1, time_strides)
        )
        self.ln = nn.LayerNorm(nb_time_filter)

    def forward(self, x):
        batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        temporal_At = self.TAt(x)

        x_TAt = torch.matmul(x.reshape(batch_size, -1, num_of_timesteps), temporal_At).reshape(
            batch_size, num_of_vertices, num_of_features, num_of_timesteps
        )

        spatial_At = self.SAt(x_TAt)

        spatial_gcn = self.cheb_conv_SAt(x, spatial_At)

        time_conv_output = self.time_conv(spatial_gcn.permute(0, 2, 1, 3))

        x_residual = self.residual_conv(x.permute(0, 2, 1, 3))

        x_residual = self.ln(F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)).permute(
            0, 2, 3, 1
        )

        return x_residual


class ASTGCN_submodule(nn.Module):
    def __init__(
        self,
        DEVICE,
        nb_block,
        in_channels,
        K,
        nb_chev_filter,
        nb_time_filter,
        time_strides,
        cheb_polynomials,
        num_for_predict,
        len_input,
        num_of_vertices,
    ):
        super().__init__()

        self.BlockList = nn.ModuleList(
            [
                ASTGCN_block(
                    DEVICE,
                    in_channels,
                    K,
                    nb_chev_filter,
                    nb_time_filter,
                    time_strides,
                    cheb_polynomials,
                    num_of_vertices,
                    len_input,
                )
            ]
        )

        self.BlockList.extend(
            [
                ASTGCN_block(
                    DEVICE,
                    nb_time_filter,
                    K,
                    nb_chev_filter,
                    nb_time_filter,
                    1,
                    cheb_polynomials,
                    num_of_vertices,
                    len_input // time_strides,
                )
                for _ in range(nb_block - 1)
            ]
        )

        self.final_conv = nn.Conv2d(
            int(len_input / time_strides), num_for_predict, kernel_size=(1, nb_time_filter)
        )

        self.DEVICE = DEVICE

        self.to(DEVICE)

    def forward(self, x):
        x = x.permute(0, 2, 1, 3)
        for block in self.BlockList:
            x = block(x)

        output = self.final_conv(x.permute(0, 3, 1, 2))[:, :, :, -1].permute(0, 2, 1)

        output = output.permute(0, 2, 1)
        output = torch.unsqueeze(output, dim=-1)

        return output


def make_ASTGCN(
    DEVICE,
    nb_block,
    in_channels,
    K,
    nb_chev_filter,
    nb_time_filter,
    time_strides,
    adj_mx,
    num_for_predict,
    len_input,
    num_of_vertices,
):
    L_tilde = scaled_Laplacian(adj_mx)
    cheb_polynomials = [
        torch.from_numpy(i).type(torch.FloatTensor).to(DEVICE) for i in cheb_polynomial(L_tilde, K)
    ]
    model = ASTGCN_submodule(
        DEVICE,
        nb_block,
        in_channels,
        K,
        nb_chev_filter,
        nb_time_filter,
        time_strides,
        cheb_polynomials,
        num_for_predict,
        len_input,
        num_of_vertices,
    )

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)

    return model

import torch
import torch.nn.functional as F
from torch import nn

from .ASTGCN import cheb_polynomial, scaled_Laplacian


class cheb_conv(nn.Module):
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

    def forward(self, x):
        B, N, C, T = x.shape
        signal = x.reshape(B, N, C * T)
        y = x.transpose(2, 3) @ self.Theta[0]
        for k in range(1, self.K):
            rhs = self.cheb_polynomials[k].T @ signal
            y = y + rhs.reshape(B, N, C, T).transpose(2, 3) @ self.Theta[k]
        return F.relu(y).transpose(2, 3)


class MSTGCN_block(nn.Module):
    def __init__(
        self, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, cheb_polynomials
    ):
        super().__init__()
        self.cheb_conv = cheb_conv(K, cheb_polynomials, in_channels, nb_chev_filter)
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
        spatial_gcn = self.cheb_conv(x)

        time_conv_output = self.time_conv(spatial_gcn.permute(0, 2, 1, 3))

        x_residual = self.residual_conv(x.permute(0, 2, 1, 3))

        x_residual = self.ln(F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)).permute(
            0, 2, 3, 1
        )

        return x_residual


class MSTGCN_submodule(nn.Module):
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
    ):
        super().__init__()

        self.BlockList = nn.ModuleList(
            [
                MSTGCN_block(
                    in_channels, K, nb_chev_filter, nb_time_filter, time_strides, cheb_polynomials
                )
            ]
        )

        self.BlockList.extend(
            [
                MSTGCN_block(nb_time_filter, K, nb_chev_filter, nb_time_filter, 1, cheb_polynomials)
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
        output = torch.unsqueeze(output, dim=1)
        output = output.permute(0, 2, 3, 1)

        return output


def make_MSTGCN(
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
):
    L_tilde = scaled_Laplacian(adj_mx)
    cheb_polynomials = [
        torch.from_numpy(i).type(torch.FloatTensor).to(DEVICE) for i in cheb_polynomial(L_tilde, K)
    ]
    model = MSTGCN_submodule(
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
    )

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model

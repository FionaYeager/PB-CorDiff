import numpy as np
import torch
from torch import nn
from src.utils.helper_funcs import default
from functools import partial
from src.blocks.common_blocks import Upsample, Downsample, Residual, PreNorm
from src.modules.embeddings import SinusoidalPositionEmbeddings
from src.blocks.resnet_blocks import ResnetBlock
from src.blocks.SEBlock import SEBlock
from src.blocks.attentions import LinearAttention, Attention
import torch.nn.functional as F
from torch.cuda.amp import autocast
from mamba_ssm import Mamba

__all__ = ["PBCorDiff", ]


class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, channel_token=False):
        super().__init__()
        # print(f"MambaLayer: dim: {dim}")
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
        )
        self.channel_token = channel_token  ## whether to use channel as tokens

    def forward_patch_token(self, x):
        B, d_model = x.shape[:2]
        assert d_model == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, d_model, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        out = x_mamba.transpose(-1, -2).reshape(B, d_model, *img_dims)

        return out

    def forward_channel_token(self, x):
        B, n_tokens = x.shape[:2]
        d_model = x.shape[2:].numel()
        assert d_model == self.dim, f"d_model: {d_model}, self.dim: {self.dim}"
        img_dims = x.shape[2:]
        x_flat = x.flatten(2)
        assert x_flat.shape[2] == d_model, f"x_flat.shape[2]: {x_flat.shape[2]}, d_model: {d_model}"
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        out = x_mamba.reshape(B, n_tokens, *img_dims)

        return out

    @autocast(enabled=False)
    def forward(self, x):
        # print("mamba")
        if x.dtype == torch.float16:
            x = x.type(torch.float32)

        if self.channel_token:
            out = self.forward_channel_token(x)
        else:
            out = self.forward_patch_token(x)

        return out


def get_sobel(in_chan, out_chan):
    '''
    filter_x = np.array([
        [3, 0, -3],
        [10, 0, -10],
        [3, 0, -3],
    ]).astype(np.float32)
    filter_y = np.array([
        [3, 10, 3],
        [0, 0, 0],
        [-3, -10, -3],
    ]).astype(np.float32)
    '''
    filter_x = np.array([
        [1, 0, -1],
        [2, 0, -2],
        [1, 0, -1],
    ]).astype(np.float32)
    filter_y = np.array([
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1],
    ]).astype(np.float32)
    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x)
    filter_y = torch.from_numpy(filter_y)
    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)
    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_x.weight = filter_x
    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_y.weight = filter_y
    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
    return sobel_x, sobel_y


def run_sobel(conv_x, conv_y, input):
    g_x = conv_x(input)
    g_y = conv_y(input)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
    return torch.sigmoid(g) * input


class RB(nn.Module):
    """Some Information about RB"""

    def __init__(self, dim_in, dim_out, time_dim, resnet_block_groups=8):
        super().__init__()
        self.rb = ResnetBlock(dim_in, dim_out, time_emb_dim=time_dim, groups=resnet_block_groups)

    def forward(self, x, t):
        return self.rb(x, t)


class BM(nn.Module):
    def __init__(self, dim_in, dim_out, time_dim, groups=4):
        super().__init__()
        self.rb_before = RB(dim_in, dim_out, time_dim, groups)
        self.rb_after  = RB(dim_in + dim_out, dim_out, time_dim, groups)

    def forward(self, x, t):
        start = x
        x = self.rb_before(x, t)
        x = torch.cat([start, x], dim=1)
        x = self.rb_after(x, t)
        return x



class EM(nn.Module):
    """Some Information about EM"""

    def __init__(self, dim_x, dim_g, time_x, time_g, resnet_block_groups=8):
        super().__init__()

        self.rb_x1 = RB(dim_x, dim_x, time_x, resnet_block_groups)
        self.rb_g1 = RB(dim_g, dim_g, time_g, resnet_block_groups)
        self.rb_x2 = RB(dim_x, dim_x, time_x, resnet_block_groups)
        self.rb_g2 = RB(dim_g + dim_x, dim_g, time_g, resnet_block_groups)
        self.g_feedback = nn.Conv2d(dim_g+dim_x, dim_x, 1)
        self.sobel_x1, self.sobel_y1 = get_sobel(dim_x + dim_g, 1)
        self.sobel_x2, self.sobel_y2 = get_sobel(dim_x + dim_g, 1)
        self.conv1 = nn.Conv2d(2 * (dim_x + dim_g), dim_x + dim_g, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(dim_x + dim_g, 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.mamba_x = MambaLayer(dim_x)


    def forward(self, x, g, t_x, t_g):
        x = self.rb_x1(x, t_x)
        g = self.rb_g1(g, t_g)
        t=g

        g = torch.cat((x, g), dim=1)
        h = g.clone()

        g = self.rb_g2(g, t_g)
        x = self.rb_x2(self.g_feedback(torch.cat((x, g), dim=1)), t_x)
        g = torch.cat((x, t), dim=1)
        b = g.clone()
        x = self.mamba_x(x)

        f_hb = torch.cat((h, b), dim=1)
        f_hb = self.conv1(f_hb)
        f_hb = self.conv2(f_hb)
        att = F.softmax(f_hb, dim=1)
        att_1 = att[:, 0, :, :].unsqueeze(1)
        att_2 = att[:, 1, :, :].unsqueeze(1)

        att_h = h * att_1
        att_b = b * att_2

        s1 = run_sobel(self.sobel_x1, self.sobel_y1, h)
        s2 = run_sobel(self.sobel_x2, self.sobel_y2, b)

        h = s1 + att_h
        b = s2 + att_b

        outputs = (x, g)
        skips = (h, b)
        return outputs, skips


class DM(nn.Module):
    """Some Information about DM"""

    def __init__(self, dim_in, dim_out, time_dim, resnet_block_groups=8):
        super().__init__()

        self.rb_d1 = RB(dim_in, dim_out, time_dim, resnet_block_groups)
        self.rb_d2 = RB(dim_in, dim_out, time_dim, resnet_block_groups)

    def forward(self, x, b, h, t):
        x = torch.cat((x, b), dim=1)
        x = self.rb_d1(x, t)
        x = torch.cat((x, h), dim=1)
        x = self.rb_d2(x, t)

        return x

class CM(nn.Module):
    '''Linear-Self Attention
    '''

    def __init__(self, dim_in,dim_out):
        super().__init__()
        self.conv_1 = Conv_Block(dim_in // 2, 1)
        self.conv_2 = Conv_Block(dim_in, 1)
        self.conv_3 = Conv_Block(dim_in // 2, dim_in // 8)
        self.conv_4 = Conv_Block(dim_in // 8, dim_in // 2)
        self.conv_5 = Conv_Block(dim_in, dim_in // 2)

        self.sigmoid = nn.Sigmoid()
        self.adaavgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.adaavgpool2 = nn.AdaptiveAvgPool2d((1, 1))


    def forward(self, skip,x):
        f = skip
        branch1 = self.conv_1(f)
        att_1 = 1 - self.sigmoid(branch1)
        branch1 = f * att_1
        reverse1 = branch1
        spa = torch.cat((x, reverse1), dim=1)
        spa = self.conv_2(spa)
        att_2 = self.sigmoid(spa)
        spa = reverse1 * att_2
        spa = spa + skip

        branch2 = self.adaavgpool(f)
        branch2 = self.conv_3(branch2)
        branch2 = self.conv_4(branch2)
        att_3 = 1 - self.sigmoid(branch2)
        branch2 = f * att_3
        reverse2 = branch2
        ch = torch.cat((x, reverse2), dim=1)
        ch = self.adaavgpool2(ch)
        ch = self.conv_5(ch)
        att_4 = self.sigmoid(ch)
        ch = reverse2 * att_4
        ch = ch + skip

        out = spa + ch
        return out

class Conv_Block(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Conv_Block, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch,out_ch, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        h = self.conv(x)
        return h

class PBCorDiff(nn.Module):
    def __init__(
            self,
            dim_x=32, dim_g=16,
            channels_x=3, channels_g=1,
            init_dim=None,
            out_dim=1,
            dim_mults=(1, 2, 4, 8),
            dim_x_mults=None,
            dim_g_mults=None,
            resnet_block_groups=4,
            **kwargs
    ):
        '''
        `x` and `g` refer to target and guidance correspondingly.
        '''
        super().__init__()

        init_dim_x = default(init_dim, dim_x)  # 32
        init_dim_g = default(init_dim, dim_g)  # 16

        dims_x = [init_dim_x, *map(lambda m: dim_x * m, default(dim_x_mults, dim_mults))]
        dims_g = [init_dim_g, *map(lambda m: dim_g * m, default(dim_g_mults, dim_mults))]

        in_out_x = list(zip(dims_x[:-1], dims_x[1:]))
        in_out_g = list(zip(dims_g[:-1], dims_g[1:]))

        num_resolutions = len(in_out_x)

        self.encoder_blocks = nn.ModuleList([])
        self.decoder_blocks = nn.ModuleList([])
        self.corr_blocks = nn.ModuleList([])

        # time embeddings
        time_dim_x = dim_x * 4
        self.time_mlp_x = nn.Sequential(
            SinusoidalPositionEmbeddings(dim_x),  # (batch,dim)
            nn.Linear(dim_x, time_dim_x),
            nn.GELU(),
            nn.Linear(time_dim_x, time_dim_x),
        )
        time_dim_g = dim_g * 4
        self.time_mlp_g = nn.Sequential(
            SinusoidalPositionEmbeddings(dim_g),  # (batch,dim)
            nn.Linear(dim_g, time_dim_g),
            nn.GELU(),
            nn.Linear(time_dim_g, time_dim_g),
        )

        # initial steps
        self.init_conv_x = nn.Conv2d(channels_x, init_dim_x, 1, padding=0)
        self.init_conv_g = nn.Conv2d(channels_g+1, init_dim_g, 1, padding=0)

        for ind, ((dim_in_x, dim_out_x), (dim_in_g, dim_out_g)) in enumerate(zip(in_out_x, in_out_g)):
            is_last = ind >= (num_resolutions - 1)

            encoder = EM(dim_x=dim_in_x, dim_g=dim_in_g, time_x=time_dim_x, time_g=time_dim_g,
                         resnet_block_groups=resnet_block_groups)
            g_down = nn.Conv2d(dim_in_g + dim_in_x, dim_out_g, 3, padding=1) if is_last else Downsample(
                dim_in_g + dim_in_x, dim_out_g)
            x_down = nn.Conv2d(dim_in_x, dim_out_x, 3, padding=1) if is_last else Downsample(dim_in_x, dim_out_x)
            self.encoder_blocks.append(nn.ModuleList([encoder, g_down, x_down]))

        self.bottleneck = BM(dim_in=dims_x[-1] + dims_g[-1], dim_out=dims_x[-1], time_dim=time_dim_x)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out_x)):
            is_last = ind == (len(in_out_x) - 1)
            skip_in = list(reversed(in_out_g))[ind][0] + dim_in

            decoder = DM(dim_in=skip_in + dim_out, dim_out=dim_out, time_dim=time_dim_x,
                         resnet_block_groups=resnet_block_groups)
            d_up = nn.Conv2d(dim_out, dim_in, 3, padding=1) if is_last else Upsample(dim_out, dim_in)

            self.decoder_blocks.append(nn.ModuleList([decoder, d_up]))

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out_x)):
            is_last = ind == (len(in_out_x) - 1)
            skip_in = dim_out


            correr = CM(dim_in=skip_in + dim_out, dim_out=dim_out)

            c_up = nn.Conv2d(dim_out, dim_in, 3, padding=1) if is_last else Upsample(dim_out, dim_in)

            self.corr_blocks.append(nn.ModuleList([correr, c_up]))

        self.final_rb = RB(3 * dim_x + dim_g+1, dim_x, time_dim_x, resnet_block_groups=1)
        self.final_conv = nn.Conv2d(dim_x, default(out_dim, channels_x), 1)

    def forward(self, edge, x, g, time):
        g = torch.cat((g, edge), dim=1)
        x = self.init_conv_x(x)
        r_x = x.clone()

        g = self.init_conv_g(g)
        r_g = g.clone()

        t_x = self.time_mlp_x(time)
        t_g = self.time_mlp_g(time)

        skips = []
        skips2 = []
        cm_outputs = []
        cm_upsampled = None
        for (encoder, g_down, x_down) in self.encoder_blocks:
            (x, g), (h, b) = encoder(x, g, t_x, t_g)
            skips.append((h, b))
            g = g_down(g)
            x = x_down(x)

        x = self.bottleneck(torch.cat((x, g), dim=1), t_x)
        cm_upsampled = x
        for (decoder, d_up) in self.decoder_blocks:
            (h, b) = skips.pop()
            x = decoder(x, b, h, t_x)
            skips2.append(x)
            x = d_up(x)

        i=0
        for (correr, c_up) in self.corr_blocks:
            current_layer = skips2[i]

            cm_output = correr(current_layer, cm_upsampled)

            cm_outputs.append(cm_output)

            if not i == (len(self.corr_blocks) - 1):
                cm_upsampled = c_up(cm_output)
            else:
                cm_upsampled = None
            i = i + 1

        x = self.final_rb(torch.cat((x,cm_output, r_x, r_g,edge), dim=1), t_x)
        final_output = self.final_conv(x)

        return final_output
import torch
from torch import nn
from torch.nn import Module

from local_attention.transformer import FeedForward, DynamicPositionBias
from torch.nn import ModuleList
from local_attention import LocalMHA


def exists(val):
    return val is not None


class CausalConvTranspose1d(Module):
    def __init__(self, chan_in, chan_out, kernel_size, stride, **kwargs):
        super().__init__()
        self.upsample_factor = stride
        self.kernel_size = kernel_size
        self.chan_in = chan_in
        self.chan_out = chan_out
        self.stride = stride
        self.padding = kwargs.get('padding', (kernel_size - stride) // 2)
        self.conv = nn.ConvTranspose1d(chan_in, chan_out, kernel_size, stride, padding=self.padding, **kwargs)

        device = next(self.conv.parameters()).device

        # Overlap: number of input samples needed from previous chunk
        self.overlap = max(1, (kernel_size - 1) // stride)

        self.register_buffer("streaming_buffer", torch.zeros(
            1, self.chan_in, self.overlap,
            device=device, dtype=torch.float32
        ), persistent=False)

    def forward(self, x):
        n = x.shape[-1]

        x = torch.cat([self.streaming_buffer, x], dim=-1)

        out = self.conv(x)

        # Expected output length for chunk
        expected_out_len = n * self.upsample_factor

        # Compute actual output length and extra samples
        actual_out_len = out.shape[-1]

        extra_samples = torch.div(actual_out_len - expected_out_len, 2, rounding_mode='floor')
        extra_samples = torch.clamp(extra_samples, min=0)

        # Trim extra samples from both sides
        trim_start = extra_samples

        out = out[..., trim_start:trim_start + expected_out_len]

        # Update buffer with the last overlap samples
        self.streaming_buffer = x[..., -self.overlap:].clone() if self.overlap > 0 else torch.empty(0, device=x.device, dtype=x.dtype)

        return out


class CausalConv1d(Module):
    def __init__(self, chan_in, chan_out, kernel_size, pad_mode='reflect', **kwargs):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = kwargs.get('dilation', 1)
        self.stride = kwargs.get('stride', 1)
        self.pad_mode = pad_mode
        self.in_channels = chan_in
        self.out_channels = chan_out

        # Causal padding: ensures output at time t only depends on inputs <= t
        self.causal_padding = max(0, self.dilation * (kernel_size - 1))

        self.conv = nn.Conv1d(chan_in, chan_out, kernel_size, **kwargs)

        # Streaming state
        device = next(self.conv.parameters()).device

        self.register_buffer('streaming_buffer', torch.zeros(
            1, self.in_channels, self.causal_padding,
            device=device, dtype=torch.float32
        ), persistent=False)

    def forward(self, x):
        full_input = torch.cat([self.streaming_buffer, x], dim=-1)

        effective_kernel_size = self.dilation * (self.kernel_size - 1) + 1
        num_samples_in_full_input = full_input.shape[-1]

        num_output_frames = (num_samples_in_full_input - effective_kernel_size) // self.stride + 1
        consumed_samples = effective_kernel_size + (num_output_frames - 1) * self.stride

        ready_input = full_input[..., :consumed_samples]
        output = self.conv(ready_input)

        self.streaming_buffer = full_input[..., -self.causal_padding:] \
            if self.causal_padding > 0 \
            else torch.empty(0, device=x.device, dtype=x.dtype)

        return output

    @property
    def weight(self):
        return self.conv.weight

    @property
    def bias(self):
        return self.conv.bias


class LocalTransformer(Module):
    def __init__(
            self,
            *,
            dim,
            depth,
            heads,
            window_size,
            dynamic_pos_bias=False,
            causal=True,
            **kwargs
    ):
        super().__init__()
        self.window_size = window_size
        self.layers = ModuleList([])

        self.pos_bias = None
        if dynamic_pos_bias:
            self.pos_bias = DynamicPositionBias(dim=dim // 2, heads=heads)

        for _ in range(depth):
            self.layers.append(ModuleList([
                LocalMHA(
                    dim=dim,
                    heads=heads,
                    qk_rmsnorm=True,
                    window_size=window_size,
                    use_rotary_pos_emb=not dynamic_pos_bias,
                    gate_values_per_head=True,
                    use_xpos=True,
                    causal=causal,
                    **kwargs
                ),
                FeedForward(dim=dim)
            ]))

        self.context_length = window_size - 1
        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device('cpu')

        self.register_buffer("streaming_buffers", torch.zeros(
            depth, 1, self.context_length, dim,
            device=device, dtype=torch.float32
        ), persistent=False)

    def forward(self, x):
        w = self.window_size
        batch_size, seq_len, dim = x.shape

        attn_bias = self.pos_bias(w, w * 2) if exists(self.pos_bias) else None

        for layer_idx, (attn, ff) in enumerate(self.layers):
            prev_context = self.streaming_buffers[layer_idx]

            x_with_context = torch.cat([prev_context, x], dim=1)

            attn_out = attn(x_with_context, attn_bias=attn_bias)

            attn_out = attn_out[:, -seq_len:]

            x = attn_out + x

            ff_out = ff(x)
            x = ff_out + x

            if seq_len >= self.context_length:
                self.streaming_buffers[layer_idx] = x[:, -self.context_length:].clone()
            else:
                keep_old = self.context_length - seq_len
                new_buffer = torch.cat([
                    self.streaming_buffers[layer_idx][:, -keep_old:],
                    x
                ], dim=1)
                self.streaming_buffers[layer_idx] = new_buffer

        return x

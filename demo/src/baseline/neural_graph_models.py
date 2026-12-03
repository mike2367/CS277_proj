"""Small graph encoders for stock-day anomaly-interval prediction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .graph_prediction_experiment import H, LAG_BINS


METHODS = {
    "signed_SAGE": ("Graph encoder", "Signed-lag SAGE"),
    "signed_GIN": ("Graph encoder", "Signed-lag GIN"),
    "signed_GATv2": ("Graph encoder", "Signed-lag GATv2"),
    "masked_SAGE": ("Graph encoder", "Masked-event SAGE"),
    "static_lowrank": ("Structure learning", "Static low-rank graph"),
    "dynamic_QK": ("Structure learning", "Dynamic query-key graph"),
    "multiscale_QK": ("Structure learning", "Multiscale query-key graph"),
    "prior_gated": ("Structure learning", "Prior-gated graph"),
    "TCN_graph": ("Temporal graph", "Causal TCN graph"),
    "GRU_graph": ("Temporal graph", "GRU graph"),
    "temporal_attention_graph": ("Temporal graph", "Lag-aware attention graph"),
    "selective_SSM_graph": ("Temporal graph", "Selective state-space graph"),
    "Ours": ("Full model", "Ours"),
    "MLP": ("Control", "Rich MLP"),
    "temporal_self": ("Control", "Temporal self-only"),
    "Ours_rewired": ("Control", "Ours with rewired prior"),
    "Ours_no_prior": ("Control", "Ours without prior"),
}

_FULL_MODELS = ("Ours", "Ours_rewired", "Ours_no_prior", "temporal_self")
_ADAPTIVE_GRAPHS = ("static_lowrank", "dynamic_QK", "multiscale_QK", "prior_gated")


def lag_bin_means(daily):
    """Pool daily presence in signed-prior bin order, excluding current day."""
    return torch.stack([
        daily[..., H - last:H - first + 1].mean(dim=-1) for first, last in LAG_BINS
    ], dim=-1)


class NeuralGraphModel(nn.Module):
    """Fuse rich context with a same-stock, directed event-type graph."""

    def __init__(self, context_dim, method, beta, mask, hidden=24):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}.")
        beta = torch.as_tensor(beta)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=beta.device)
        if beta.ndim != 3 or beta.shape != (*mask.shape, len(LAG_BINS)):
            raise ValueError("Expected signed coefficients [source, destination, lag bin].")
        n_types = beta.shape[0]
        if mask.shape != (n_types, n_types):
            raise ValueError("Expected one square directed graph over event types.")

        self.method = method
        self.hidden = hidden
        self.context = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
        )
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1))
        intervals = H * (H - 1) // 2
        self.head = nn.Linear(hidden, 3 + intervals)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if method == "MLP":
            return

        self.temporal = {
            "TCN_graph": "tcn",
            "temporal_attention_graph": "attention",
            "selective_SSM_graph": "ssm",
        }.get(method, "gru" if method == "GRU_graph" or method in _FULL_MODELS else "flat")
        self.graph = "prior_gated" if method in _FULL_MODELS else method
        if self.graph not in (*_ADAPTIVE_GRAPHS, "signed_GATv2", "signed_GIN"):
            self.graph = "signed_SAGE"

        coefficients = beta.detach().float().masked_fill(~mask.unsqueeze(-1), 0.0)
        diagonal = torch.eye(n_types, dtype=torch.bool, device=coefficients.device)
        coefficients.masked_fill_(diagonal.unsqueeze(-1), 0.0)
        if method == "Ours_no_prior":
            coefficients.zero_()
        if method == "temporal_self":
            coefficients = diagonal.unsqueeze(-1).expand_as(coefficients).float()
        scale = coefficients.abs().amax().clamp_min(torch.finfo(coefficients.dtype).eps)
        coefficients = coefficients / scale
        normalized = coefficients / coefficients.abs().sum(dim=(0, 2), keepdim=True).clamp_min(
            torch.finfo(coefficients.dtype).eps
        )
        self.register_buffer("relation_bias", coefficients.permute(2, 1, 0).contiguous())
        fixed = coefficients if self.graph == "signed_GIN" else normalized
        self.register_buffer("signed_prior", fixed)

        self.type_embedding = nn.Parameter(torch.empty(n_types, hidden))
        nn.init.normal_(self.type_embedding, std=0.1)
        if self.temporal == "flat":
            self.event_projection = nn.Linear(H + 1, hidden)
        elif self.temporal == "tcn":
            self.event_convs = nn.ModuleList([
                nn.Conv1d(1 if dilation == 1 else hidden, hidden, 3, dilation=dilation)
                for dilation in (1, 2, 4)
            ])
        elif self.temporal == "gru":
            self.event_gru = nn.GRU(1, hidden, batch_first=True)
        elif self.temporal == "attention":
            self.event_projection = nn.Linear(1, hidden)
            self.lag_embedding = nn.Parameter(torch.empty(H + 1, hidden))
            nn.init.normal_(self.lag_embedding, std=0.1)
            self.event_attention = nn.MultiheadAttention(
                hidden, num_heads=4 if hidden % 4 == 0 else 1, batch_first=True
            )
        else:
            self.event_decay = nn.Linear(1, hidden)
            self.event_drive = nn.Linear(1, hidden)

        self.node_norm = nn.LayerNorm(hidden)
        self.graph_norm = nn.LayerNorm(hidden)
        self.event_pool = nn.Linear(2 * hidden, hidden)
        if self.graph not in ("static_lowrank", "dynamic_QK", "multiscale_QK"):
            self.lag_value = nn.Linear(hidden, len(LAG_BINS) * hidden, bias=False)
        if self.graph in _ADAPTIVE_GRAPHS or self.graph == "signed_GATv2":
            self.rank = max(4, hidden // 4)
            scales = len(LAG_BINS) if self.graph == "multiscale_QK" else 1
            self.query = nn.Linear(hidden, scales * self.rank, bias=False)
            self.key = nn.Linear(hidden, scales * self.rank, bias=False)
        if self.graph == "signed_SAGE":
            self.graph_update = nn.Linear(2 * hidden, hidden)
        elif self.graph == "signed_GIN":
            self.graph_update = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)
            )
            self.self_weight = nn.Parameter(torch.tensor(0.0))
        elif self.graph == "signed_GATv2":
            self.attention = nn.Linear(self.rank, 1, bias=False)
            self.register_buffer("edge_support", coefficients.abs().sum(dim=-1).T > 0)
        else:
            self.graph_value = nn.Linear(hidden, hidden, bias=False)
            self.prior_strength = nn.Parameter(torch.ones(len(LAG_BINS)))
        if self.graph == "prior_gated":
            self.prior_gate = nn.Linear(hidden, 1)
        if method == "masked_SAGE":
            self.reconstruction = nn.Linear(hidden, H + 1)

    def _encode_days(self, daily):
        if self.temporal == "flat":
            return self.event_projection(daily)
        batch, types, days = daily.shape
        sequences = daily.reshape(batch * types, days, 1)
        if self.temporal == "tcn":
            states = sequences.transpose(1, 2)
            for conv in self.event_convs:
                states = F.gelu(conv(F.pad(states, (2 * conv.dilation[0], 0))))
            return states[..., -1].reshape(batch, types, self.hidden)
        if self.temporal == "gru":
            _, final = self.event_gru(sequences)
            return final.squeeze(0).reshape(batch, types, self.hidden)
        if self.temporal == "attention":
            tokens = self.event_projection(sequences) + self.lag_embedding
            current, _ = self.event_attention(tokens[:, -1:], tokens, tokens, need_weights=False)
            return current.reshape(batch, types, self.hidden)

        # A selective diagonal recurrence with a stable, input-dependent retention.
        keep = self.event_decay(sequences).sigmoid()
        drive = self.event_drive(sequences).tanh()
        state = drive.new_zeros((batch * types, self.hidden))
        for rate, value in zip(keep.unbind(dim=1), drive.unbind(dim=1)):
            state = rate * state + (1 - rate) * value
        return state.reshape(batch, types, self.hidden)

    def _signed_messages(self, state, bins):
        values = self.lag_value(state).unflatten(-1, (len(LAG_BINS), self.hidden))
        values = values * bins.unsqueeze(-1)
        if self.graph != "signed_GATv2":
            return torch.einsum("bslh,sdl->bdh", values, self.signed_prior)

        # Logits are [batch, destination, source], while the saved graph is source-first.
        logits = self.query(state).unsqueeze(2) + self.key(state).unsqueeze(1)
        logits = self.attention(F.leaky_relu(logits, negative_slope=0.2)).squeeze(-1)
        gates = logits.masked_fill(~self.edge_support, torch.finfo(logits.dtype).min).softmax(dim=-1)
        weights = gates.unsqueeze(1) * self.signed_prior.permute(2, 1, 0)
        mass = weights.abs().sum(dim=(1, 3)).clamp_min(torch.finfo(weights.dtype).eps)
        return (weights @ values.transpose(1, 2)).sum(dim=1) / mass.unsqueeze(-1)

    def _adaptive_messages(self, state, daily, bins):
        values = self.graph_value(state)
        if self.method == "temporal_self":
            return values * daily.amax(dim=-1, keepdim=True)
        if self.graph == "multiscale_QK":
            batch, types, _ = state.shape
            scales = len(LAG_BINS)
            queries = self.query(state).reshape(batch, types, scales, self.rank).transpose(1, 2)
            keys = self.key(state).reshape(batch, types, scales, self.rank).transpose(1, 2)
            logits = (queries @ keys.transpose(-1, -2)) / math.sqrt(self.rank)
            prior = self.prior_strength[:, None, None] * self.relation_bias
            messages = (logits + prior).softmax(dim=-1) @ (
                values.unsqueeze(1) * bins.transpose(1, 2).unsqueeze(-1)
            )
            return messages.mean(dim=1)

        adjacency_state = self.type_embedding if self.graph == "static_lowrank" else state
        queries, keys = self.query(adjacency_state), self.key(adjacency_state)
        logits = (queries @ keys.transpose(-1, -2)) / math.sqrt(self.rank)
        prior = torch.einsum("l,lds->ds", self.prior_strength, self.relation_bias) / math.sqrt(len(LAG_BINS))
        active = daily.amax(dim=-1, keepdim=True)
        return (logits + prior).softmax(dim=-1) @ (values * active)

    def encode_events(self, daily):
        """Encode observable event histories using the selected temporal and graph modules."""
        if daily.shape[1:] != (len(self.type_embedding), H + 1):
            raise ValueError(f"Expected [batch, {len(self.type_embedding)}, {H + 1}] daily presence.")
        nodes = self.node_norm(self._encode_days(daily) + self.type_embedding)
        bins = lag_bin_means(daily)
        if self.graph in _ADAPTIVE_GRAPHS:
            messages = self._adaptive_messages(nodes, daily, bins)
            if self.graph == "prior_gated":
                gate = self.prior_gate(nodes).sigmoid()
                messages = gate * self._signed_messages(nodes, bins) + (1 - gate) * messages
        else:
            messages = self._signed_messages(nodes, bins)
            if self.graph == "signed_SAGE":
                messages = F.gelu(self.graph_update(torch.cat((nodes, messages), dim=-1)))
            elif self.graph == "signed_GIN":
                messages = self.graph_update((1 + self.self_weight) * nodes + messages)
        return self.graph_norm(nodes + messages)

    def forward_aux(self, daily):
        """Reconstruct masked event tokens from the supplied masked event tensor."""
        return self.reconstruction(self.encode_events(daily))

    def forward(self, context, daily):
        hidden = self.context(context)
        if self.method != "MLP":
            events = self.encode_events(daily)
            current = daily[..., -1:]
            current_pool = (events * current).sum(dim=1) / current.sum(dim=1).clamp_min(1.0)
            hidden = hidden + self.event_pool(torch.cat((events.mean(dim=1), current_pool), dim=-1))
        # Occurrence, conditional direction, lexicographic valid intervals, log peak.
        return self.head(self.output(hidden))

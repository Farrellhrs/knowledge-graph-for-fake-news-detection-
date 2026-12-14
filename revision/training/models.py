"""
KAPALM model for the revision experiments.

Same architecture and hyper-parameters as KAPALMModel in
full_scale/indomalay/kapalm_training_binary_indomalay_fullscale.py:
  text   : IndoBERT, everything frozen except the last encoder layer; pooler_output
  coarse : 2-layer GAT (8 heads, 768 hidden -> 384) + mean pool + interaction embedding
  fine   : 2-layer GAT (4 heads, 768 hidden -> 192) + attentive graph pooling (8-head
           self-attention over the graph's nodes, Q = K = V = GAT output, then mean and
           Linear), i.e. eq. (4) and (8) of the paper
  fusion : Linear(1344, 768) - ReLU - Dropout(0.3) - Linear(768, 2)

Change from the submitted code: there the attention module was created but never
called (the fine branch was mean pooling + Linear). The revision implements the
attentive pooling the paper describes. The w/o-GP ablation (`use_attentive_pooling
=False`) replaces it with mean pooling + Linear, i.e. the submitted behaviour.

Implementation differences (numerically equivalent):
  * GATs run once per batch on the disjoint union of graphs instead of one graph at
    a time. GAT attention only mixes nodes joined by an edge and pooling is per
    graph, so per-graph outputs are identical; this just removes a Python loop.
  * With a feature cache, the frozen layers are skipped and only the last layer +
    pooler run (see precompute_features.py).

`text_only=True` gives the matched text-only baseline: same encoder, same trainable
layer, same fusion MLP, no graph branches. Its gap to the full model isolates the
contribution of the knowledge graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.utils import to_dense_batch
from transformers import AutoModel


class GraphAttentionNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, heads=8, dropout=0.3):
        super().__init__()
        self.gat1 = GATConv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout, concat=True)
        self.gat2 = GATConv(hidden_dim, output_dim, heads=1, dropout=dropout, concat=False)
        self.dropout_layer = nn.Dropout(dropout)

    def nodes(self, x, edge_index):
        x = F.relu(self.gat1(x, edge_index))
        x = self.dropout_layer(x)
        return self.gat2(x, edge_index)

    def forward(self, x, edge_index, batch, num_graphs):
        return global_mean_pool(self.nodes(x, edge_index), batch, size=num_graphs)


class AttentiveGraphPooling(nn.Module):
    """r = Linear(mean_i MultiHeadSelfAttention(H)_i) per graph (paper eq. 4 and 8).

    Batched: graphs are padded to [num_graphs, max_nodes, d] with a key-padding mask,
    so padding never receives attention and is excluded from the mean. As in the
    original AttentiveGraphPooling.forward, a single-node graph skips attention.
    With attentive=False this is mean pooling + Linear (the w/o-GP ablation).
    """

    def __init__(self, input_dim, hidden_dim, heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(input_dim, num_heads=heads, batch_first=True)
        self.linear = nn.Linear(input_dim, hidden_dim)

    def forward(self, h, batch, num_graphs, attentive=True):
        mean = global_mean_pool(h, batch, size=num_graphs)
        if not attentive:
            return self.linear(mean)
        dense, mask = to_dense_batch(h, batch, batch_size=num_graphs)
        att, _ = self.attention(dense, dense, dense, key_padding_mask=~mask, need_weights=False)
        n = mask.sum(1, keepdim=True)
        pooled = (att * mask.unsqueeze(-1)).sum(1) / n.clamp(min=1)
        pooled = torch.where(n == 1, mean, pooled)
        return self.linear(pooled)


class KAPALM(nn.Module):
    def __init__(self, cfg, use_feature_cache=True):
        super().__init__()
        self.cfg = cfg
        H = cfg["hidden_dim"]
        bert = AutoModel.from_pretrained(cfg["model_name"])
        self.use_feature_cache = use_feature_cache
        if use_feature_cache:
            self.last_layer = bert.encoder.layer[-1]
            self.pooler = bert.pooler
            for p in self.pooler.parameters():
                p.requires_grad = False
            del bert
        else:
            self.bert = bert
            full_ft = cfg.get("full_finetune", False)  # all encoder layers trainable (pilot: replaces the frozen-BERT setup)
            for p in self.bert.parameters():
                p.requires_grad = full_ft
            for p in self.bert.encoder.layer[-1].parameters():
                p.requires_grad = True

        self.text_only = cfg.get("text_only", False)
        self.use_coarse = not self.text_only and cfg.get("use_coarse", True)
        self.use_fine = not self.text_only and cfg.get("use_fine", True)
        self.use_interaction = cfg.get("use_interaction_node", True)
        self.use_attentive_pooling = cfg.get("use_attentive_pooling", True)
        fusion_dim = H
        if self.use_coarse:
            self.coarse_gat = GraphAttentionNetwork(1, H, H // 2, cfg["gat_heads"], cfg["gat_dropout"])
            self.interaction_embedding = nn.Parameter(torch.randn(H // 2)) if self.use_interaction else None
            fusion_dim += H // 2
        if self.use_fine:
            self.fine_gat = GraphAttentionNetwork(1, H, H // 4, cfg["gat_heads"] // 2, cfg["gat_dropout"])
            self.fine_pooling = AttentiveGraphPooling(H // 4, H // 4, heads=cfg.get("pool_heads", 8))
            fusion_dim += H // 4
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, H), nn.ReLU(), nn.Dropout(cfg["classifier_dropout"]),
            nn.Linear(H, cfg["num_labels"]))

    def encode_text(self, batch, amp_dtype=None):
        mask = batch["attention_mask"]
        device_type = mask.device.type
        with torch.autocast(device_type=device_type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            if self.use_feature_cache:
                h = batch["hidden"].float()
                ext = (1.0 - mask[:, None, None, :].to(h.dtype)) * torch.finfo(h.dtype).min
                h = self.last_layer(h, attention_mask=ext)
                h = h[0] if isinstance(h, tuple) else h
                text = self.pooler(h)
            else:
                text = self.bert(input_ids=batch["input_ids"], attention_mask=mask).pooler_output
        return text.float()

    def forward(self, batch, amp_dtype=None):
        text = self.encode_text(batch, amp_dtype)
        B, H, device = text.size(0), self.cfg["hidden_dim"], text.device
        reps = [text]
        if self.use_coarse:
            coarse = torch.zeros(B, H // 2, device=device)
            g = batch.get("coarse")
            if g is not None:
                pooled = self.coarse_gat(g["x"], g["edge_index"], g["batch"], g["num_graphs"])
                if self.interaction_embedding is not None:
                    pooled = pooled + self.interaction_embedding
                coarse = coarse.index_copy(0, g["owner"], pooled)
            reps.append(coarse)
        if self.use_fine:
            fine = torch.zeros(B, H // 4, device=device)
            g = batch.get("fine")
            if g is not None:
                h = self.fine_gat.nodes(g["x"], g["edge_index"])
                pooled = self.fine_pooling(h, g["batch"], g["num_graphs"], self.use_attentive_pooling)
                fine = fine.index_copy(0, g["owner"], pooled)
            reps.append(fine)
        return self.fusion_layer(torch.cat(reps, dim=1))

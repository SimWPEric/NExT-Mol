import torch
from torch import nn


class QFormerLayer(nn.Module):
    """
    Q-Former layer for fusing embeddings from two different modalities
    (text embeddings and SMILES embeddings).
    """

    def __init__(self, hidden_size, num_attention_heads=8, intermediate_size=None):
        super().__init__()
        if intermediate_size is None:
            intermediate_size = hidden_size * 4

        # === Self-Attention for each modality ===
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            batch_first=True,
            dropout=0.0,
        )

        # === Cross-Attention for fusing text & SMILES embeddings ===
        # Text embeddings act as query; SMILES embeddings act as key and value.
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            batch_first=True,
            dropout=0.1,
        )

        # === Feed-Forward Network ===
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
        )

        # === Layer Normalization & Dropout ===
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, smiles_embed, text_embed, attn_mask=None):
        """
        Forward pass for multimodal fusion.

        Args:
            smiles_embed (Tensor): SMILES embedding from MoLLaMA of shape
                [batch_size, seq_len_smiles, hidden_size].
            text_embed (Tensor): Text embedding from T5 of shape
                [batch_size, seq_len_text, hidden_size].
            attn_mask (Tensor, optional): Attention mask.

        Returns:
            Tensor: Fused embedding of shape [batch_size, seq_len_text, hidden_size].
        """

        # === Cross-Attention ===
        # Text acts as query; SMILES as key/value
        attn_out, _ = self.cross_attn(
            query=text_embed,
            key=smiles_embed,
            value=smiles_embed,
            attn_mask=attn_mask,
        )
        attn_out = self.dropout(attn_out)
        text_embed = self.norm1(text_embed + attn_out)

        # === Feed-Forward Network ===
        mlp_out = self.mlp(text_embed)
        mlp_out = self.dropout(mlp_out)
        output = self.norm2(text_embed + mlp_out)

        return output

"""Fixed MedCPT queries with independent image and patient-text attention."""
from __future__ import annotations

import torch
from torch import nn

from btxrd.constants import CLASS_NAMES


class FixedQueryAttention(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.key = nn.Linear(input_dim, 768)
        self.value = nn.Linear(input_dim, 768)
        self.output = nn.Linear(768, 768)
        self.dropout = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(768)

    def forward(self, queries, tokens, mask=None):
        batch, length, _ = tokens.shape
        key = self.key(tokens).reshape(batch, length, 8, 96).transpose(1, 2)
        value = self.value(tokens).reshape(batch, length, 8, 96).transpose(1, 2)
        query = queries.reshape(queries.shape[0], 8, 96).permute(1, 0, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / (96 ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], float('-inf'))
        weights = scores.softmax(-1)
        context = torch.matmul(weights, value).transpose(1, 2).reshape(batch, queries.shape[0], 768)
        return self.norm(queries + self.dropout(self.output(context))), weights


class PropositionGuided(nn.Module):
    def __init__(self, queries, class_to_ids, prop_ids, *, use_text=True, pooling='learned'):
        super().__init__()
        if queries is None or queries.shape != (65, 768) or not torch.isfinite(queries).all():
            raise ValueError('PG requires finite 65x768 cached CLS queries')
        if prop_ids is None or len(prop_ids) != 65 or len(set(prop_ids)) != 65:
            raise ValueError('PG requires 65 unique proposition IDs')
        if pooling not in {'learned', 'mean'}:
            raise ValueError('Invalid PG pooling')
        membership = torch.zeros(8, 65, dtype=torch.bool)
        for c, name in enumerate(CLASS_NAMES):
            ids = class_to_ids[name]
            if not ids or len(set(ids)) != len(ids):
                raise ValueError('Class membership must be nonempty and unique')
            for prop_id in ids:
                membership[c, prop_ids.index(prop_id)] = True
        self.register_buffer('Q', queries.detach().float().clone())
        self.register_buffer('A', membership)
        self.image_attention = FixedQueryAttention(1664)
        self.text_attention = FixedQueryAttention(768) if use_text else None
        dim = 1536 if use_text else 768
        self.scorer = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))
        self.pool = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1)) if pooling == 'learned' else None
        self.class_bias = nn.Parameter(torch.zeros(8))

    def forward(self, image_tokens, text_tokens=None, text_mask=None):
        image, attn_img = self.image_attention(self.Q, image_tokens)
        attn_txt = None
        features = image
        if self.text_attention is not None:
            validate_text(text_tokens, text_mask)
            text, attn_txt = self.text_attention(self.Q, text_tokens.float(), text_mask)
            features = torch.cat((image, text), -1)
        scores = self.scorer(features).squeeze(-1)
        pool_logits = self.pool(features).squeeze(-1) if self.pool is not None else torch.zeros_like(scores)
        alpha = pool_logits[:, None, :].expand(-1, 8, -1).masked_fill(~self.A, float('-inf')).softmax(-1)
        return dict(logits=(alpha * scores[:, None, :]).sum(-1) + self.class_bias,
                    proposition_scores=scores, class_pool_weights=alpha, attn_img=attn_img, attn_txt=attn_txt)


def validate_text(tokens, mask):
    if tokens is None or mask is None or tokens.ndim != 3 or tokens.shape[-1] != 768:
        raise ValueError('Patient tokens must have shape BxLx768')
    if mask.dtype != torch.bool or mask.shape != tokens.shape[:2] or not mask.any(-1).all():
        raise ValueError('Patient mask must be boolean, aligned and nonempty')
    if not torch.isfinite(tokens).all():
        raise ValueError('Patient tokens must be finite')


class TokenAttentionHead(nn.Module):
    """Class-query attention over projected image and patient-text tokens."""
    def __init__(self, num_classes: int):
        super().__init__()
        if num_classes < 1:
            raise ValueError('num_classes must be positive')
        self.image = nn.Sequential(nn.Linear(1664, 768), nn.LayerNorm(768))
        self.text = nn.Sequential(nn.Linear(768, 768), nn.LayerNorm(768))
        self.type_embedding = nn.Parameter(torch.zeros(2, 768))
        self.class_embedding = nn.Parameter(torch.empty(num_classes, 768))
        nn.init.normal_(self.class_embedding, mean=0., std=.02)
        self.attention = nn.MultiheadAttention(768, 8, dropout=.1, batch_first=True)
        self.dropout = nn.Dropout(.1)
        self.norm = nn.LayerNorm(768)
        self.classifier = nn.Linear(768, 1)

    def forward(self, image_tokens, text_tokens, text_mask):
        validate_text(text_tokens, text_mask)
        if (image_tokens.ndim != 3 or image_tokens.shape[-1] != 1664
                or image_tokens.shape[0] != text_tokens.shape[0]):
            raise ValueError('Image tokens must have shape BxNx1664 and match the patient batch')
        if not torch.isfinite(image_tokens).all():
            raise ValueError('Image tokens must be finite')
        visual = self.image(image_tokens) + self.type_embedding[0]
        text = self.text(text_tokens.float()) + self.type_embedding[1]
        tokens = torch.cat((visual, text), dim=1)
        image_mask = torch.zeros(image_tokens.shape[:2], dtype=torch.bool, device=text_mask.device)
        padding_mask = torch.cat((image_mask, ~text_mask), dim=1)
        queries = self.class_embedding.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        attended, weights = self.attention(
            queries, tokens, tokens, key_padding_mask=padding_mask,
            need_weights=True, average_attn_weights=True)
        hidden = self.norm(queries + self.dropout(attended))
        return {'logits': self.classifier(hidden).squeeze(-1), 'diag_attn': weights}


class ImageTextConcat(nn.Module):
    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256))
        self.classifier = nn.Linear(1920, num_classes)

    def forward(self, image, tokens, mask):
        validate_text(tokens, mask)
        pooled = (tokens.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return {'logits': self.classifier(torch.cat((image, self.text(pooled)), -1))}


class CSRAImageTextConcat(ImageTextConcat):
    """Class-specific residual attention over the image tokens."""
    def __init__(self, num_classes: int = 8, *, lam: float = .1, temperature: float = 1.):
        super().__init__(num_classes)
        self.lam = lam
        self.temperature = temperature

    def forward(self, image_tokens, tokens, mask):
        validate_text(tokens, mask)
        if (image_tokens.ndim != 3 or image_tokens.shape[-1] != 1664
                or image_tokens.shape[0] != tokens.shape[0]):
            raise ValueError('Image tokens must have shape BxNx1664 and match the patient batch')
        pooled = (tokens.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        image = image_tokens.mean(dim=1)
        base = self.classifier(torch.cat((image, self.text(pooled)), dim=-1))
        image_weight = self.classifier.weight[:, :1664]
        scores = torch.einsum('cd,bnd->bcn', image_weight, image_tokens)
        attention = (self.temperature * scores).softmax(dim=-1)
        attention_logits = (attention * scores).sum(dim=-1)
        return {
            'logits': base + self.lam * attention_logits,
            'diag_attn': attention,
        }


class KnowledgeCSRAImageTextConcat(ImageTextConcat):
    """Class-specific image attention guided by fixed literature queries."""
    def __init__(self, queries, membership, *, lam: float = .1, temperature: float = 1.):
        super().__init__(membership.shape[0])
        n_lit = membership.shape[1]
        class_queries = torch.stack([
            queries[:n_lit][row].mean(dim=0) for row in membership
        ])
        self.register_buffer('class_queries', class_queries.detach().clone())
        self.projection = nn.Linear(768, 1664)
        self.lam = lam
        self.temperature = temperature

    def forward(self, image_tokens, tokens, mask):
        validate_text(tokens, mask)
        if (image_tokens.ndim != 3 or image_tokens.shape[-1] != 1664
                or image_tokens.shape[0] != tokens.shape[0]):
            raise ValueError('Image tokens must have shape BxNx1664 and match the patient batch')
        base = super().forward(image_tokens.mean(dim=1), tokens, mask)['logits']
        query = self.projection(self.class_queries)
        guidance = torch.einsum('cd,bnd->bcn', query, image_tokens) / (1664 ** .5)
        attention = (self.temperature * guidance).softmax(dim=-1)
        scores = torch.einsum('cd,bnd->bcn', self.classifier.weight[:, :1664], image_tokens)
        return {
            'logits': base + self.lam * (attention * scores).sum(dim=-1),
            'diag_attn': attention,
        }


class ECAGapImageTextConcat(ImageTextConcat):
    """ECA channel gating applied after global average pooling."""
    def __init__(self, num_classes: int = 8, kernel_size: int = 5):
        super().__init__(num_classes)
        self.eca = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, image, tokens, mask):
        validate_text(tokens, mask)
        # For a channel-constant ECA gate, applying ECA before GAP is identical:
        # E[x_c * gate_c] = E[x_c] * gate_c, because the gate is fixed across pixels.
        gate = torch.sigmoid(self.eca(image.unsqueeze(1))).squeeze(1)
        pooled = (tokens.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return {'logits': self.classifier(torch.cat((image * gate, self.text(pooled)), -1))}
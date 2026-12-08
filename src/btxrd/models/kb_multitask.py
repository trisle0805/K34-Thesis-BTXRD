"""Independent proposition supervision alongside the unchanged K0 diagnosis head."""
import torch
from torch import nn
from btxrd.constants import CLASS_NAMES
from btxrd.datasets import get_dataset_spec
from btxrd.models.proposition_guided import FixedQueryAttention, validate_text


NORMAL_INDEX = next(i for i, name in enumerate(CLASS_NAMES) if name.lower() == 'normal')


class JointFixedQueryAttention(nn.Module):
    """One fixed-query attention over concatenated image and text tokens."""
    def __init__(self):
        super().__init__()
        self.image_key = nn.Linear(1664, 768)
        self.image_value = nn.Linear(1664, 768)
        self.text_key = nn.Linear(768, 768)
        self.text_value = nn.Linear(768, 768)
        self.output = nn.Linear(768, 768)
        self.dropout = nn.Dropout(.1)
        self.norm = nn.LayerNorm(768)

    def forward(self, queries, image, tokens, mask, image_only_rows=None):
        validate_text(tokens, mask)
        if image_only_rows is not None:
            if (image_only_rows.dtype != torch.bool
                    or image_only_rows.shape != (queries.shape[0],)):
                raise ValueError('image_only_rows must be a boolean tensor aligned to queries')
        batch, image_length, _ = image.shape
        length = image_length + tokens.shape[1]
        key = torch.cat((self.image_key(image), self.text_key(tokens.float())), dim=1)
        value = torch.cat((self.image_value(image), self.text_value(tokens.float())), dim=1)
        key = key.reshape(batch, length, 8, 96).transpose(1, 2)
        value = value.reshape(batch, length, 8, 96).transpose(1, 2)
        query = queries.reshape(queries.shape[0], 8, 96).permute(1, 0, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / (96 ** .5)
        padding = torch.cat((torch.zeros(batch, image_length, dtype=torch.bool, device=mask.device),
                             ~mask), dim=1)
        scores = scores.masked_fill(padding[:, None, None, :], float('-inf'))
        if image_only_rows is not None:
            text_columns = torch.cat((
                torch.zeros(image_length, dtype=torch.bool, device=image_only_rows.device),
                torch.ones(tokens.shape[1], dtype=torch.bool, device=image_only_rows.device),
            ))
            image_only = image_only_rows[:, None] & text_columns[None, :]
            scores = scores.masked_fill(image_only[None, None, :, :], float('-inf'))
        weights = scores.softmax(-1)
        context = torch.matmul(weights, value).transpose(1, 2).reshape(batch, queries.shape[0], 768)
        output = self.norm(queries + self.dropout(self.output(context)))
        return output, weights[..., :image_length], weights[..., image_length:]


def kb_class_scores(scores, membership):
    """Float32 log-mean-exp over each class's (possibly shared) propositions."""
    values = scores[:, :membership.shape[1]].float().unsqueeze(1)
    return values.masked_fill(~membership.unsqueeze(0), -torch.inf).logsumexp(-1) - membership.sum(-1).float().log()

def train_location_mask(dataset, dataset_name=None):
    """Fit only on the training dataset, never validation or prediction rows."""
    if dataset_name is None:
        names = tuple(getattr(dataset, 'class_to_index', {}))
        dataset_name = 'mimic9' if names == get_dataset_spec('mimic9').class_names else 'btxrd'
    spec = get_dataset_spec(dataset_name)
    frame = dataset.frame
    if spec.normal_class is None:
        from btxrd.data.locations import location_train_mask
        return location_train_mask(dataset.locations, frame[dataset.columns['image_id']].astype(str), spec.name)
    tumor = frame[dataset.columns['label']].ne(CLASS_NAMES[NORMAL_INDEX])
    values = [dataset.locations[item] for item in frame.loc[tumor, dataset.columns['image_id']].astype(str)]
    return torch.stack(values).sum(0).gt(0) if values else torch.zeros(len(spec.location_ids), dtype=torch.bool)


class PropositionBranch(nn.Module):
    def __init__(self, queries, class_to_ids, ids, *, dataset='btxrd', aux_image_only=False,
                 evidence_kv='separate'):
        super().__init__()
        spec = get_dataset_spec(dataset)
        self.n_aux = len(spec.location_ids)
        if queries is None or queries.ndim != 2 or queries.shape[1] != 768 or not torch.isfinite(queries).all():
            raise ValueError('kb_multitask requires finite Nx768 queries')
        self.n_lit = queries.shape[0] - self.n_aux
        if self.n_lit <= 0:
            raise ValueError('Invalid number of literature queries')
        if ids is None or len(ids) != queries.shape[0] or len(set(ids)) != len(ids):
            raise ValueError('Expected unique IDs for every proposition')
        if tuple(ids[self.n_lit:]) != spec.location_ids:
            raise ValueError('Auxiliary proposition IDs must match the dataset contract')
        if class_to_ids is None or any(name not in class_to_ids for name in spec.class_names):
            raise ValueError('Every class requires a literature mapping')
        self.normal_index = spec.class_names.index(spec.normal_class) if spec.normal_class is not None else None
        self.register_buffer('Q', queries.detach().float().clone())
        self.register_buffer('membership', torch.tensor([
            [item in class_to_ids[name] for item in ids[:self.n_lit]] for name in spec.class_names
        ], dtype=torch.bool))
        if not self.membership.any(1).all():
            raise ValueError('Every class requires at least one literature proposition')
        self.register_buffer('location_mask', torch.zeros(self.n_aux, dtype=torch.bool))
        self.evidence_kv = evidence_kv
        if evidence_kv == 'separate':
            self.image_attention = FixedQueryAttention(1664)
            self.text_attention = FixedQueryAttention(768)
            scorer_dim = 1536
        elif evidence_kv == 'joint':
            self.joint_attention = JointFixedQueryAttention()
            scorer_dim = 768
        else:
            raise ValueError('Invalid evidence_kv')
        self.scorer = nn.Sequential(nn.Linear(scorer_dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))
        if aux_image_only:
            self.aux_scorer = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))

    def forward(self, image, tokens, mask):
        validate_text(tokens, mask)
        if self.evidence_kv == 'joint':
            image_only_rows = (torch.tensor(
                [False] * self.n_lit + [True] * self.n_aux,
                dtype=torch.bool, device=self.Q.device) if hasattr(self, 'aux_scorer') else None)
            features, attn_img, attn_txt = self.joint_attention(
                self.Q, image, tokens, mask, image_only_rows)
            if hasattr(self, 'aux_scorer'):
                lit_scores = self.scorer(features[:, :self.n_lit]).squeeze(-1)
                aux_scores = self.aux_scorer(features[:, self.n_lit:]).squeeze(-1)
                scores = torch.cat((lit_scores, aux_scores), dim=1)
            else:
                scores = self.scorer(features).squeeze(-1)
        else:
            visual, attn_img = self.image_attention(self.Q, image)
            text, attn_txt = self.text_attention(self.Q, tokens.float(), mask)
            if hasattr(self, 'aux_scorer'):
                lit_scores = self.scorer(torch.cat((visual[:, :self.n_lit], text[:, :self.n_lit]), -1)).squeeze(-1)
                aux_scores = self.aux_scorer(visual[:, self.n_lit:]).squeeze(-1)
                scores = torch.cat((lit_scores, aux_scores), dim=1)
            else:
                scores = self.scorer(torch.cat((visual, text), -1)).squeeze(-1)
        return dict(proposition_scores=scores, kb_class_scores=kb_class_scores(scores, self.membership),
                attn_img=attn_img, attn_txt=attn_txt)


def multitask_loss(output, labels, branch, locations, cfg):
    from torch.nn import functional as F
    logits = output['logits']
    ce = F.cross_entropy(logits, labels)
    zero = logits.new_zeros(())
    lit = F.cross_entropy(output['kb_class_scores'], labels) if cfg.lit_weight else zero
    normal_index = getattr(branch, 'normal_index', NORMAL_INDEX)
    tumor = labels != normal_index if normal_index is not None else torch.ones_like(labels, dtype=torch.bool)
    loc = zero
    if cfg.loc_weight and tumor.any() and branch.location_mask.any():
        n_lit = getattr(branch, 'n_lit', 65)
        loc_scores = output['proposition_scores'][tumor, n_lit:][:, branch.location_mask].float()
        targets = locations[tumor][:, branch.location_mask].float()
        observed = torch.isfinite(targets)
        if observed.any():
            loc = F.binary_cross_entropy_with_logits(loc_scores[observed], targets[observed])
    total = ce
    if cfg.lit_weight:
        total = total + cfg.lit_weight * lit
    if cfg.loc_weight:
        total = total + cfg.loc_weight * loc
    return total, dict(loss_kb=lit, loss_bce_loc=loc)
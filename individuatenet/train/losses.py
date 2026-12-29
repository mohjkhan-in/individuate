"""Reward for training IndividuateNet:  U(T) - fluency penalty.

The generator maximises identity information while penalising mutable-attribute
leakage and preserving fluency:

    max_phi  I_hat(T;Y) - lambda * I_hat(T;A) - beta * D_fluency(q_phi).

`IndividuationReward` scores a batch of generated captions (as embeddings +
token log-probs) and returns the per-sample reward used by REINFORCE, plus its
components for logging. Torch imported at top (cluster-only module).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RewardWeights:
    lambda_attr: float = 1.0
    beta_fluency: float = 0.1
    temperature: float = 0.07
    attr_bce_cap: float = 1.0  # upper bound on the per-attr leakage penalty
    propnoun_weight: float = 0.0  # grounding penalty on named-entity/digit tokens (0 = off)
    ground_weight: float = 0.0  # positive CLIP grounding reward cos(text, own image) (0 = off)
    rep_weight: float = 0.0  # penalty on degenerate repetition / looping (0 = off)
    offtopic_weight: float = 0.0  # penalty on off-topic persona / explicit words (0 = off)
    face_weight: float = 0.0  # positive reward for on-face descriptive vocabulary (0 = off)
    # Constrained form: max reward s.t. E[BCE(a|t)] >= attr_bce_target. When
    # dual_lr > 0, lambda_attr is the Lagrange multiplier, adapted by projected
    # dual ascent (see GeneratorTrainer._dual_update) instead of being hand-tuned.
    dual_lr: float = 0.0  # 0 = fixed lambda_attr (original behaviour)
    attr_bce_target: float = 0.5  # min mean capped-BCE (<= attr_bce_cap)
    lambda_max: float = 5.0  # projection upper bound on the multiplier

class IndividuationReward:
    def __init__(self, weights: RewardWeights):
        self.w = weights

    def identity_term(self, text_emb: torch.Tensor, id_anchor: torch.Tensor) -> torch.Tensor:
        """Per-sample InfoNCE-style identity alignment (proxy for I(T;Y))."""
        t = torch.nn.functional.normalize(text_emb, dim=-1)
        y = torch.nn.functional.normalize(id_anchor, dim=-1)
        logits = (t @ y.T) / self.w.temperature
        logp = torch.log_softmax(logits, dim=-1)
        return logp.diag()  # log p(correct identity | caption)

    def attribute_term(self, text_emb: torch.Tensor, attr_pred, attr_true) -> torch.Tensor:
        """Per-sample attribute-leakage penalty (proxy for I(T;A)).

        `attr_pred` is q(a|t) from a frozen CLUB net; higher predictability of
        mutable attributes from the caption -> larger penalty.
        """
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            attr_pred, attr_true, reduction="none"
        ).mean(dim=-1)
        # Bound the penalty: at chance q(a|t) gives ~log 2 nats/attr, so capping
        # near that stops the policy from "winning" reward by emitting
        # out-of-distribution text that merely breaks q(a|t) (reward hacking).
        bce = bce.clamp(max=self.w.attr_bce_cap)
        # low BCE (attributes predictable) => high leakage => negative reward
        return -bce

    def fluency_term(self, base_logprob: torch.Tensor, policy_logprob: torch.Tensor):
        """KL-to-base surrogate: penalise drifting from the base LM."""
        return -(policy_logprob - base_logprob)

    def grounding_term(self, propnoun_counts: torch.Tensor) -> torch.Tensor:
        """Per-sample grounding penalty (proxy for confabulated named entities).

        `propnoun_counts` is the number of mid-sentence capitalised / digit-
        bearing tokens in the caption (invented names, places, ages, dates).
        These let the policy reward-hack by emitting a unique fictional persona
        per identity -- fluent but not a facial description. Returned negative so
        it lowers reward; defaults to no-op when propnoun_weight == 0.
        """
        return -propnoun_counts

    def visual_grounding_term(
        self, text_emb: torch.Tensor, id_anchor: torch.Tensor
    ) -> torch.Tensor:
        """Per-sample ABSOLUTE visual grounding reward (proxy for descriptiveness).

        Cosine between the caption embedding and the identity's own mean image
        embedding, both in the frozen CLIP space. Unlike `identity_term` (a
        *relative* InfoNCE softmax that a unique-but-ungrounded persona can win),
        this rewards captions that literally match the face's visual content, so
        it pulls generation toward describable attributes rather than cheap
        discriminative filler. No-op when ground_weight == 0.
        """
        t = torch.nn.functional.normalize(text_emb, dim=-1)
        y = torch.nn.functional.normalize(id_anchor, dim=-1)
        return (t * y).sum(dim=-1)  # cos(text, own image)

    def repetition_term(self, rep_fracs: torch.Tensor) -> torch.Tensor:
        """Per-sample penalty on degenerate repetition/looping (0 = clean text).

        ``rep_fracs`` in [0, 1] is the fraction of repeated unigrams/bigrams in
        the caption. Greedy decoding of the prefix-tuned LM loops ("beautiful
        ... beautiful ...", "passionate and passionate"), which inflates the
        InfoNCE/grounding terms with filler; returned negative so looping lowers
        reward. No-op when rep_weight == 0.
        """
        return -rep_fracs

    def offtopic_term(self, offtopic_counts: torch.Tensor) -> torch.Tensor:
        """Per-sample penalty on off-topic persona / explicit words (0 = on-face).

        Counts biographical-filler and explicit tokens the grounding reward can
        hack toward ("actress", "musician", or CLIP's explicit-text subspace);
        returned negative so they lower reward. No-op when offtopic_weight == 0.
        """
        return -offtopic_counts

    def face_term(self, face_counts: torch.Tensor) -> torch.Tensor:
        """Per-sample POSITIVE reward for on-face descriptive vocabulary.

        Blacklisting personas is whack-a-mole: the policy keeps finding new
        off-topic modes (showbiz -> sports -> politics). This term rewards the
        caption for *using* facial-description words (hair, eyes, beard, nose,
        smile, cheeks, jaw, skin, eyebrows...), a bounded positive pull toward
        describing the face itself. Returned positive so more facial content
        raises reward. No-op when face_weight == 0.
        """
        return face_counts

    def __call__(
        self,
        text_emb: torch.Tensor,
        id_anchor: torch.Tensor,
        attr_pred: torch.Tensor,
        attr_true: torch.Tensor,
        base_logprob: torch.Tensor,
        policy_logprob: torch.Tensor,
        propnoun_counts: torch.Tensor | None = None,
        rep_fracs: torch.Tensor | None = None,
        offtopic_counts: torch.Tensor | None = None,
        face_counts: torch.Tensor | None = None,
    ):
        i_ty = self.identity_term(text_emb, id_anchor)
        i_ta = self.attribute_term(text_emb, attr_pred, attr_true)
        flu = self.fluency_term(base_logprob, policy_logprob)
        # attribute_term (= -BCE) INCREASES with I(T;A): low BCE means the
        # attributes are predictable from the caption => high leakage => larger
        # i_ta. Subtract it so the generator is pushed to *reduce* leakage.
        reward = i_ty - self.w.lambda_attr * i_ta + self.w.beta_fluency * flu
        ground = torch.zeros_like(i_ty)
        if self.w.propnoun_weight and propnoun_counts is not None:
            ground = self.grounding_term(propnoun_counts.to(i_ty))
            reward = reward + self.w.propnoun_weight * ground
        vground = torch.zeros_like(i_ty)
        if self.w.ground_weight:
            vground = self.visual_grounding_term(text_emb, id_anchor)
            reward = reward + self.w.ground_weight * vground
        rep = torch.zeros_like(i_ty)
        if self.w.rep_weight and rep_fracs is not None:
            rep = self.repetition_term(rep_fracs.to(i_ty))
            reward = reward + self.w.rep_weight * rep
        offtopic = torch.zeros_like(i_ty)
        if self.w.offtopic_weight and offtopic_counts is not None:
            offtopic = self.offtopic_term(offtopic_counts.to(i_ty))
            reward = reward + self.w.offtopic_weight * offtopic
        face = torch.zeros_like(i_ty)
        if self.w.face_weight and face_counts is not None:
            face = self.face_term(face_counts.to(i_ty))
            reward = reward + self.w.face_weight * face
        components = {
            "i_ty": i_ty.mean().item(),
            "i_ta": (-i_ta).mean().item(),
            "fluency": flu.mean().item(),
            "propnoun": (-ground).mean().item(),
            "ground": vground.mean().item(),
            "rep": (-rep).mean().item(),
            "offtopic": (-offtopic).mean().item(),
            "face": face.mean().item(),
            "reward": reward.mean().item(),
        }
        return reward, components

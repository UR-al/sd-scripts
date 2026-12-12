"""Protect the original vocabulary while training new token rows in SD, SDXL and XTI."""

import torch


class EmbeddingUpdates:
    """The tokenizer adds one contiguous suffix per encoder. Only those rows should affect clipping."""

    def __init__(self, accelerator, text_encoders, token_ids):
        self.accelerator = accelerator
        self.weights = [accelerator.unwrap_model(model).get_input_embeddings().weight for model in text_encoders]
        if len(token_ids) != len(self.weights) or any(
            not ids or ids[0] < 0 or list(ids) != list(range(ids[0], len(weight)))
            for ids, weight in zip(token_ids, self.weights)
        ):
            raise ValueError("Textual inversion tokens must form a contiguous suffix on each encoder")
        self.frozen = [weight[:ids[0]].detach().clone() for ids, weight in zip(token_ids, self.weights)]

    @torch.no_grad()
    def clip(self, max_norm):
        if not self.accelerator.sync_gradients:
            return
        for weight, original in zip(self.weights, self.frozen):
            if weight.grad is not None:
                weight.grad[:len(original)].zero_()
        if max_norm:
            self.accelerator.clip_grad_norm_(self.weights, max_norm)

    @torch.no_grad()
    def restore(self):
        # AdamW and similar optimizers can decay rows with a zero gradient. Nothing changed on a micro-step.
        if self.accelerator.sync_gradients:
            self.restore_frozen()

    @torch.no_grad()
    def restore_frozen(self):
        # Schedule-free train/eval swaps also touch the entire embedding matrix.
        for weight, original in zip(self.weights, self.frozen):
            weight[:len(original)].copy_(original)

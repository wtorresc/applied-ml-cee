"""Load and run the greedy decoders used in the language and tool experiments."""

from typing import Protocol, runtime_checkable

import torch
import transformers

from common import prepare_model


def prepare_decoder(model: object, device: torch.device) -> transformers.PreTrainedModel:
    """Check a loaded decoder before moving its weights to the experiment device."""
    if not isinstance(model, transformers.PreTrainedModel) or not isinstance(
        model, transformers.GenerationMixin
    ):
        raise TypeError("expected a pretrained model capable of text generation")
    prepare_model(model, device)
    return model


@runtime_checkable
class TextGenerator(Protocol):
    """The generation method shared by the two causal models."""

    def generate(self, **kwargs: object) -> object:
        """Generate tokens from a batch of encoded inputs and decoding options."""
        ...


def generate_tokens(
    model: object, enc: transformers.BatchEncoding, **settings: object
) -> list[int]:
    """Greedily continue one prompt and strip its input tokens."""
    if not isinstance(model, TextGenerator):
        raise TypeError("expected a model that supports generation")
    prompt = enc["input_ids"]
    if prompt.ndim != 2 or prompt.shape[0] != 1 or not prompt.shape[1]:
        raise ValueError("expected one nonempty prompt")
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, **settings)
    if not isinstance(out, torch.Tensor) or out.ndim != 2 or len(out) != 1:
        raise RuntimeError("expected one generated sequence")
    if out.dtype not in (torch.int32, torch.int64) or not torch.equal(
        out[:, : prompt.shape[1]], prompt
    ):
        raise RuntimeError("expected token IDs beginning with the input prompt")
    new = out[0, prompt.shape[1] :].tolist()
    if not new:
        raise RuntimeError("the model returned no answer tokens")
    return new

"""Whether a Hugging Face model can be loaded from the disk alone."""

from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import HFValidationError

# What the reranker and the reader load. All five, because a download cut short may miss only the last.
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def is_downloaded(model_name: str) -> bool:
    """Whether the model is here whole, so that loading it need not ask the network about every file.

    Those questions took about 3 s of each start. A model with other files is not
    recognised, and is loaded asking, as is one given as a folder.
    """
    try:
        return all(isinstance(try_to_load_from_cache(model_name, file), str) for file in FILES)
    except HFValidationError:  # a folder's path
        return False

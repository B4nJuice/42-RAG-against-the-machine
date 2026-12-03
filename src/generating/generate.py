"""Answer generation with a causal language model."""

from typing import Any, cast

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
)
from transformers.tokenization_utils_base import (
    BatchEncoding,
    PreTrainedTokenizerBase,
)

from src.chunking.chunk import Chunk
from src.errors.unsupported_device_error import UnsupportedDeviceError
from src.utils.defaults import DefaultModel, DefaultLimit


class Generator:
    """Generate answers and query rephrasings with a Hugging Face model.

    Parameters
    ----------
    model_name : str, default DefaultModel.GENERATOR
        Hugging Face identifier of the causal language model.
    models_dir : str or None, default None
        Folder where models are downloaded. Uses the Hugging Face cache
        when None.
    device : str, default "auto"
        Device map passed to ``from_pretrained``.
    max_new_tokens : int, default DefaultLimit.MAX_NEW_TOKENS
        Maximum number of tokens generated per call.

    Attributes
    ----------
    model_name : str
        Identifier of the loaded model.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the model.
    model : PreTrainedModel
        Loaded causal language model.
    max_new_tokens : int
        Maximum number of tokens generated per call.
    query_cache : dict[int, str]
        Answers already generated, by hash of query and chunks.
    """

    model_name: str
    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel
    max_new_tokens: int
    query_cache: dict[int, str]

    def __init__(
                self,
                model_name: str = DefaultModel.GENERATOR.value,
                models_dir: str | None = None,
                device: str = "auto",
                max_new_tokens: int = DefaultLimit.MAX_NEW_TOKENS.value
            ) -> None:
        """Load the tokenizer and the model."""
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=models_dir
            )
        self.model =\
            AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=device,
                dtype="auto",
                cache_dir=models_dir
            )
        self.query_cache = {}

    def _call(self, messages: list[dict[str, str]]) -> str:
        """Run greedy generation on a chat conversation.

        Parameters
        ----------
        messages : list[dict[str, str]]
            Chat messages, each with a ``role`` and a ``content`` key.

        Returns
        -------
        str
            Generated text, without the prompt and special tokens.

        Raises
        ------
        UnsupportedDeviceError
            If the chat template does not return a ``BatchEncoding``.
        """
        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )

        if not isinstance(inputs, BatchEncoding):
            raise UnsupportedDeviceError(str(self.model.device))

        inputs = inputs.to(self.model.device)

        generate: Any = cast(Any, self.model.generate)
        outputs = generate(
            inputs.input_ids,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )

        input_length = inputs["input_ids"].shape[-1]

        answer: str | list[str] = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        )

        return "".join(answer)

    def answer(self, query: str, chunks: list[Chunk]) -> str:
        """Answer a question using retrieved chunks as context.

        The prompt contains a system instruction asking for plain text,
        two few-shot examples, then the chunks and the question. Answers
        are cached by query and chunks.

        Parameters
        ----------
        query : str
            Question to answer.
        chunks : list[Chunk]
            Chunks given to the model as context.

        Returns
        -------
        str
            Generated answer.
        """
        key = hash((query, hash(tuple(chunks))))

        if self.query_cache.get(key):
            return self.query_cache[key]

        context = "\n\n".join(c.content for c in chunks)

        examples = [
            ("Where can I find information about using generative models \
in vLLM?", "Information about using generative models in vLLM can be found \
on the generative models page, as referenced in the supported models \
documentation."),
            ("What conditions must be met for vLLM's ModelRunner to use CUDA \
graphs instead of the regular model?", "Two conditions must be met: \
`prefill_meta` must be `None` and \
`decode_meta.use_cuda_graph` must be `True`. When both conditions are \
satisfied, the ModelRunner uses `self.graph_runners[virtual_engine]` \
instead of `self.model`."),
                ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "Provide direct instructions or explanations."
                    "Never use markdown, "
                    "never use code blocks, never use formatting symbols. "
                    "Answer in plain text only."
                ),
            }
        ]
        for q, a in examples:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})

        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{query}",
            }
        )

        answer = self._call(messages)

        self.query_cache[key] = answer

        return answer

    def rephrase(self, query: str) -> str:
        """Rephrase a query with synonyms and different wording.

        Parameters
        ----------
        query : str
            Query to rephrase.

        Returns
        -------
        str
            One rephrased query.
        """
        messages = [
            {
                "role": "system",
                "content": "Rephrase the user's query using synonyms and "
                "different wording. "
                "Return exactly one rephrased query. "
            },
            {
                "role": "user",
                "content": f"""
                query:
                {query}
                """
            }
        ]

        rephrased_query: str = self._call(messages).strip()

        return rephrased_query

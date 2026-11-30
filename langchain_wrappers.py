"""
LangChain wrappers: the "LLM pipeline" layer. Every request in the benchmark goes through here.

--- Concept: what the LangChain LLM wrapper does, and why it is useful ---
LangChain's `LLM` base class defines one interface for any text model: llm.invoke(prompt) returns
the full answer and llm.stream(prompt) yields it piece by piece. A subclass only fills in `_call`
(full answer) and `_stream` (pieces). With both backends wrapped this way, benchmark.py has a
single code path for all four configs, and the same objects plug into any LangChain chain
(prompt templates, output parsers, ...) without touching the backend code.

The two classes below are almost identical on purpose: each is a thin adapter from LangChain's
interface to one backend's generate()/stream() methods.
"""

from typing import Any

from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk


class HFLangChainLLM(LLM):
    # LangChain classes are pydantic models, so their settings are declared as fields.
    backend: Any  # a backends.hf_backend.HFBackend
    max_new_tokens: int = 64

    @property
    def _llm_type(self) -> str:
        return "hf-transformers"

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs) -> str:
        if stop:
            raise ValueError("Stop sequences are not supported; the benchmark generates a fixed length.")
        return self.backend.generate(prompt, self.max_new_tokens)

    def _stream(self, prompt: str, stop=None, run_manager=None, **kwargs):
        if stop:
            raise ValueError("Stop sequences are not supported; the benchmark generates a fixed length.")
        for text in self.backend.stream(prompt, self.max_new_tokens):
            chunk = GenerationChunk(text=text)
            # Let LangChain callbacks (loggers, tracers) see each new piece as it arrives.
            if run_manager is not None:
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk


class LlamaCppLangChainLLM(LLM):
    backend: Any  # a backends.llamacpp_backend.LlamaCppBackend
    max_new_tokens: int = 64

    @property
    def _llm_type(self) -> str:
        return "llama-cpp"

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs) -> str:
        if stop:
            raise ValueError("Stop sequences are not supported; the benchmark generates a fixed length.")
        return self.backend.generate(prompt, self.max_new_tokens)

    def _stream(self, prompt: str, stop=None, run_manager=None, **kwargs):
        if stop:
            raise ValueError("Stop sequences are not supported; the benchmark generates a fixed length.")
        for text in self.backend.stream(prompt, self.max_new_tokens):
            chunk = GenerationChunk(text=text)
            if run_manager is not None:
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk


class VLLMLangChainLLM(LLM):
    # GPU backend, used only by run_vllm_colab.py / the Colab notebook. No _stream: the vLLM
    # backend does not stream, so LangChain's .stream() would just return the whole answer.
    backend: Any  # a backends.vllm_backend.VLLMBackend
    max_new_tokens: int = 64

    @property
    def _llm_type(self) -> str:
        return "vllm"

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs) -> str:
        if stop:
            raise ValueError("Stop sequences are not supported; the benchmark generates a fixed length.")
        # The backend returns text + token count + timing; LangChain's LLM interface returns text only.
        return self.backend.generate(prompt, self.max_new_tokens)["text"]

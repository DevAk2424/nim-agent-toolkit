# NeMo Agent Toolkit

The NeMo Agent Toolkit is NVIDIA's toolkit for building AI agents. It
ships as the `nvidia-nat` package on PyPI and provides the `nat` CLI.

Install it with:

    pip install nvidia-nat

The toolkit does not require a GPU to run. Tools are registered as
functions with `@register_function` and a `FunctionBaseConfig`
subclass; LLM providers are registered with `@register_llm_provider`.
This agent's NIM provider is `NIMModelConfig` (name "nim") from
`nat.llm.nim_llm`, and its tools are registered the same way.

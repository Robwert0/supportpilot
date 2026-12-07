from importlib.util import find_spec

collect_ignore: list[str] = []

if any(find_spec(module) is None for module in ("bitsandbytes", "vllm")):
    collect_ignore.append("test_serving_env.py")

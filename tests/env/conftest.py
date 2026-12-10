from importlib.util import find_spec

collect_ignore: list[str] = []

if any(find_spec(module) is None for module in ("bitsandbytes", "vllm")):
    collect_ignore.extend(["test_serving_env.py", "test_teacher_env.py"])

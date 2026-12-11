import argparse
from pathlib import Path

from vllm import LLM, SamplingParams

from supportpilot import config
from supportpilot.helpcentre.articles import build_article_messages, render_article
from supportpilot.helpcentre.outline import load_outline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cut_off: list[str] = []
    facts = config.BANK_FACTS_PATH.read_text(encoding="utf-8")
    outline = load_outline(config.OUTLINE_PATH)

    todo = [spec for spec in outline if not Path.exists(config.ARTICLES_DIR / f"{spec.id}.md")]
    if args.limit is not None:
        todo = todo[: args.limit]

    convos = [build_article_messages(spec, facts) for spec in todo]
    print(f"{len(todo)} of {len(outline)} to generate")
    if todo:
        llm = LLM(
            model=config.TEACHER_MODEL,
            gpu_memory_utilization=config.TEACHER.gpu_memory_utilization,
            max_model_len=config.TEACHER.max_model_len,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        outputs = llm.chat(
            convos,
            SamplingParams(
                max_tokens=config.TEACHER.article_max_tokens,
                temperature=config.TEACHER.article_temperature,
                seed=config.TEACHER.seed,
                repetition_penalty=config.TEACHER.repetition_penalty,
            ),
        )

        config.ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Writing {len(outputs)} articles to {config.ARTICLES_DIR}")
        for spec, out in zip(todo, outputs):
            if out.outputs[0].finish_reason == "stop":
                path = config.ARTICLES_DIR / f"{spec.id}.md"
                path.write_text(render_article(spec, out.outputs[0].text), encoding="utf-8")
            else:
                cut_off.append(spec.id)
        print(f"Cut off: {len(cut_off)}\n{cut_off}\n")
    else:
        print("No articles to generate")


if __name__ == "__main__":
    main()

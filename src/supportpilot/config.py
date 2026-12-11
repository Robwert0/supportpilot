from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
HELPCENTRE_DIR = DATA_DIR / "helpcentre"
OUTLINE_PATH = HELPCENTRE_DIR / "outline.yaml"
BANK_FACTS_PATH = HELPCENTRE_DIR / "bank_facts.md"
ARTICLES_DIR = HELPCENTRE_DIR / "articles"
GOLDEN_DIR = DATA_DIR / "golden"
RESULTS_DIR = REPO_ROOT / "results"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

DATASET_NAME = "legacy-datasets/banking77"
TEACHER_MODEL = "Qwen/Qwen3-VL-8B-Instruct-FP8"
EMBEDDING_MODEL = "ibm-granite/granite-embedding-small-english-r2"

SEED = 0
VAL_FRACTION = 0.1

AWS_REGION = "eu-north-1"


@dataclass(frozen=True)
class TeacherSettings:
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    article_max_tokens: int = 1000
    article_temperature: float = 0.3
    seed: int = SEED
    repetition_penalty: float = 1.05


TEACHER = TeacherSettings()

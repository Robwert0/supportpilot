import torch

from supportpilot.intent.calibration import fit_temperature


def overconfident() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    labels = torch.randint(0, 5, (2000,))
    logits = torch.randn(2000, 5)
    logits[torch.arange(2000), labels] += 1.0
    return logits * 8, labels


def test_overconfident_logits_get_a_temperature_above_one() -> None:
    logits, labels = overconfident()
    assert fit_temperature(logits, labels) > 1.5


def test_scaling_lowers_the_negative_log_likelihood() -> None:
    logits, labels = overconfident()
    t = fit_temperature(logits, labels)
    nll = torch.nn.functional.cross_entropy
    assert nll(logits / t, labels) < nll(logits, labels)


def test_temperature_does_not_change_predictions() -> None:
    logits, labels = overconfident()
    t = fit_temperature(logits, labels)
    assert torch.equal((logits / t).argmax(1), logits.argmax(1))


def test_underconfident_logits_get_a_temperature_below_one() -> None:
    logits, labels = overconfident()
    flat = logits / 64
    assert fit_temperature(flat, labels) < 1.0


def test_temperature_is_a_positive_float() -> None:
    logits, labels = overconfident()
    t = fit_temperature(logits, labels)
    assert isinstance(t, float) and t > 0

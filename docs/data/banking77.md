# BANKING77 data card

## Source

- Hugging Face: https://huggingface.co/datasets/legacy-datasets/banking77 (Parquet files, no
  loading script)
- Original authors' repository: https://huggingface.co/datasets/PolyAI/banking77 (same files)
- Paper: https://arxiv.org/abs/2003.04807

## Licence

Creative Commons Attribution 4.0 International (CC-BY-4.0).
The data may be used, shared and adapted, including commercially, as long as the creators are
credited and the licence is linked. The citation below is that credit.

## Citation

Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić. 2020.
*Efficient Intent Detection with Dual Sentence Encoders.* Proceedings of the 2nd Workshop on
Natural Language Processing for Conversational AI (NLP4ConvAI), ACL 2020.

## Contents

Single English customer messages to a bank, each labelled with one of 77 intents
(for example `card_arrival`, `lost_or_stolen_card`, `top_up_failed`).

| Split | Messages | Intents | Messages per intent |
|---|---|---|---|
| train | 10,003 | 77 | 35 to 187 (imbalanced) |
| test | 3,080 | 77 | 40 each (balanced) |

Fields:

- `text` (string): the customer message. Median length is about 10 words; the longest is 433
  characters.
- `label` (`ClassLabel`): an integer from 0 to 76. The intent names are stored in the dataset
  features (`features["label"].names`), not in the rows.

## Intended use in SupportPilot

Training and evaluating the intent classifier of a customer-support assistant: the NumPy
softmax baseline, the PyTorch models, and probability calibration. The calibrated confidence is
later used to decide when to hand a ticket to a human.

## Split policy

- The test split is never used for training or tuning. It is evaluated once per final model.
- Validation comes from a stratified split of train (10%, seed 0), so every intent appears in
  both parts.
- Because train is imbalanced, results report macro-F1 next to accuracy.

## Known limitations

- Single-turn messages only: no conversation context.
- English only, from one domain (retail banking), so results do not transfer directly to other
  products.
- Messages are short and fairly clean; real support tickets are longer and noisier.

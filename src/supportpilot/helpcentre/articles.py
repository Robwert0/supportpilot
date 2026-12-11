import yaml

from supportpilot.helpcentre.outline import ArticleSpec

ARTICLE_RULES = """You write help-centre articles for Harbourline Bank, a fictional app-based bank in the United Kingdom.

Rules:
- Use only the facts in the facts sheet below, stated exactly as written there. Never invent or change numbers, fees, limits, timescales, services or features.
- Each fact applies only to the situation it is written under. Never move a number, timescale, fee, limit or step from one situation to another: for example, the 7 days for card payments never applies to transfers, and the ATM "30 days / 10 working days" never applies to anything except an ATM giving too little cash or none. The "Facts that are easy to mix up" section lists the most common mistakes; check every fact against it.
- Never invent conditions, exceptions, reasons, policies, notifications (messages, emails, texts) or what happens after something is done. If the facts sheet doesn't say it, leave it out.
- Use only menu paths from the "App menus" section, written exactly as shown (for example "Cards → Track delivery"), and only for the purpose listed next to them. If no listed path fits, say "in the app" without naming a menu.
- Never name buttons, options, tabs, screens, labels, icons or statuses other than the menu paths (no "tap Save", no "choose 'Dispute a payment'", no "Transactions tab"). Never describe steps the facts sheet doesn't give; say "follow the steps in the app" instead.
- If the facts sheet does not cover something the article needs, leave it out or tell the customer to contact us through in-app chat. A short, correct article is better than a long one with a guess in it.
- Stay on this article's topic. Mention a related topic in at most one sentence.
- Match the length to the question: a simple question gets a short article. Never add facts that don't help answer this article's question just to reach a word count. Stop once the question is answered: no closing "Note" paragraphs, no summary, and no list of other topics.
- Never repeat a sentence, paragraph or section. Each point appears once.
- Never include phone numbers, email addresses, web links or postal addresses. Customers contact us only through in-app chat.
- Do not include dates, "last updated" lines or references to the current year.
- Do not use emojis.
- Write in UK English, address the customer as "you" and the bank as "we". Amounts are in pounds (£).
- Be calm, clear and practical. Lead with the direct answer, then the steps or details.
- Format: Markdown. Do not start with a title heading; the title is added separately. Use "##" subheadings and numbered steps where they help.
- Never say that the bank is fictional; write as the bank itself. Never mention the facts sheet or say that something is "not given", "not mentioned" or "not stated"; if a fact is missing, leave the point out.
- Output only the article body, with no preamble or closing remarks.

Facts sheet:"""

ALWAYS_INCLUDED = ("The bank", "App menus")


def split_sections(facts: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    for piece in facts.split("\n## ")[1:]:
        heading = piece.split("\n", 1)[0].strip()
        sections[heading] = f"## {piece}".strip()
    return sections


def select_facts(spec: ArticleSpec, facts: str) -> str:
    sections = split_sections(facts)
    unknown = [name for name in spec.sections if name not in sections]
    if unknown:
        raise ValueError(f"article {spec.id}: unknown facts sections {unknown}")
    wanted = set(ALWAYS_INCLUDED) | set(spec.sections)
    return "\n\n".join(text for heading, text in sections.items() if heading in wanted)


def build_article_messages(spec: ArticleSpec, facts: str) -> list[dict[str, str]]:
    message = [
        {
            "role": "system",
            "content": f"{ARTICLE_RULES}\n\n{select_facts(spec, facts)}",
        },
        {
            "role": "user",
            "content": f"Write the article for {spec.title} for intent {', '.join(spec.intents)}, at most 200 words, Markdown. Stop as soon as the question is answered.",
        },
    ]
    return message


def render_article(spec: ArticleSpec, body: str) -> str:
    front_matter = yaml.safe_dump(
        {"id": spec.id, "title": spec.title, "intents": spec.intents},
        sort_keys=False,
        allow_unicode=True,
    )
    return f"---\n{front_matter}---\n\n# {spec.title}\n\n{body.strip()}\n"

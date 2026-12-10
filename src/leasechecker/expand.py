import re

EXPANSIONS = [
    (r"(move|moving) out early|leav\w* early|break\w* (the |my )?lease|before the lease ends",
     "terminate termination before expiration surrender vacate end this agreement"),
    (r"sublet|someone else|take my spot|take over", "sublet sublease assign underlet transfer"),
    (r"walk in|come in(side)?", "enter entry access notice"),
    (r"\b(dog|cat|pet)s?\b", "pets animals"),
    (r"\bfix|\bbr[eo]ke|repair", "repairs maintenance"),
    (r"\b(bug|mice|mouse|roach)", "pests infestation exterminate"),
    (r"\blate\b", "late charge fee installment"),
    (r"deposit", "security deposit deductions"),
    (r"how much (is |will )?(the |my )?rent|what('s| is| will)? (the |my )?rent|rent amount",
     "monthly payment each month remit payable installments"),
    (r"raise|go up", "increase rent"),
    (r"kick\w* (me |you )?out", "eviction terminate possession forfeit default"),
    (r"\bcourt\b|\bsue\b", "dispute arbitration jury"),
    (r"wifi|electric", "utilities internet electricity"),
    (r"partner|sleep over|\bfriend", "guests overnight occupant"),
    (r"keep going|do nothing|renew", "renewal automatically notice"),
    (r"stolen|ruined", "liable liability loss damage insurance"),
    (r"airbnb", "short term rental lodging sublet"),
    (r"roommate", "jointly severally liable"),
    (r"\bpark\b|\bcar\b", "parking vehicle"),
    (r"leave behind|belongings|my things", "abandoned property discarded"),
]


def expand(query):
    extra = [terms for pattern, terms in EXPANSIONS if re.search(pattern, query, re.IGNORECASE)]
    return " ".join([query, *extra])


class Expanded:
    def __init__(self, retriever):
        self.retriever = retriever

    def search(self, query, k=5):
        return self.retriever.search(expand(query) if query.strip() else query, k)

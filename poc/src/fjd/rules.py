"""Knowledge base of job-scam warning signs.

Each rule is an IF-THEN rule: IF the pattern appears in the advert THEN show the
warning. Rules do not change the model score; they are shown next to it so the
user sees a reason they can check by themselves.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    rule_id: str
    name: str
    pattern: str
    warning: str
    source: str

    def matches(self, text):
        return re.search(self.pattern, text, flags=re.I) is not None


RULES = [
    Rule("R1", "Upfront fee",
         r"\b(registration|training|processing|application|admin|starter kit|placement)\s+(fee|charge|cost)s?\b"
         r"|\bpay\s+(a\s+|the\s+)?(small\s+)?(fee|deposit)\b|\brefundable\s+deposit\b",
         "Asks you to pay a fee or deposit. Real employers do not charge you to get a job.",
         "FTC (2023)"),
    Rule("R2", "Personal email contact",
         r"@(gmail|yahoo|hotmail|outlook|live|aol)\.com",
         "Contact uses a free personal email instead of a company domain.",
         "Team rule (emails are masked in the dataset)"),
    Rule("R3", "Chat-app only contact",
         r"\b(whatsapp|telegram|wechat)\b",
         "Asks you to continue on a chat app. Check the company through its official website first.",
         "Team rule (dataset too old to confirm)"),
    Rule("R4", "Easy money promise",
         r"\b(easy money|quick money)\b|\bearn\s+(up to\s+|over\s+)?(rm|\$|usd)?\s?\d"
         r"|\bno (prior )?experience (needed|required|necessary)\b",
         "Promises a lot of money for little work or no experience.",
         "FTC (2023)"),
    Rule("R5", "Money handling or reshipping",
         r"\b(reship(ping)?|cash (a |the )?checks?|gift cards?|money transfer agent|wire (the )?money)\b",
         "Involves cashing cheques, buying gift cards or reshipping goods, which is common in scams.",
         "FTC (2023)"),
    Rule("R6", "Asks for sensitive details",
         r"\b(bank (account|details)|credit card|ic number|nric|passport (copy|number)|social security|ssn)\b",
         "Asks for bank, card or identity details. Do not send these before you verify the employer.",
         "Team rule, PDPA 2010 data minimisation"),
    Rule("R7", "Pressure or urgency",
         r"\b(urgent(ly)? (hiring|needed|required)|limited (slots|positions)|apply (now|today) before)\b"
         r"|\b(start immediately|immediate(ly)? (start|hire|hiring))\b",
         "Uses pressure words. Take your time to check the offer.",
         "Team rule, checked on dataset"),
    Rule("R8", "Data entry from home",
         r"\b(data entry|typist|typing job)\b.{0,120}\b(home|online|remote)\b"
         r"|\b(home|online|remote)\b.{0,60}\b(data entry|typist|typing job)\b",
         "Home-based data entry is a job type often used in fake adverts.",
         "Team rule, checked on dataset"),
    Rule("R9", "Work-from-home offer",
         r"\bwork(ing)? from home\b",
         "Home-based offer. Many fake adverts in our data are home-based, so check the company carefully.",
         "Team rule, checked on dataset"),
]


def check_rules(text, rules=RULES):
    """Return the rules that fire for this text."""
    return [r for r in rules if r.matches(text or "")]

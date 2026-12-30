"""The name of a chat, taken from its first question."""
import re

# ponytail: English and Italian openings only; any other question is kept as asked.
POLITE = re.compile(
    r"(?:(?:can|could|would) you (?:please )?|please )?(?:explain|describe|tell me)(?: to me)?(?: (?:more )?about)? "
    r"|(?:mi )?(?:puoi|potresti) (?:spiegar(?:mi|e)|descriver(?:mi|e)|dirmi) "
    r"|mi spieghi |(?:spiegami|descrivimi|dimmi) ", re.IGNORECASE)
OPENINGS = [re.compile(opening, re.IGNORECASE) for opening in (
    r"what(?:['’]s| is| are| was| were) (?:(?:the|an?) )?",
    (r"(?:(?:che )?cos(?:['’] ?[eèé]['’]?|a (?:è|é|e['’]|sono))|qual(?:['’ ] ?[eèé]['’]?|i sono)) "
     r"(?:(?:il|lo|la|i|gli|le|uno?|una) |(?:l|un)['’])?"))]
# What an opening cannot be cut from: "What is it about", "What is used to train BERT".
NEEDS_OPENING = re.compile(
    r"(?:it|this|that|these|those|they|we|you|i|authors?|if|whether|not|used|meant|known|called|being|done|shown"
    r"|needed|required|more|better|worse|se|che|stat[oaie]|più|meglio|questo|questa|questi|queste|gli autori|autori)\b"
    r"|.*\b(?:for|of|in|on|to|about|by|with|from|as|like)$|.*\?", re.IGNORECASE)


def chat_title(question: str) -> str:
    """``question`` without its opening words, where the rest reads well alone, and its question mark."""
    asked = " ".join(question.split())
    title = asked.rstrip("? ") or asked
    for opening in (POLITE, *OPENINGS):
        found = opening.match(title)
        rest = title[found.end():] if found else ""
        if rest and not NEEDS_OPENING.match(rest):
            title = rest
    first = title.split()[0]
    return title[0].upper() + title[1:] if first.islower() else title  # mBERT keeps its case

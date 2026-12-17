"""Small, auditable rubrics for basic algorithm-definition questions.

These check the defining mechanics, not keyword overlap with the prompt.
They do not grade arbitrary implementations or certify general correctness.
"""
import re


def _normalize(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def sort_definition_topic(question):
    """Only recognize simple definitions; leave other operations to the evaluator."""
    q = _normalize(question)
    match = re.fullmatch(
        r"(?:please )?(?:(?:what (?:is|s) |define |describe |explain (?:how )?|"
        r"how does |how do |tell me about )?(?:the )?)"
        r"(bubble|selection) sort(?:ing)?(?: algorithm)?(?: works?)?(?: in simple terms)?",
        q,
    )
    return match.group(1) if match else None


def grade_sort_definition(question, answer):
    """Return (correct, note), or None for questions outside the rubric's scope."""
    topic = sort_definition_topic(question)
    if topic is None:
        return None
    a = _normalize(answer)

    def has(pattern):
        return bool(re.search(pattern, a))

    adjacent = has(r"\b(?:adjacent|neighbou?r(?:ing|s)?|consecutive|next to each other|side by side)\b")
    swap = has(r"\b(?:swap\w*|exchang\w*|interchang\w*)\b")
    conditional = has(r"\b(?:out of order|wrong order|incorrect order|greater|larger|smaller|"
                      r"less than|if needed|if necessary|when needed|when necessary|if required|"
                      r"if they|if the|if a|if x|if left|if right)\b")
    repeat = has(r"\b(?:repeat\w*|multiple passes|each pass|every pass|successive passes|"
                 r"iterations?|iteratively|until (?:it |the (?:array|list) (?:is |becomes )?|"
                 r"no (?:more )?)?(?:sorted|swaps?)|one by one|again and again)\b")
    bubble = adjacent and swap and conditional and repeat

    choose = has(r"\b(?:select\w*|find\w*|pick\w*|choos\w*|search\w*|locat\w*|identify\w*|identif\w*)\b")
    extremum = has(r"\b(?:minimum|min|smallest|least|maximum|max|largest|greatest)\b")
    remainder = has(r"\b(?:unsorted|remaining|rest of|not yet sorted|unprocessed)\b")
    placement = has(r"\b(?:swap\w*|exchang\w*|plac\w*|put\w*|mov\w*|insert\w*)\b")
    position = has(r"\b(?:first|front|beginning|start|current (?:position|index|element)|"
                   r"correct position|next (?:position|index)|end|last|boundary)\b")
    selection = choose and extremum and remainder and placement and position and repeat

    # Reject plainly contradictory claims even if the defining words also appear.
    invalid = has(r"\b(?:never (?:swap|exchange)s?|delete\w* (?:the )?(?:duplicates|elements|items)|"
                  r"(?:only|just) one pass (?:always |is enough to )?(?:sorts?|needed)|"
                  r"one pass (?:always sorts|is always enough))\b")
    wrong_definition = re.match(r"^(?:the )?(bubble|selection) sort(?:ing)? (?:is|works|uses|compares|selects)\b", a)
    if invalid:
        return False, "Answer contains a contradictory claim about the sorting process."
    if wrong_definition and wrong_definition.group(1) != topic:
        return False, "Answer defines a different sorting algorithm than the one asked about."
    if topic == "bubble":
        if bubble and not selection:
            return True, "Answer establishes the defining bubble-sort mechanism."
        if selection:
            return False, "Answer describes selection-sort mechanics rather than bubble sort."
    else:
        if selection and not bubble:
            return True, "Answer establishes the defining selection-sort mechanism."
        if bubble:
            return False, "Answer describes bubble-sort mechanics rather than selection sort."
    return False, "Answer does not sufficiently establish the requested algorithm's defining mechanism."

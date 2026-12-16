"""Conservative task-grounded fallback hints per (domain, op, level)."""
import re

from assist.validator import content_tokens, grounding_source

GENERIC = {
 "understand_plan": {
  1: "What is the problem really asking, and what would a correct answer look like?",
  2: "Restate the goal in your own words and list the inputs and the output you need before choosing a method.",
  3: "Break the problem into two or three smaller steps. Write the first step and leave the rest for you to fill in.",
 },
 "execute": {
  1: "Which of your planned steps are you working on right now, and what comes next?",
  2: "Carry out your plan one step at a time and check the result of each step before moving on.",
  3: "Here is a skeleton: set up the inputs, do the main loop or comparison, then return the result. Fill in the main part yourself.",
 },
 "debug_verify": {
  1: "Which edge case involving this detail should you examine next?",
  2: "Test your solution on a tiny example by hand and on an edge case such as an empty or extreme input.",
  3: "Pick one failing case, trace it line by line, and note the first place where the value differs from what you expected.",
 },
 "explain": {
  1: "Could you explain to a classmate why your answer works?",
  2: "Describe in two sentences the key idea of your answer and why it handles the edge cases.",
  3: "Complete this sentence: 'This works because ... and it would fail if ...'.",
 },
}

def fallback_text(task, op, level, solution=None):
    if level == 4:
        if task["domain"] == "coding":
            return "Full solution:\n" + (solution or "(reference solution not available)")
        g = task["gold"]
        return f"The correct label is {g['label']}. Key evidence: " + " ".join(g["evidence"])[:600]
    if level == 1:
        source = grounding_source(task, level)
        terms = content_tokens(source)
        term = next((word for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", source)
                     if content_tokens(word) & terms), None)
        if term is None:
            term = task["task_id"]
        questions = {
            "understand_plan": f"What about {term} should guide your plan?",
            "execute": f"Which part of {term} are you working through now?",
            "debug_verify": f"Which edge case involving {term} should you examine next?",
            "explain": f"Which detail about {term} best explains your reasoning?",
        }
        return questions[op]
    source = grounding_source(task, level)
    terms = content_tokens(source)
    term = next((word for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", source)
                 if content_tokens(word) & terms), None)
    if term:
        return f"For {term}, {GENERIC[op][level][0].lower() + GENERIC[op][level][1:]}"
    return GENERIC[op][level]

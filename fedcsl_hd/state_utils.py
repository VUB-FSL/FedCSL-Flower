"""
Convert FedCSL-HD client data to text, so it can be stored in Flower's
context.state (a ConfigRecord only holds simple values such as str, int,
float or lists of them; no dicts with tuple keys).

Format: JSON text.
  sepsets: keys "x,y" instead of (x, y), values lists instead of tuples
           {(0, 2): (1,), (3, 4): ()}   <->   '{"0,2": [1], "3,4": []}'
  pc_sets: keys "u" instead of u
           {2: [1, 5]}                  <->   '{"2": [1, 5]}'
Values are converted with int(), because numpy integers cannot be written as JSON.
"""
import json


def sepsets_to_text(sepsets):
    """{(x, y): tuple} -> JSON text."""
    converted = {}
    for x, y in sepsets:
        values = []
        for z in sepsets[(x, y)]:
            values.append(int(z))
        converted[f"{int(x)},{int(y)}"] = values
    return json.dumps(converted)


def text_to_sepsets(text):
    """JSON text -> {(x, y): tuple} (inverse of sepsets_to_text)."""
    converted = json.loads(text)
    sepsets = {}
    for key in converted:
        x, y = key.split(",")
        sepsets[(int(x), int(y))] = tuple(converted[key])
    return sepsets


def pc_sets_to_text(pc_sets):
    """{node: list of neighbours} -> JSON text."""
    converted = {}
    for node in pc_sets:
        values = []
        for v in pc_sets[node]:
            values.append(int(v))
        converted[str(int(node))] = values
    return json.dumps(converted)


def text_to_pc_sets(text):
    """JSON text -> {node: list of neighbours} (inverse of pc_sets_to_text)."""
    converted = json.loads(text)
    pc_sets = {}
    for key in converted:
        pc_sets[int(key)] = list(converted[key])
    return pc_sets

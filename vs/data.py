"""Synthetic prompt set for training the connector (text-only, no images)."""
import random

NOUNS = [
    "dog", "cat", "horse", "bird", "fish", "rabbit", "elephant", "lion",
    "tiger", "bear", "wolf", "fox", "deer", "owl", "frog", "snake", "duck",
    "cow", "sheep", "pig", "mouse", "monkey", "panda", "penguin", "dolphin",
    "shark", "whale", "butterfly", "bee", "spider", "crab", "turtle",
    "car", "truck", "bus", "train", "airplane", "boat", "bicycle",
    "motorcycle", "helicopter", "rocket", "tractor",
    "house", "castle", "tower", "bridge", "church", "barn", "lighthouse",
    "tree", "flower", "rose", "mountain", "river", "lake", "ocean", "forest",
    "desert", "beach", "waterfall", "volcano", "island", "cave",
    "apple", "banana", "orange", "strawberry", "grape", "pizza", "burger",
    "cake", "bread", "cheese", "coffee", "wine", "egg", "mushroom",
    "chair", "table", "lamp", "clock", "book", "guitar", "violin", "piano",
    "camera", "phone", "computer", "robot", "umbrella", "balloon", "kite",
    "sword", "shield", "crown", "key", "candle", "teapot", "vase",
    "man", "woman", "child", "king", "queen", "knight", "wizard", "robot",
    "astronaut", "pirate", "clown", "ghost", "dragon", "unicorn", "angel",
    "sun", "moon", "star", "cloud", "rainbow", "snowman", "fire",
]

STYLES = [
    "", "a photo of {}", "{}", "a painting of {}", "a {} in a field",
    "a cute {}", "a realistic {}", "an oil painting of a {}",
    "a {} on a white background", "a {} at sunset", "a close-up of a {}",
    "a small {}", "a colorful {}", "a {} in the forest",
]

COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "white",
          "black", "brown", "pink", "golden"]


def build_prompts(n=2000, seed=0):
    rng = random.Random(seed)
    out = set()
    # every noun in plain "a photo of a X" guaranteed in set (incl. dog!)
    for noun in NOUNS:
        out.add(f"a photo of a {noun}")
    while len(out) < n:
        noun = rng.choice(NOUNS)
        tmpl = rng.choice(STYLES)
        if rng.random() < 0.4:
            noun = f"{rng.choice(COLORS)} {noun}"
        p = tmpl.format(noun) if "{}" in tmpl else (tmpl or noun)
        out.add(p.strip())
    prompts = sorted(out)
    rng.shuffle(prompts)
    return prompts

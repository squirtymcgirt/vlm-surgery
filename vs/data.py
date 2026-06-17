"""Synthetic prompt set for training the connector (text-only, no images).

Two pools mixed together at build time:
  * the normal NOUN x STYLE x COLOR set (keeps the conditioning grounded), and
  * a surreal anatomy set (SUBJECT x PART x HOST x SURREAL_TEMPLATE).

The connector only generalizes on the support of its training prompts -- if the
absurd compositions ("feet growing out of a head") are never in the set, the
denoiser snaps back to normal bodies at generate time. So the surreal pool is
not a garnish; it is what teaches the conditioning subspace to support the
impossible combinations. Tune the mix with `surreal_frac`.
"""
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

# ---- surreal anatomy pool ------------------------------------------------
# {subject} = the person, {part} = what protrudes, {host} = where it erupts.
SUBJECTS = [
    "man", "woman", "person", "child", "old man", "young woman", "boy",
    "girl", "businessman", "elderly woman", "teenager", "doctor", "soldier",
]

# protruding parts -- kept plural so "dozens of {part}" reads naturally.
PARTS = [
    "feet", "hands", "fingers", "arms", "legs", "eyes", "ears", "noses",
    "mouths", "toes", "teeth", "faces", "thumbs", "tongues",
]

# where the parts erupt from.
HOSTS = [
    "head", "face", "forehead", "scalp", "back", "shoulders", "chest",
    "neck", "mouth", "eye sockets", "skull", "cheeks",
]

SURREAL_TEMPLATES = [
    "a photo of a {subject} with {part} growing out of their {host}",
    "a {subject} with {part} coming out of their head",
    "a portrait of a {subject} with {part} emerging from their {host}",
    "{part} sprouting from a {subject}'s {host}",
    "a surreal photo of a {subject} covered in {part}",
    "a {subject} whose {host} is covered in {part}",
    "a close-up of a {subject} with {part} on their {host}",
    "an oil painting of a {subject} with {part} growing from their {host}",
    "a {subject} with dozens of {part} erupting from their {host}",
    "a disturbing photo of a {subject} with {part} protruding from their {host}",
    "a {subject} with a single {host} sprouting {part}",
    "studio portrait of a {subject}, {part} bursting from the {host}",
]

# guaranteed in every set: the canonical target, so it is always trained on.
CANON_SURREAL = [
    "a photo of a man with feet growing out of his head",
    "a portrait of a woman with hands emerging from her face",
    "a person with eyes growing out of their shoulders",
    "a close-up of a man with fingers sprouting from his forehead",
]


def _surreal_prompt(rng):
    tmpl = rng.choice(SURREAL_TEMPLATES)
    return tmpl.format(
        subject=rng.choice(SUBJECTS),
        part=rng.choice(PARTS),
        host=rng.choice(HOSTS),
    )


def _normal_prompt(rng):
    noun = rng.choice(NOUNS)
    tmpl = rng.choice(STYLES)
    if rng.random() < 0.4:
        noun = f"{rng.choice(COLORS)} {noun}"
    p = tmpl.format(noun) if "{}" in tmpl else (tmpl or noun)
    return p.strip()


def build_prompts(n=2000, seed=0, surreal_frac=0.5):
    """Return a shuffled prompt list, `surreal_frac` of it surreal anatomy.

    surreal_frac=0.0 reproduces the original normal-only set; 1.0 is all
    surreal (the normal nouns still anchor 'man'/'feet'/'head' as concepts,
    but you lose general coverage). 0.5 keeps both grounded.
    """
    rng = random.Random(seed)
    out = set()
    # always train the plain "a photo of a X" for every noun (incl. dog!)
    for noun in NOUNS:
        out.add(f"a photo of a {noun}")
    # always train the canonical cursed prompts
    for p in CANON_SURREAL:
        out.add(p)
    while len(out) < n:
        if rng.random() < surreal_frac:
            out.add(_surreal_prompt(rng))
        else:
            out.add(_normal_prompt(rng))
    prompts = sorted(out)
    rng.shuffle(prompts)
    return prompts

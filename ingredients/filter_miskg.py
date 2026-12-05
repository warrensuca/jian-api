#!/usr/bin/env python3
"""
Filter the MISKG substitution_pairs.json dataset for fine-tuning an LLM on
ingredient substitutions tailored to the app's ingredients (ingredients_per100g.csv)
with dedicated preservation of Chinese and Asian culinary ingredients.

Usage:
    python3 filter_miskg.py
    python3 filter_miskg.py --min-freq 2 --asian-min-freq 1 --max-per-ingredient 5
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


# Mass nouns / uncountable terms ending in "s" that must NOT be singularized.
UNCOUNTABLE_TERMS = {
    "asparagus",
    "couscous",
    "greens",
    "grits",
    "hummus",
    "lemongrass",
    "molasses",
    "oats",
    "watercress",
}

# Irregular plurals observed across ingredients_per100g.csv and MISKG.
IRREGULAR_SINGULARS = {
    "anchovies": "anchovy",
    "bay leaves": "bay leaf",
    "berries": "berry",
    "blackberries": "blackberry",
    "blueberries": "blueberry",
    "cherries": "cherry",
    "cranberries": "cranberry",
    "curry leaves": "curry leaf",
    "halves": "half",
    "kaffir lime leaves": "kaffir lime leaf",
    "leaves": "leaf",
    "loaves": "loaf",
    "peaches": "peach",
    "potatoes": "potato",
    "radishes": "radish",
    "raspberries": "raspberry",
    "strawberries": "strawberry",
    "sweet potatoes": "sweet potato",
    "tomatoes": "tomato",
}

# Bare modifiers, generic placeholders, and parsing artifacts that appear as
# standalone terms in either ingredients_per100g.csv (matched_term) or MISKG.
NOISE_TERMS = {
    # Generic / non-specific placeholders from MISKG
    "alternative",
    "blend",
    "flavoring",
    "herb",
    "ingredient",
    "liquid",
    "mix",
    "mixture",
    "none",
    "nothing",
    "omit",
    "optional",
    "powder",
    "sauce",
    "seasoning",
    "spice",
    "substitute",
    # Bare preparation / state modifiers
    "baby",
    "black",
    "boiled",
    "brewed",
    "brown",
    "canned",
    "choice",
    "chopped",
    "chops",
    "cooked",
    "crushed",
    "cubed",
    "dark",
    "desiccated",
    "diced",
    "dried",
    "dry",
    "filet",
    "fillet",
    "finely",
    "fresh",
    "frozen",
    "grated",
    "green",
    "ground",
    "indian",
    "instant",
    "juiced",
    "large",
    "lean",
    "light",
    "medium",
    "melted",
    "minced",
    "peeled",
    "pitted",
    "plain",
    "pureed",
    "raw",
    "red",
    "rinsed",
    "roasted",
    "roast",
    "roasts",
    "salted",
    "seed",
    "seeds",
    "shredded",
    "sifted",
    "sliced",
    "small",
    "smoked",
    "softened",
    "steak",
    "steaks",
    "sweet",
    "sweetened",
    "thawed",
    "toasted",
    "uncooked",
    "unsalted",
    "unsweetened",
    "white",
    "whole",
    "wild",
    "yellow",
}

# Preparation adjectives used to detect trivial prep-only variants
# (e.g., "date" -> "pitted date", "bay leaf" -> "crushed bay leaf").
PREP_MODIFIERS = {
    "boiled",
    "canned",
    "chopped",
    "cooked",
    "crushed",
    "cubed",
    "cut",
    "diced",
    "drained",
    "dried",
    "dry",
    "finely",
    "fresh",
    "frozen",
    "grated",
    "ground",
    "instant",
    "melted",
    "minced",
    "peeled",
    "pitted",
    "powdered",
    "raw",
    "rinsed",
    "roasted",
    "salted",
    "seeded",
    "shredded",
    "sifted",
    "sliced",
    "thawed",
    "toasted",
    "uncooked",
    "unsalted",
    "whole",
}

# Curated Chinese / East & Southeast Asian culinary lexicon.
# Used both to rescue relevant domain ingredients not verbatim in matched_term
# and to apply a lower frequency floor (MISKG is heavily Western-skewed).
CHINESE_ASIAN_KEYWORDS = (
    "adzuki",
    "agar",
    "asian",
    "bamboo shoot",
    "bean curd",
    "bean paste",
    "bean sprout",
    "black bean",
    "black vinegar",
    "bok choy",
    "bonito",
    "char siu",
    "chili oil",
    "chinese",
    "chinkiang",
    "chow mein",
    "daikon",
    "dashi",
    "doubanjiang",
    "dried shrimp",
    "duck sauce",
    "dumpling",
    "edamame",
    "enoki",
    "fermented black bean",
    "fish sauce",
    "five spice",
    "gai lan",
    "galangal",
    "glass noodle",
    "gochujang",
    "green onion",
    "hoisin",
    "japanese",
    "jujube",
    "kaffir",
    "kimchi",
    "kombu",
    "korean",
    "lap cheong",
    "lemongrass",
    "lo mein",
    "longan",
    "lotus",
    "lychee",
    "mirin",
    "miso",
    "mung bean",
    "napa cabbage",
    "nori",
    "oyster sauce",
    "pak choi",
    "peanut oil",
    "plum sauce",
    "ponzu",
    "rice noodle",
    "rice vinegar",
    "rice wine",
    "sake",
    "scallion",
    "seaweed",
    "sesame",
    "shaoxing",
    "shiitake",
    "shrimp paste",
    "sichuan",
    "snow pea",
    "soba",
    "soy sauce",
    "sriracha",
    "star anise",
    "straw mushroom",
    "szechuan",
    "tamari",
    "tamarind",
    "tapioca",
    "taro",
    "tempeh",
    "teriyaki",
    "thai",
    "tofu",
    "udon",
    "wakame",
    "wasabi",
    "water chestnut",
    "white pepper",
    "wonton",
    "wood ear",
    "yau choy",
    "yuzu",
)


def normalize_term(text: str) -> str:
    """Lowercase, collapse whitespace, and singularize ingredient names."""
    s = re.sub(r"\s+", " ", text.strip().lower())
    if not s or s in UNCOUNTABLE_TERMS:
        return s
    if s in IRREGULAR_SINGULARS:
        return IRREGULAR_SINGULARS[s]

    # Handle trailing "leaves" (e.g., "mint leaves" -> "mint leaf")
    if s.endswith(" leaves"):
        return s[:-6] + "leaf"

    # Singularize only the final token so phrases like "oats flour" stay intact
    parts = s.split(" ")
    last = parts[-1]
    if last in UNCOUNTABLE_TERMS:
        return s
    if last in IRREGULAR_SINGULARS:
        parts[-1] = IRREGULAR_SINGULARS[last]
        return " ".join(parts)

    if last.endswith("ies") and len(last) > 4:
        parts[-1] = last[:-3] + "y"
    elif last.endswith("oes") and len(last) > 4:
        parts[-1] = last[:-2]
    elif last.endswith(("ches", "shes", "xes", "zes")) and len(last) > 4:
        parts[-1] = last[:-2]
    elif last.endswith("s") and not last.endswith(("ss", "us", "is")) and len(last) > 3:
        parts[-1] = last[:-1]

    return " ".join(parts)


def is_chinese_asian(term: str) -> bool:
    """Return True if the normalized term matches the Chinese/Asian culinary lexicon."""
    return any(kw in term for kw in CHINESE_ASIAN_KEYWORDS)


def is_noisy_term(term: str, max_words: int = 5, max_chars: int = 45) -> bool:
    """Detect non-ingredient placeholders, bare modifiers, or verbose recipe instructions."""
    if not term or len(term) < 2 or len(term) > max_chars:
        return True
    if term in NOISE_TERMS:
        return True
    words = term.split(" ")
    if len(words) > max_words:
        return True
    # Reject terms that are purely numbers/measurements (e.g., "2", "1/2")
    if re.fullmatch(r"[\d\s/.,%-]+", term):
        return True
    return False


def is_trivial_prep_variant(target: str, sub: str) -> bool:
    """
    Return True when `sub` is just `target` with prep modifiers added/removed
    (e.g., "bay leaf" -> "crushed bay leaf", "date" -> "pitted date").
    """
    t_tokens = set(target.split(" "))
    s_tokens = set(sub.split(" "))
    if t_tokens == s_tokens:
        return True
    extra_in_sub = s_tokens - t_tokens
    extra_in_target = t_tokens - s_tokens
    if not extra_in_target and extra_in_sub and extra_in_sub.issubset(PREP_MODIFIERS):
        return True
    if not extra_in_sub and extra_in_target and extra_in_target.issubset(PREP_MODIFIERS):
        return True
    return False


def load_app_vocabulary(csv_path: Path) -> set[str]:
    """Load and normalize unique ingredient terms from ingredients_per100g.csv."""
    vocab: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = (row.get("matched_term") or "").strip()
            if not raw:
                continue
            norm = normalize_term(raw)
            if not is_noisy_term(norm):
                vocab.add(norm)
    return vocab


def filter_miskg(
    subs_path: Path,
    app_csv_path: Path,
    edamam_path: Path | None,
    min_freq: int = 2,
    asian_min_freq: int = 1,
    max_per_ingredient: int = 6,
    require_both_in_app: bool = False,
    drop_prep_variants: bool = True,
) -> tuple[list[dict], dict]:
    """
    Deduplicate, clean, and filter MISKG substitution pairs.

    Returns:
        (filtered_records, stats_dict)
    """
    app_vocab = load_app_vocabulary(app_csv_path)

    with subs_path.open("r", encoding="utf-8") as f:
        raw_pairs = json.load(f)

    edamam_ids: set[str] = set()
    if edamam_path and edamam_path.exists():
        with edamam_path.open("r", encoding="utf-8") as f:
            edamam_ids = set(json.load(f).keys())

    stats: Counter = Counter()
    stats["raw_pairs_total"] = len(raw_pairs)
    stats["app_vocab_size"] = len(app_vocab)

    # Step 1: Normalize, clean, and deduplicate while tracking pair frequencies.
    # For each unique (target, sub) pair, keep the representative record whose
    # IDs have the best Edamam coverage.
    pair_freq: Counter = Counter()
    pair_rep: dict[tuple[str, str], dict] = {}
    pair_edamam_score: dict[tuple[str, str], int] = {}

    for row in raw_pairs:
        target = normalize_term(row.get("ingredient", ""))
        sub = normalize_term(row.get("substitution", ""))

        if target == sub:
            stats["dropped_self_sub"] += 1
            continue
        if is_noisy_term(target) or is_noisy_term(sub):
            stats["dropped_noise_term"] += 1
            continue
        if drop_prep_variants and is_trivial_prep_variant(target, sub):
            stats["dropped_prep_variant"] += 1
            continue

        key = (target, sub)
        pair_freq[key] += 1

        # Prefer a representative record whose processed IDs exist in Edamam
        score = int(row.get("ingredient_processed_id") in edamam_ids) + int(
            row.get("substitution_processed_id") in edamam_ids
        )
        if key not in pair_rep or score > pair_edamam_score[key]:
            pair_rep[key] = row
            pair_edamam_score[key] = score

    stats["unique_clean_pairs"] = len(pair_freq)

    # Step 2: Relevance & adaptive frequency filtering
    by_target: dict[str, list[dict]] = defaultdict(list)

    for (target, sub), freq in pair_freq.items():
        target_in_app = target in app_vocab
        sub_in_app = sub in app_vocab
        asian_domain = is_chinese_asian(target)

        if require_both_in_app:
            relevant = target_in_app and sub_in_app
        else:
            relevant = target_in_app or asian_domain

        if not relevant:
            stats["dropped_out_of_scope"] += 1
            continue

        required_freq = asian_min_freq if asian_domain else min_freq
        if freq < required_freq:
            stats["dropped_low_freq"] += 1
            continue

        match_source = []
        if target_in_app:
            match_source.append("app_target")
        if sub_in_app:
            match_source.append("app_sub")
        if asian_domain:
            match_source.append("chinese_asian")

        rep = pair_rep[(target, sub)]
        record = {
            "ingredient": target,
            "substitution": sub,
            "ingredient_original_id": rep.get("ingredient_original_id"),
            "substitution_original_id": rep.get("substitution_original_id"),
            "ingredient_processed_id": rep.get("ingredient_processed_id"),
            "substitution_processed_id": rep.get("substitution_processed_id"),
            "frequency": freq,
            "match_source": match_source,
        }
        by_target[target].append(record)

    # Step 3: Cap substitutes per target ingredient (keep highest-frequency swaps)
    # Tie-break by: substitute is also in app_vocab, then Edamam coverage, then alpha.
    filtered: list[dict] = []
    for target in sorted(by_target.keys()):
        candidates = by_target[target]
        candidates.sort(
            key=lambda r: (
                -r["frequency"],
                -int("app_sub" in r["match_source"]),
                -int(r["substitution_processed_id"] in edamam_ids),
                r["substitution"],
            )
        )
        kept = candidates[:max_per_ingredient] if max_per_ingredient > 0 else candidates
        stats["dropped_per_ingredient_cap"] += len(candidates) - len(kept)
        filtered.extend(kept)

    stats["final_pairs"] = len(filtered)
    stats["final_unique_targets"] = len(by_target)
    stats["final_chinese_asian_pairs"] = sum(
        1 for r in filtered if "chinese_asian" in r["match_source"]
    )
    stats["final_app_target_pairs"] = sum(
        1 for r in filtered if "app_target" in r["match_source"]
    )
    stats["final_both_in_app_pairs"] = sum(
        1
        for r in filtered
        if "app_target" in r["match_source"] and "app_sub" in r["match_source"]
    )

    return filtered, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter MISKG substitution_pairs.json for app & Chinese/Asian ingredients."
    )
    parser.add_argument(
        "--subs",
        type=Path,
        default=Path("substitution_pairs.json"),
        help="Path to raw MISKG substitution_pairs.json",
    )
    parser.add_argument(
        "--app-csv",
        type=Path,
        default=Path("ingredients_per100g.csv"),
        help="Path to app ingredients CSV (ingredients_per100g.csv)",
    )
    parser.add_argument(
        "--edamam",
        type=Path,
        default=Path("edamam.json"),
        help="Path to edamam.json (used to prefer IDs with nutrition data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("filtered_substitution_pairs.json"),
        help="Output path for filtered JSON",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=2,
        help="Minimum occurrence count in MISKG for general app ingredients (default: 2)",
    )
    parser.add_argument(
        "--asian-min-freq",
        type=int,
        default=1,
        help="Minimum occurrence count in MISKG for Chinese/Asian ingredients (default: 1)",
    )
    parser.add_argument(
        "--max-per-ingredient",
        type=int,
        default=6,
        help="Max substitutes to keep per target ingredient, 0 for unlimited (default: 6)",
    )
    parser.add_argument(
        "--require-both-in-app",
        action="store_true",
        help="Only keep pairs where BOTH target and substitute are in the app vocabulary",
    )
    parser.add_argument(
        "--keep-prep-variants",
        action="store_true",
        help="Keep trivial prep-only swaps like 'date' -> 'pitted date'",
    )
    args = parser.parse_args()

    filtered, stats = filter_miskg(
        subs_path=args.subs,
        app_csv_path=args.app_csv,
        edamam_path=args.edamam,
        min_freq=args.min_freq,
        asian_min_freq=args.asian_min_freq,
        max_per_ingredient=args.max_per_ingredient,
        require_both_in_app=args.require_both_in_app,
        drop_prep_variants=not args.keep_prep_variants,
    )

    with args.output.open("w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)

    print("=== MISKG Filtering Summary ===")
    for k, v in stats.items():
        print(f"  {k:30s}: {v:,}")
    print(f"\nSaved {len(filtered):,} filtered pairs to {args.output}")


if __name__ == "__main__":
    main()

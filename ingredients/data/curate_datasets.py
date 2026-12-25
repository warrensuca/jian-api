#!/usr/bin/env python3


import json
import re
from collections import Counter
from pathlib import Path

DATA_DIR = Path("/home/warrensu/Programming/jian-api/ingredients/data/non-final")

SPLITS = [
    ("train", DATA_DIR / "train_data.jsonl", DATA_DIR / "train_data_curated.jsonl"),
    ("validation", DATA_DIR / "validation_data.jsonl", DATA_DIR / "validation_data_curated.jsonl"),
    ("test", DATA_DIR / "test_data.jsonl", DATA_DIR / "test_data_curated.jsonl"),
]

JUNK_TERMS = {
    "water", "hot water", "cold water", "warm water", "boiling water", "water boiling",
    "ice", "ice water", "fat", "stick", "soup", "sauce", "liquid", "mix", "mixture",
    "ingredient", "alternative", "substitute", "none", "nothing", "omit", "optional",
    "flavoring", "seasoning", "spice", "herb", "powder", "paste", "oil", "meat",
    "vegetable", "fruit", "cheese", "milk", "flour", "sugar", "salt", "pepper",
    "leftover", "garnish", "topping", "filling", "crust", "dough", "batter",
}

ASIAN_KEYWORDS = {
    "soy sauce", "tamari", "hoisin", "oyster sauce", "fish sauce", "mirin", "sake",
    "rice vinegar", "rice wine", "shaoxing", "sesame oil", "sesame seed", "chili oil",
    "chili garlic", "sriracha", "gochujang", "miso", "dashi", "kombu", "nori", "wakame",
    "tofu", "tempeh", "edamame", "bok choy", "napa cabbage", "shiitake", "enoki",
    "wood ear", "bamboo shoot", "water chestnut", "bean sprout", "snow pea", "sugar snap",
    "daikon", "lemongrass", "galangal", "kaffir lime", "thai basil", "holy basil",
    "cilantro", "scallion", "green onion", "ginger", "garlic", "shallot", "star anise",
    "five spice", "sichuan", "schezwan", "curry", "turmeric", "coconut milk", "coconut cream",
    "rice noodle", "udon", "soba", "ramen", "lo mein", "chow mein", "vermicelli",
    "bean thread", "glass noodle", "wonton", "dumpling", "egg roll", "spring roll",
    "jasmine rice", "basmati", "glutinous rice", "sticky rice", "teriyaki", "ponzu",
    "wasabi", "yuzu", "tamarind", "palm sugar", "mung bean", "adzuki", "black bean",
    "chinese", "asian", "japanese", "korean", "thai", "vietnamese", "stir fry", "stir-fry",
    "wok", "steamed", "dumplings", "pork belly", "duck", "shrimp", "prawn", "squid",
}

EVERYDAY_STAPLES = {
    "butter", "margarine", "olive oil", "vegetable oil", "canola oil", "coconut oil",
    "milk", "buttermilk", "heavy cream", "whipping cream", "half-and-half", "sour cream",
    "yogurt", "greek yogurt", "cream cheese", "cheddar", "mozzarella", "parmesan",
    "feta", "goat cheese", "ricotta", "egg", "eggs", "egg white", "egg yolk",
    "all-purpose flour", "flour", "bread flour", "whole wheat flour", "cornstarch",
    "baking powder", "baking soda", "yeast", "sugar", "brown sugar", "powdered sugar",
    "honey", "maple syrup", "molasses", "corn syrup", "vanilla extract", "cocoa powder",
    "chicken breast", "chicken thigh", "ground beef", "ground turkey", "ground pork",
    "bacon", "ham", "sausage", "salmon", "tuna", "shrimp",
    "onion", "yellow onion", "red onion", "garlic", "tomato", "tomato paste",
    "tomato sauce", "potato", "sweet potato", "carrot", "celery", "bell pepper",
    "spinach", "kale", "broccoli", "zucchini", "mushroom", "lemon juice", "lime juice",
    "vinegar", "apple cider vinegar", "balsamic vinegar", "red wine vinegar", "white vinegar",
    "chicken broth", "chicken stock", "beef broth", "beef stock", "vegetable broth",
    "breadcrumbs", "panko", "oats", "rice", "pasta", "spaghetti", "penne",
    "mayonnaise", "mustard", "dijon mustard", "ketchup", "worcestershire sauce",
    "cinnamon", "nutmeg", "paprika", "cumin", "oregano", "basil", "thyme", "rosemary",
    "parsley", "dill", "chili powder", "cayenne", "black pepper",
}

TARGET_RE = re.compile(r"Can you provide one ingredient to substitute (.+?)\?\s*$")
TITLE_RE = re.compile(r"Recipe Title:\s*(.+?)\.\s*Recipe Ingredients:")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def is_junk_pair(target: str, sub: str) -> bool:
    t, s = norm(target), norm(sub)
    if not t or not s or t == s:
        return True
    if len(t) < 2 or len(s) < 2:
        return True
    if t in JUNK_TERMS or s in JUNK_TERMS:
        return True
    # Near-duplicate (one is a trivial plural or substring of the other with <=2 chars diff)
    if t.rstrip("s") == s.rstrip("s"):
        return True
    # Obvious non-culinary or broken swaps
    if any(w in s.split() for w in {"boiling", "stick", "leftover", "omit", "optional"}):
        return True
    return False


def classify_pair(target: str, sub: str, title: str) -> str | None:
    t, s, ti = norm(target), norm(sub), norm(title)
    text = f"{t} {s} {ti}"
    if any(kw in text for kw in ASIAN_KEYWORDS):
        return "asian_chinese"
    if t in EVERYDAY_STAPLES and s in EVERYDAY_STAPLES:
        return "everyday_staple"
    # Also allow if target is a core staple and sub is a close culinary match
    if t in EVERYDAY_STAPLES or s in EVERYDAY_STAPLES:
        # require both to be clean multi-char food terms, not overly niche
        if len(t.split()) <= 3 and len(s.split()) <= 3:
            return "everyday_staple"
    return None


def main() -> None:
    seen_pairs: set[tuple[str, str]] = set()
    split_records: dict[str, list[dict]] = {}
    stats = Counter()

    for split_name, in_path, _ in SPLITS:
        kept = []
        with in_path.open("r", encoding="utf-8") as f:
            for line in f:
                stats[f"{split_name}_raw"] += 1
                row = json.loads(line)
                prompt = row.get("prompt", "")
                sub = row.get("completion", "")
                m_t = TARGET_RE.search(prompt)
                if not m_t:
                    stats["dropped_no_target"] += 1
                    continue
                target = m_t.group(1)
                m_title = TITLE_RE.search(prompt)
                title = m_title.group(1) if m_title else ""

                if is_junk_pair(target, sub):
                    stats["dropped_junk"] += 1
                    continue

                pair_key = (norm(target), norm(sub))
                if pair_key in seen_pairs:
                    stats["dropped_duplicate"] += 1
                    continue

                bucket = classify_pair(target, sub, title)
                if not bucket:
                    stats["dropped_out_of_scope"] += 1
                    continue

                seen_pairs.add(pair_key)
                row["bucket"] = bucket
                kept.append(row)
                stats[f"{split_name}_{bucket}"] += 1

        split_records[split_name] = kept

    total_kept = sum(len(v) for v in split_records.values())
    print(f"Total kept before cap: {total_kept}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")

    # If > 4500, downsample proportionally while prioritizing asian_chinese
    max_total = 8000
    if total_kept > max_total:
        ratio = max_total / total_kept
        for split_name in split_records:
            recs = split_records[split_name]
            asian = [r for r in recs if r["bucket"] == "asian_chinese"]
            everyday = [r for r in recs if r["bucket"] == "everyday_staple"]
            target_n = max(1, int(round(len(recs) * ratio)))
            # Keep all asian_chinese up to target_n, fill rest with everyday_staple
            if len(asian) >= target_n:
                split_records[split_name] = asian[:target_n]
            else:
                need = target_n - len(asian)
                split_records[split_name] = asian + everyday[:need]

    final_total = 0
    for split_name, _, out_path in SPLITS:
        recs = split_records[split_name]
        final_total += len(recs)
        with out_path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        a_cnt = sum(1 for r in recs if r["bucket"] == "asian_chinese")
        e_cnt = sum(1 for r in recs if r["bucket"] == "everyday_staple")
        print(f"Wrote {len(recs)} rows to {out_path.name} (asian_chinese={a_cnt}, everyday_staple={e_cnt})")

    print(f"Final total across all splits: {final_total}")


if __name__ == "__main__":
    main()

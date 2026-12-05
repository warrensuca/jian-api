#!/usr/bin/env python3
"""
Build ChatML/OpenAI-messages JSONL fine-tuning datasets (train + val) for
Llama 3.2 / Unsloth from filtered MISKG substitution pairs, enriched with
nutrition from ingredients_per100g.csv / edamam.json and traits from conceptnet.json.

Usage:
    python3 load_process_miskg.py
    python3 load_process_miskg.py --input filtered_substitution_pairs.json --val-ratio 0.1
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from filter_miskg import normalize_term


SYSTEM_PROMPT = (
    "You are a knowledgeable culinary assistant specializing in Chinese and "
    "everyday cooking. When asked for ingredient substitutes, recommend practical "
    "alternatives ranked by suitability, and include brief per-100g nutrition "
    "context when available."
)

USER_PROMPT_TEMPLATES = [
    "What is a good substitute for {target}?",
    "I'm out of {target}. What can I use instead?",
    "What can I substitute for {target} in a recipe?",
    "What are the best alternatives to {target}?",
    "I don't have {target} on hand—what works as a replacement?",
]


def load_app_nutrition(csv_path: Path) -> dict[str, dict[str, float]]:
    """
    Load per-100g nutrition from ingredients_per100g.csv keyed by normalized
    matched_term. Averages values if multiple rows share the same matched_term.
    """
    if not csv_path.exists():
        return {}

    buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            term = normalize_term(row.get("matched_term") or "")
            if not term:
                continue
            try:
                entry = {
                    "kcal": float(row["Calories"]),
                    "protein": float(row["Protein"]),
                    "carbs": float(row["Carbohydrates"]),
                    "fat": float(row["Fat"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            buckets[term].append(entry)

    averaged: dict[str, dict[str, float]] = {}
    for term, entries in buckets.items():
        n = len(entries)
        averaged[term] = {
            "kcal": round(sum(e["kcal"] for e in entries) / n, 1),
            "protein": round(sum(e["protein"] for e in entries) / n, 1),
            "carbs": round(sum(e["carbs"] for e in entries) / n, 1),
            "fat": round(sum(e["fat"] for e in entries) / n, 1),
        }
    return averaged


def get_nutrition(
    ingredient_name: str,
    processed_id: str | None,
    app_nutrition: dict[str, dict[str, float]],
    edamam_data: dict,
) -> dict[str, float] | None:
    """
    Look up per-100g nutrition, preferring the app's curated CSV for consistency
    and falling back to Edamam's nested `nutrients` dict.
    """
    norm_name = normalize_term(ingredient_name)
    if norm_name in app_nutrition:
        return app_nutrition[norm_name]

    if processed_id and processed_id in edamam_data:
        nutrients = edamam_data[processed_id].get("nutrients") or {}
        if "ENERC_KCAL" in nutrients:
            return {
                "kcal": round(float(nutrients["ENERC_KCAL"]), 1),
                "protein": round(float(nutrients.get("PROCNT", 0.0)), 1),
                "carbs": round(float(nutrients.get("CHOCDF", 0.0)), 1),
                "fat": round(float(nutrients.get("FAT", 0.0)), 1),
            }
    return None


def get_ingredient_properties(
    processed_id: str | None,
    ingredient_name: str,
    conceptnet_data: dict,
) -> set[str]:
    """
    Extract outgoing common-sense properties/relations (`IsA`, `HasProperty`,
    `UsedFor`) for an ingredient from ConceptNet.
    """
    if not processed_id:
        return set()

    node_info = conceptnet_data.get(processed_id, {})
    edges = node_info.get("edges", [])
    norm_self = normalize_term(ingredient_name)

    properties: set[str] = set()
    for edge in edges:
        rel_obj = edge.get("rel")
        end_obj = edge.get("end")
        rel_label = rel_obj.get("label", "") if isinstance(rel_obj, dict) else str(rel_obj or "")
        end_label = end_obj.get("label", "") if isinstance(end_obj, dict) else str(end_obj or "")
        end_lang = end_obj.get("language", "en") if isinstance(end_obj, dict) else "en"

        if end_lang != "en" or not end_label:
            continue
        if rel_label in {"IsA", "HasProperty", "UsedFor"}:
            cleaned = end_label.strip().lower()
            # Skip incoming edges where the end node is the ingredient itself
            if cleaned and normalize_term(cleaned) != norm_self:
                properties.add(cleaned)

    return properties


def find_shared_trait(
    target_id: str | None,
    sub_id: str | None,
    target_name: str,
    sub_name: str,
    conceptnet_data: dict,
) -> str | None:
    """Return a deterministic shared ConceptNet trait if one exists, else None."""
    target_props = get_ingredient_properties(target_id, target_name, conceptnet_data)
    sub_props = get_ingredient_properties(sub_id, sub_name, conceptnet_data)
    shared = target_props.intersection(sub_props)
    return sorted(shared)[0] if shared else None


def format_nutrition_inline(nutr: dict[str, float] | None) -> str:
    """Format per-100g nutrition concisely, or return empty string if unavailable."""
    if not nutr:
        return ""
    return (
        f" (~{nutr['kcal']:.0f} kcal, {nutr['protein']:.1f}g protein, "
        f"{nutr['carbs']:.1f}g carbs, {nutr['fat']:.1f}g fat per 100g)"
    )


def build_assistant_reply(
    target: str,
    substitutes: list[dict],
    app_nutrition: dict[str, dict[str, float]],
    edamam_data: dict,
    conceptnet_data: dict,
) -> str:
    """
    Build a grounded, non-repetitive assistant response listing ranked
    substitutes for a single target ingredient.
    """
    if len(substitutes) == 1:
        item = substitutes[0]
        sub_name = item["substitution"]
        nutr = get_nutrition(
            sub_name, item.get("substitution_processed_id"), app_nutrition, edamam_data
        )
        trait = find_shared_trait(
            item.get("ingredient_processed_id"),
            item.get("substitution_processed_id"),
            target,
            sub_name,
            conceptnet_data,
        )
        reply = f"A good substitute for {target} is **{sub_name}**{format_nutrition_inline(nutr)}."
        if trait:
            reply += f" Both share the culinary profile of {trait}."
        return reply

    lines = [f"Good substitutes for {target} include:"]
    for item in substitutes:
        sub_name = item["substitution"]
        nutr = get_nutrition(
            sub_name, item.get("substitution_processed_id"), app_nutrition, edamam_data
        )
        trait = find_shared_trait(
            item.get("ingredient_processed_id"),
            item.get("substitution_processed_id"),
            target,
            sub_name,
            conceptnet_data,
        )
        bullet = f"- **{sub_name}**{format_nutrition_inline(nutr)}"
        if trait:
            bullet += f" — shares the profile of {trait}"
        lines.append(bullet)

    return "\n".join(lines)


def build_dataset(
    subs_path: Path,
    app_csv_path: Path,
    edamam_path: Path,
    conceptnet_path: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict]:
    """Group filtered pairs by target ingredient and build train/val ChatML records."""
    with subs_path.open("r", encoding="utf-8") as f:
        subs = json.load(f)
    with edamam_path.open("r", encoding="utf-8") as f:
        edamam_data = json.load(f)
    with conceptnet_path.open("r", encoding="utf-8") as f:
        conceptnet_data = json.load(f)

    app_nutrition = load_app_nutrition(app_csv_path)

    # Group substitutes by target ingredient (preserving ranked order from filter_miskg.py)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for pair in subs:
        target = pair["ingredient"]
        grouped[target].append(pair)

    rng = random.Random(seed)
    targets = sorted(grouped.keys())
    rng.shuffle(targets)

    val_count = max(1, int(round(len(targets) * val_ratio))) if val_ratio > 0 and len(targets) > 1 else 0
    val_targets = set(targets[:val_count])

    train_records: list[dict] = []
    val_records: list[dict] = []
    nutrition_hits = 0
    nutrition_total = 0
    conceptnet_hits = 0

    for target in sorted(grouped.keys()):
        items = grouped[target]
        for item in items:
            nutrition_total += 1
            if get_nutrition(
                item["substitution"],
                item.get("substitution_processed_id"),
                app_nutrition,
                edamam_data,
            ):
                nutrition_hits += 1
            if find_shared_trait(
                item.get("ingredient_processed_id"),
                item.get("substitution_processed_id"),
                target,
                item["substitution"],
                conceptnet_data,
            ):
                conceptnet_hits += 1

        prompt_template = rng.choice(USER_PROMPT_TEMPLATES)
        user_prompt = prompt_template.format(target=target)
        assistant_reply = build_assistant_reply(
            target, items, app_nutrition, edamam_data, conceptnet_data
        )

        # OpenAI / ChatML messages format (compatible with Llama 3.2 & Unsloth chat templates)
        conversation = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply},
            ]
        }

        if target in val_targets:
            val_records.append(conversation)
        else:
            train_records.append(conversation)

    stats = {
        "input_pairs": len(subs),
        "unique_targets": len(grouped),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "nutrition_coverage": f"{nutrition_hits}/{nutrition_total} ({100.0 * nutrition_hits / max(1, nutrition_total):.1f}%)",
        "conceptnet_shared_trait_hits": f"{conceptnet_hits}/{nutrition_total} ({100.0 * conceptnet_hits / max(1, nutrition_total):.1f}%)",
    }
    return train_records, val_records, stats


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert filtered MISKG pairs into Llama 3.2 / Unsloth ChatML JSONL files."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("filtered_substitution_pairs.json"),
        help="Path to filtered substitution pairs JSON (default: filtered_substitution_pairs.json)",
    )
    parser.add_argument(
        "--app-csv",
        type=Path,
        default=Path("ingredients_per100g.csv"),
        help="Path to app nutrition CSV",
    )
    parser.add_argument(
        "--edamam",
        type=Path,
        default=Path("edamam.json"),
        help="Path to edamam.json",
    )
    parser.add_argument(
        "--conceptnet",
        type=Path,
        default=Path("conceptnet.json"),
        help="Path to conceptnet.json",
    )
    parser.add_argument(
        "--output-train",
        type=Path,
        default=Path("llama3_miskg_train.jsonl"),
        help="Output path for training JSONL",
    )
    parser.add_argument(
        "--output-val",
        type=Path,
        default=Path("llama3_miskg_val.jsonl"),
        help="Output path for validation JSONL",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of target ingredients held out for validation (default: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible prompt selection and train/val split",
    )
    args = parser.parse_args()

    train_records, val_records, stats = build_dataset(
        subs_path=args.input,
        app_csv_path=args.app_csv,
        edamam_path=args.edamam,
        conceptnet_path=args.conceptnet,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    write_jsonl(args.output_train, train_records)
    if val_records:
        write_jsonl(args.output_val, val_records)

    print("=== Dataset Generation Summary ===")
    for k, v in stats.items():
        print(f"  {k:30s}: {v}")
    print(f"\nWrote {len(train_records)} train examples to {args.output_train}")
    if val_records:
        print(f"Wrote {len(val_records)} val examples to {args.output_val}")


if __name__ == "__main__":
    main()

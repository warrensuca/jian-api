# Dataset Provenance & Disclosure

## Overview
This dataset is used to fine-tune `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` for ingredient substitutions with flavor and nutritional reasoning.

## Source & Generation Pipeline
1. **Base Pairs (Human/Curated):** Filtered ingredient substitution pairs sourced from the 2024 *Optimizing Ingredient Substitution Using Large Language Models* study (derived from Recipe1MSubs), which was published under the **Creative Commons Attribution (CC BY 4.0)** license.
2. **Data Filtering (AI-Assisted):** A Python script was used as a deterministic cleanup that dropped junk words and duplicates, tagged rows into `asian_chinese` and `everyday_staple`. This script was made to shrink the 44.6k item dataset down to a managable pool or 5862 itmes. AI was then used to further filter down the dataset to 2-3k items, weighing towards Asian cuisine and popular everyday swaps. AI was used for its knowledge on actual culinary judgment to create the final filtered dataset. 
3. **Synthetic Reasoning (AI-Assisted):** The 1–2 sentence flavor/texture and nutritional reasoning for each substitution pair was generated using a teacher LLM (Deepseek V4.1-Pro) grounded on the verified swap pairs. Deepseek was used because its ToS allows model distillation (unlike major labs like OpenAI or Anthropic).
4. **Human Verification:** A random sample of generated rows was manually spot-checked for accuracy, formatting, and tone before training. Final model outputs were evaluated separately using human judgment on held-out prompts.

* Nutritional figures and culinary suggestions are approximate and intended for general cooking guidance, not medical or dietary advice.
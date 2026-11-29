import json
import re
from collections import Counter
from datetime import datetime
from groq import Groq
import secret

# Update this if AI_rogue_like.py uses a different Groq model ID
MODEL_NAME = "openai/gpt-oss-20b"

client = Groq(api_key=secret.KEY)


def call_llm(prompt: str, temperature: float = 0.7) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def run_combat_tests(runs_per_scenario: int = 3) -> list[dict]:
    scenarios = [
        {
            "name": "Healthy Knight (Longsword) vs. Skeleton Grunt",
            "player_status": "HEALTHY",
            "player_desc": "A knight armed with a well-forged longsword.",
            "enemy_name": "Skeleton Grunt",
            "enemy_status": "HEALTHY",
            "enemy_desc": "A weak skeleton armed with a crude knife.",
        },
        {
            "name": "Wounded Knight (Sturdy Long Spear) vs. Greater Necromancer",
            "player_status": "WOUNDED",
            "player_desc": "A knight armed with a Sturdy Long Spear.",
            "enemy_name": "Greater Necromancer",
            "enemy_status": "HEALTHY",
            "enemy_desc": "A powerful sorcerer pulsing with necrotic energy.",
        },
    ]

    combat_logs = []
    for scenario in scenarios:
        for run_idx in range(1, runs_per_scenario + 1):
            prompt = f"""Resolve this turn-based dungeon crawler combat scenario.
Use qualitative damage tags: NONE, LOW, MEDIUM, HIGH, or FATAL.

Player Status: {scenario["player_status"]}
Player Description: {scenario["player_desc"]}

Enemy Name: {scenario["enemy_name"]}
Enemy Status: {scenario["enemy_status"]}
Enemy Description: {scenario["enemy_desc"]}

Respond in this exact format:
Narrative: <1-2 sentences>
DEALT: <NONE/LOW/MEDIUM/HIGH/FATAL>
RECEIVED: <NONE/LOW/MEDIUM/HIGH/FATAL>"""

            print(f"[Combat] {scenario['name']} — Run {run_idx}/{runs_per_scenario}")
            try:
                raw_output = call_llm(prompt)
                print(raw_output)
                combat_logs.append({
                    "type": "combat",
                    "scenario": scenario["name"],
                    "run": run_idx,
                    "output": raw_output,
                })
            except Exception as exc:
                print(f"  Error: {exc}")
                combat_logs.append({
                    "type": "combat",
                    "scenario": scenario["name"],
                    "run": run_idx,
                    "error": str(exc),
                })
            print("-" * 50)

    return combat_logs


def run_item_drop_tests(num_drops: int = 5) -> list[dict]:
    defeated_enemies = [
        ("Bat", "A cave-dwelling bat with leathery wings."),
        ("Necromancer", "A dark spellcaster surrounded by bones."),
        ("Goblin", "A small, scrappy dungeon raider."),
        ("Skeleton Grunt", "A basic animated skeleton warrior."),
        ("Greater Necromancer", "An elite necromancer channeling dark magic."),
    ]

    item_logs = []
    for i in range(num_drops):
        enemy_name, enemy_desc = defeated_enemies[i % len(defeated_enemies)]
        prompt = f"""An enemy was just defeated in a dungeon crawler game.
Generate one dropped item (weapon, potion, scroll, or relic) fitting the enemy.
Keep names varied and avoid just repeating the enemy's name when a creative name fits better.

Defeated Enemy: {enemy_name}
Enemy Description: {enemy_desc}

Respond in this exact format:
Item Name: <name>
Category: <weapon/consumable/relic>
Description: <1 sentence effect or flavor>"""

        print(f"[Item Drop] Defeated {enemy_name} — Run {i + 1}/{num_drops}")
        try:
            raw_output = call_llm(prompt, temperature=0.85)
            print(raw_output)
            item_logs.append({
                "type": "item_drop",
                "defeated_enemy": enemy_name,
                "run": i + 1,
                "output": raw_output,
            })
        except Exception as exc:
            print(f"  Error: {exc}")
            item_logs.append({
                "type": "item_drop",
                "defeated_enemy": enemy_name,
                "run": i + 1,
                "error": str(exc),
            })
        print("-" * 50)

    return item_logs


def print_summary(combat_results: list[dict], item_results: list[dict]) -> dict:
    dealt_counts = Counter()
    received_counts = Counter()
    combat_errors = 0

    for entry in combat_results:
        if "error" in entry:
            combat_errors += 1
            continue
        text = entry.get("output", "")
        dealt_match = re.search(r"DEALT:\s*([A-Z]+)", text)
        received_match = re.search(r"RECEIVED:\s*([A-Z]+)", text)
        if dealt_match:
            dealt_counts[dealt_match.group(1)] += 1
        if received_match:
            received_counts[received_match.group(1)] += 1

    item_names = []
    category_counts = Counter()
    item_errors = 0

    for entry in item_results:
        if "error" in entry:
            item_errors += 1
            continue
        text = entry.get("output", "")
        name_match = re.search(r"Item Name:\s*(.+)", text)
        cat_match = re.search(r"Category:\s*([^\n]+)", text)
        if name_match:
            item_names.append(name_match.group(1).strip())
        if cat_match:
            category_counts[cat_match.group(1).strip().lower()] += 1

    unique_items = len(set(item_names))

    print("\n" + "=" * 50)
    print("SUMMARY OF OBSERVATIONS")
    print("=" * 50)
    print(f"Combat runs: {len(combat_results)} total ({combat_errors} errors)")
    print(f"  DEALT tags:    {dict(dealt_counts) if dealt_counts else 'None parsed'}")
    print(f"  RECEIVED tags: {dict(received_counts) if received_counts else 'None parsed'}")
    print(f"Item drop runs: {len(item_results)} total ({item_errors} errors)")
    print(f"  Generated items: {len(item_names)} ({unique_items} unique names)")
    print(f"  Categories:      {dict(category_counts) if category_counts else 'None parsed'}")
    if item_names:
        print(f"  Sample/all items: {', '.join(item_names)}")
    print("=" * 50)

    return {
        "combat_total": len(combat_results),
        "combat_errors": combat_errors,
        "dealt_tags": dict(dealt_counts),
        "received_tags": dict(received_counts),
        "item_drop_total": len(item_results),
        "item_errors": item_errors,
        "generated_items_count": len(item_names),
        "unique_item_names": unique_items,
        "categories": dict(category_counts),
        "item_names": item_names,
    }


def main():
    print(f"Running automated tests using model: {MODEL_NAME}\n")
    combat_results = run_combat_tests(runs_per_scenario=3)
    item_results = run_item_drop_tests(num_drops=5)
    summary = print_summary(combat_results, item_results)

    report = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "summary": summary,
        "combat_results": combat_results,
        "item_results": item_results,
    }

    output_file = "test_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone! Saved all results and summary to {output_file}.")


if __name__ == "__main__":
    main()
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from groq import Groq, RateLimitError
import secret

# replaced model
MODEL_NAME = "openai/gpt-oss-20b"

# delay beteween requests to avoid per min limit and 429 Too Many Requests error
REQUEST_DELAY_SECONDS = 6.5

client = Groq(api_key=secret.KEY)

COMBAT_SCENARIOS = [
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

DEFEATED_ENEMIES = [
    ("Bat", "A cave-dwelling bat with leathery wings."),
    ("Necromancer", "A dark spellcaster surrounded by bones."),
    ("Goblin", "A small, scrappy dungeon raider."),
    ("Skeleton Grunt", "A basic animated skeleton warrior."),
    ("Greater Necromancer", "An elite necromancer channeling dark magic."),
]


def call_llm(prompt: str, temperature: float = 0.7) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def is_daily_limit(error_message: str) -> bool:
    msg = error_message.lower()
    return (
        "per day" in msg
        or "tpd" in msg
        or "rpd" in msg
        or "daily" in msg
    )


def build_combat_prompt(scenario: dict) -> str:
    return f"""Resolve this turn-based dungeon crawler combat scenario.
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


def build_item_prompt(enemy_name: str, enemy_desc: str) -> str:
    return f"""An enemy was just defeated in a dungeon crawler game.
Generate one dropped item (weapon, potion, scroll, or relic) fitting the enemy.
Keep names varied and avoid just repeating the enemy's name when a creative name fits better.

Defeated Enemy: {enemy_name}
Enemy Description: {enemy_desc}

Respond in this exact format:
Item Name: <name>
Category: <weapon/consumable/relic>
Description: <1 sentence effect or flavor>"""


def summarize_results(combat_results: list[dict], item_results: list[dict]) -> dict:
    dealt_counts = Counter()
    received_counts = Counter()
    for entry in combat_results:
        text = entry.get("output", "")
        if m := re.search(r"DEALT:\s*([A-Z]+)", text):
            dealt_counts[m.group(1)] += 1
        if m := re.search(r"RECEIVED:\s*([A-Z]+)", text):
            received_counts[m.group(1)] += 1

    item_names = []
    category_counts = Counter()
    for entry in item_results:
        text = entry.get("output", "")
        if m := re.search(r"Item Name:\s*(.+)", text):
            item_names.append(m.group(1).strip())
        if m := re.search(r"Category:\s*([^\n]+)", text):
            category_counts[m.group(1).strip().lower()] += 1

    return {
        "combat_total": len(combat_results),
        "dealt_tags": dict(dealt_counts),
        "received_tags": dict(received_counts),
        "item_drop_total": len(item_results),
        "unique_item_names": len(set(item_names)),
        "categories": dict(category_counts),
    }


def save_report(
    filepath: str,
    combat_results: list[dict],
    item_results: list[dict],
    stop_reason: str,
) -> None:
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "stop_reason": stop_reason,
        "summary": summarize_results(combat_results, item_results),
        "combat_results": combat_results,
        "item_results": item_results,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main() -> None:
    os.makedirs("data_runs", exist_ok=True)
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = os.path.join("data_runs", f"results_{run_id}.json")

    combat_results = []
    item_results = []
    combat_idx = 0
    item_idx = 0
    turn = 0
    stop_reason = "Running"

    print(f"Starting alternating batch run using model: {MODEL_NAME}")
    print(f"Saving live progress to: {output_file}\n")

    try:
        while True:
            is_combat = (turn % 2 == 0)

            try:
                if is_combat:
                    scenario = COMBAT_SCENARIOS[combat_idx % len(COMBAT_SCENARIOS)]
                    prompt = build_combat_prompt(scenario)
                    print(f"[Turn {turn + 1}] Combat #{combat_idx + 1}: {scenario['name']}")
                    raw = call_llm(prompt, temperature=0.7)
                    combat_results.append({
                        "turn": turn + 1,
                        "type": "combat",
                        "scenario": scenario["name"],
                        "output": raw,
                    })
                    combat_idx += 1
                else:
                    enemy_name, enemy_desc = DEFEATED_ENEMIES[item_idx % len(DEFEATED_ENEMIES)]
                    prompt = build_item_prompt(enemy_name, enemy_desc)
                    print(f"[Turn {turn + 1}] Item Drop #{item_idx + 1}: Defeated {enemy_name}")
                    raw = call_llm(prompt, temperature=0.85)
                    item_results.append({
                        "turn": turn + 1,
                        "type": "item_drop",
                        "defeated_enemy": enemy_name,
                        "output": raw,
                    })
                    item_idx += 1

                save_report(output_file, combat_results, item_results, "In progress")
                turn += 1
                time.sleep(REQUEST_DELAY_SECONDS)

            except RateLimitError as exc:
                err_text = str(exc)
                if is_daily_limit(err_text):
                    print(f"\n[STOP] Daily limit reached: {err_text}")
                    stop_reason = f"Daily rate/token limit reached: {err_text}"
                    break
                print("  [Pause] Per-minute rate limit hit. Waiting 20s and retrying...")
                time.sleep(20)

            except Exception as exc:
                print(f"\n[STOP] Unexpected error: {exc}")
                stop_reason = f"Error: {exc}"
                break

    except KeyboardInterrupt:
        print("\n[STOP] Manually stopped with Ctrl+C.")
        stop_reason = "Manual stop (KeyboardInterrupt)"

    save_report(output_file, combat_results, item_results, stop_reason)

    summary = summarize_results(combat_results, item_results)
    print("\n" + "=" * 50)
    print("BATCH RUN COMPLETE")
    print("=" * 50)
    print(f"Stop reason:  {stop_reason}")
    print(f"Combat runs:  {summary['combat_total']}")
    print(f"DEALT tags:   {summary['dealt_tags']}")
    print(f"Item drops:   {summary['item_drop_total']} ({summary['unique_item_names']} unique)")
    print(f"Saved file:   {output_file}")
    print("=" * 50)


if __name__ == "__main__":
    main()
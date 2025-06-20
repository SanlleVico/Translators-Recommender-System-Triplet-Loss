
from z3 import *
import csv
import ast
from collections import defaultdict
import pandas as pd

def build_task(src_lang, tgt_lang, sector, max_cost, min_quality, min_experience, required_task_types):
    return {
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "sector": sector,
        "max_cost": max_cost,
        "min_quality": min_quality,
        "min_experience": min_experience,
        "required_task_types": required_task_types
    }

def build_translator(row):
    return {
        "name": row["Translator"],
        "rendiment_scale": float(row["rendiment_scale"]),
        "quality": float(row["average_quality_evaluation"]),
        "cost_per_hour": float(row["average_cost_per_hour"]),
        "src_langs": ast.literal_eval(row["source_languages"]),
        "tgt_langs": ast.literal_eval(row["target_languages"]),
        "experience": int(row["experience"]),
        "task_type_counts": ast.literal_eval(row["task_type_counts"]),
        "industry_sector_counts": ast.literal_eval(row["industry_sector_counts"]),
        "working_days": ast.literal_eval(row["working_days"]),
        "start_working": int(row["start_working"]),
        "end_working": int(row["end_working"])
    }


def load_translators_from_csv(filepath):
    translators = []
    with open(filepath, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            translator = build_translator(row)
            translators.append(translator)
    return translators

def evaluate_translator(task, translator, violation_counter):
    issues = []
    penalty = 0

    # Hard constraints
    if task["src_lang"] not in translator["src_langs"] or task["tgt_lang"] not in translator["tgt_langs"]:
        issues.append("Unsupported language pair")
        violation_counter["Unsupported language pair"] += 1



    is_valid = len(issues) == 0

    # Soft constraints
    if is_valid:
        """
        for sector in task["desired_sectors"]:
            if sector not in translator["industry_sector_counts"]:
                penalty += 4
                violation_counter["Missing desired sector"] += 1
                issues.append("Missing desired sector")
        """
        

    if task["sector"] not in translator["industry_sector_counts"]:
        penalty += 5
        violation_counter["Sector mismatch"] += 1
        issues.append("Sector mismatch")

    """
    working_days_issue_flag = False

    for i, day_required in enumerate(task["required_working_days"]):
        if day_required and not translator["working_days"][i]:
            penalty += 5
            violation_counter["Working days"] += 1
            if not working_days_issue_flag:
                issues.append("Possible lack of availability in required days")
                working_days_issue_flag = True
    """
   
    if translator["experience"] < task["min_experience"]:
        penalty += 10
        violation_counter["Not enough experience"] += 1
        issues.append("Not enough experience")

    if task["required_task_types"] not in translator["task_type_counts"]:   
        penalty += 15
        violation_counter["Missing task type experience"] += 1
        issues.append("Missing task type experience")

    if translator["cost_per_hour"] > task["max_cost"]:
        issues.append("Cost too high")
        penalty += 30
        violation_counter["Cost too high"] += 1

    if translator["quality"] < task["min_quality"]:
        issues.append("Quality too low")
        penalty += 30
        violation_counter["Quality too low"] += 1


    return {
        "translator": translator,
        "suitable": is_valid,
        "issues": issues,
        "penalty": penalty
    }



query = pd.read_csv("last_query_SAT.csv").iloc[0]

print("QUERY REBUDA A SAT SOLVER 4 comentado (last_query_SAT.csv):\n", query)      # -----------------------------------------------------ALEX
print("Columnes presents a last_query.csv:", list(query.index))


task = build_task(
    src_lang=query["source_language"],
    tgt_lang=query["target_language"],
    sector=query["sector"],  # ----------------------------------------------------- ALEX
    max_cost=query["average_cost_per_hour"],  # puedes ajustar estos valores    
    min_quality=query["average_quality_evaluation"],  ####  ---------------------------------------------  ALEX
    min_experience=query["experience"],  # ------------------------------------------------------- ALEX
    required_task_types=query["task_type"] # -----------------------------------------------------ALEX    
)


translators = load_translators_from_csv("top_20_translators.csv")
violation_counter = defaultdict(int)

valid_translators = []
invalid_translators = []

for t in translators:
    result = evaluate_translator(task, t, violation_counter)
    if result["suitable"]:
        valid_translators.append(result)
    else:
        invalid_translators.append(result)

valid_translators.sort(key=lambda r: r["penalty"])

print("\n=== Suitable Translators ===")
for result in valid_translators:
    t = result["translator"]
    print(f"\nTranslator: {t['name']}")
    print(f"Penalty score: {result['penalty']}")
    print("All hard constraints satisfied.")
    if result["penalty"] > 0:
        print("Soft constraint penalties applied:")
        for issue in result["issues"]:
            print(f"  - {issue}")

print("\n=== Unsuitable Translators ===")
for result in invalid_translators:
    t = result["translator"]
    print(f"\nTranslator: {t['name']}")
    print("Did not satisfy the following hard constraints:")
    for issue in result["issues"]:
        print(f"  - {issue}")

print("\n=== Constraint Violation Summary ===")
if violation_counter:
    sorted_violations = sorted(violation_counter.items(), key=lambda x: x[1], reverse=True)
    for constraint, count in sorted_violations:
        print(f"{constraint}: {count} violation(s)")
else:
    print("No violations. All translators matched perfectly!")

# === Métricas adicionales ===

total_translators = len(translators)
total_violations = sum(violation_counter.values())
translators_with_violations = len([r for r in valid_translators + invalid_translators if r["issues"]])

avg_violations_per_translator = total_violations / total_translators if total_translators else 0
percentage_with_violations = (translators_with_violations / total_translators * 100) if total_translators else 0

print("\n=== Additional metrics ===")
print(f"Total translators evaluated: {total_translators}")
print(f"Total constraint violations: {total_violations}")
print(f"Average violations per translator: {avg_violations_per_translator:.2f}")
print(f"Percentage of translators with at least one violation: {percentage_with_violations:.2f}%")

# Average violations per constraint
print("\nAverage violations per constraint:")
for constraint, count in sorted_violations:
    avg = count / total_translators if total_translators else 0
    print(f"{constraint}: {avg:.2f} per translator")



print("\n   ====================")
# Export results to CSV
print("   Exporting SAT results to CSV...")


#############################

# Àlex 

#print("\n\nvalid: ", valid_translators, "\n\nnno valid", invalid_translators, "\n\n translators", translators)

def format_issues(issues):
    if not issues:
        return "No issues"
    return "\n ".join(issues)

def export_sat_results(valid_translators, invalid_translators, translators_list):
    all_rows = []

    # Convertim la llista de dicts a DataFrame i afegim la columna "Translator"
    df_translators = pd.DataFrame(translators_list)
    df_translators["Translator"] = df_translators["name"]

    def build_row(result, is_valid, df):
        t = result["translator"]
        try:
            # Busca per nom
            row = df[df["Translator"].str.lower() == t["name"].lower()].iloc[0].to_dict()
        except IndexError:
            print(f"⚠️ Translator {t['name']} not found in original list")
            row = {
                "Translator": t["name"],
                "rendiment_scale": t.get("rendiment_scale", 0,000),
                "average_quality_evaluation": t.get("quality", 0),
                "average_cost_per_hour": t.get("cost_per_hour", 0),
                "experience": t.get("experience", 0),
                "source_languages": t.get("src_langs", []),
                "target_languages": t.get("tgt_langs", []),
                "start_working": t.get("start_working", 0),
                "end_working": t.get("end_working", 0)
            }

        # Afegim camps del SAT Solver
        row["SAT_valid"] = is_valid
        row["SAT_penalty"] = result["penalty"]
        row["SAT_reasons"] = format_issues(result["issues"])
        return row

    for result in valid_translators:
        all_rows.append(build_row(result, True, df_translators))

    for result in invalid_translators:
        all_rows.append(build_row(result, False, df_translators))

    output_file = "top_SAT_translators.csv"
    pd.DataFrame(all_rows).to_csv(output_file, index=False)
    print(f"Saved SAT translators to {output_file}")




export_sat_results(valid_translators, invalid_translators, translators)

print("   ==========THE END==========")

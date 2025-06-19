from flask import Flask, render_template, request, redirect, url_for, jsonify, Response
import pandas as pd
import subprocess
import os
import ast


app = Flask(__name__)

@app.route('/')
def index():
    df = pd.read_csv("final_dataset.csv")

    def extract_unique_from_lists(column):
        langs = set()
        for val in df[column].dropna():
            try:
                langs.update(ast.literal_eval(val))
            except Exception:
                continue
        return sorted(langs)

    def extract_sectors_from_dict(column):
        sectors = set()
        for val in df[column].dropna():
            try:
                sectors.update(ast.literal_eval(val).keys())
            except Exception:
                continue
        return sorted(sectors)

    source_langs = extract_unique_from_lists("source_languages")
    target_langs = extract_unique_from_lists("target_languages")
    sectors = extract_sectors_from_dict("industry_sector_counts")

    min_cost = max(1, int(df["average_cost_per_hour"].min()))
    max_cost = int(df["average_cost_per_hour"].max()) + 10

    task_types = ['Translation', 'ProofReading', 'PostEditing', 'Miscellaneous']

    return render_template(
        "index.html",
        task_types=task_types,
        source_langs=source_langs,
        target_langs=target_langs,
        sectors=sectors,
        min_cost=min_cost,
        max_cost=max_cost
    )

@app.route('/status')
def status():
    def generate():
        with open("inference_log.txt") as f:
            for line in f:
                yield f"data: {line.strip()}\n\n"
    return Response(generate(), mimetype='text/event-stream')

@app.route("/search", methods=["POST"])
def search():


    expected_fields = [
        "average_cost_per_hour", "task_type", "source_language", "target_language",
        "sector", "average_quality_evaluation", "experience"
    ]
    form_data = {key: request.form.get(key, "") for key in expected_fields}

    # 🔍 DEBUG: Mostra per consola què ha rebut el formulari
    print("🔍 FORMULARI REBUT:")
    for key, value in form_data.items():
        print(f"  {key}: {value}")


    print("Received form data:", request.form)
    form_data = {
        "average_cost_per_hour": request.form.get("average_cost_per_hour", "0"),  # max_cost → average_cost_per_hour
        "task_type": request.form.get("task_type", ""),
        "source_language": request.form.get("source_language", ""),
        "target_language": request.form.get("target_language", ""),
        "sector": request.form.get("sector", ""),
        "average_quality_evaluation": request.form.get("average_quality_evaluation", "0"),
        "experience": request.form.get("experience", "0"),
        #"delivery_date": request.form.get("delivery_date", "")
    }

    print("Form data after processing: -------------------------------------", form_data)


    # 🔍 Neteja prèvia dels camps buits o nuls
    for k in ["average_cost_per_hour", "average_quality_evaluation", "experience"]:
        if not form_data.get(k): form_data[k] = "0"

    for k in ["task_type", "source_language", "target_language", "sector"]:
        if not form_data.get(k): form_data[k] = "unknown"


    df = pd.DataFrame([form_data])
    df.to_csv("last_query.csv", index=False)

    # 2. Crida a inference.py i guarda el log
    with open("inference_log.txt", "w") as f:
        subprocess.call(["python3", "models/inference.py"], stdout=f, stderr=subprocess.STDOUT)


    print("Running inference scripts...")

    try:
        subprocess.run(["python3", "models/inference.py"], check=True)
        #subprocess.run(["python3", "sat4_comentado.py"], check=True)
    except subprocess.CalledProcessError as e:
        return f"Inference failed: {str(e)}"
    
    print("Inference completed successfully. !!! ....")


       
        
    print("Processing TOP results...")




    # RESULTATS DE SAT   -------------- post Hector
    

    import ast

    # Llegeix el CSV generat pel SAT Solver
    df = pd.read_csv("top_SAT_translators.csv")

    
    # name	quality	cost_per_hour	src_langs	tgt_langs	experience	task_type_counts	
    # industry_sector_counts working_days	Translator	SAT_valid	SAT_penalty	SAT_reasons

    expected_columns = ["name", "rendiment_scale",  "quality", "cost_per_hour", "src_langs", "tgt_langs", "experience", "task_type_counts", "industry_sector_counts", "working_days", "start_working", "end_working", "Translator", "SAT_valid", "SAT_penalty", "SAT_reasons"]
    for col in expected_columns:
        if col not in df.columns:
            df[col] = None

    # Converteix columnes que són diccionaris o llistes (si escau)
    dict_cols = ["task_type_counts", "industry_sector_counts", "industry_subsector_counts"]
    list_cols = ["src_langs", "tgt_langs", "working_days"]

    for col in dict_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: ast.literal_eval(x) if pd.notna(x) and isinstance(x, str) else {})

    for col in list_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: ast.literal_eval(x) if pd.notna(x) and isinstance(x, str) else [])

    # Divideix suitable i unsuitable
    suitable = df[df["SAT_valid"] == True].to_dict(orient="records")
    unsuitable = df[df["SAT_valid"] == False].to_dict(orient="records")

    # 🔄 Reanomena columnes per adaptar-les a la plantilla HTML
    rename_map = {
        "Translator": "name",
        "task_type_counts": "task_types",
        "industry_sector_counts": "sectors",
        "SAT_reasons": "reasons"
    }
    df.rename(columns=rename_map, inplace=True)

    # Divideix suitable i unsuitable
    suitable = df[df["SAT_valid"] == True].to_dict(orient="records")
    unsuitable = df[df["SAT_valid"] == False].to_dict(orient="records")


    # Renderitza resultats
    return render_template("results.html", suitable=suitable, unsuitable=unsuitable)


if __name__ == "__main__":
    app.run(debug=True)

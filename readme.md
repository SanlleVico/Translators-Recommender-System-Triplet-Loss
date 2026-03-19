
# Translator Recommendation System

This project implements a sophisticated system for recommending the most suitable translators for a given task. It combines a deep learning-based similarity search with a powerful Satisfiability (SAT) solver to ensure recommendations meet both soft preferences and strict requirements.

## 1\. Project Overview

The system streamlines the process of assigning translation tasks by recommending optimal translators. It works in several stages:

1.  **Data Preprocessing**: Raw translator and task data are cleaned, transformed, and prepared for model consumption.
2.  **Embedding Learning**: A Triplet Neural Network learns to represent tasks and translators as numerical "embeddings" in a shared space, where proximity indicates similarity.
3.  **Similarity Search**: Given a new translation task, the system quickly finds translators with similar characteristics based on their embeddings.
4.  **Constraint-Based Filtering**: A SAT (Satisfiability) solver then rigorously applies predefined hard and soft constraints (e.g., language pairs, cost limits, quality expectations, availability, experience) to the initial recommendations, ensuring the final list meets all criteria.
5.  **User Interface**: A Flask web application provides a simple interface for users to submit tasks and view the recommended translators.

## 2\. Features

  * **Intelligent Translator Matching**: Utilizes deep learning to find nuanced similarities between tasks and translators.
  * **Hard & Soft Constraint Application**: Ensures recommended translators meet strict requirements while also favoring those that best fit desirable criteria.
  * **Scalable Architecture**: Designed with modular components for easy maintenance and potential future expansion.
  * **Web Interface**: User-friendly web application for submitting tasks and viewing results.

## 3\. Repository Structure

```
.
├── models/
│   ├── scrub.py                  # Data preprocessing script
│   ├── train.py                  # Model training script
│   ├── inference.py              # Main inference and recommendation script
│   ├── sat4_comentado.py         # SAT solver for constraint application
│   ├── best_triplet_model.pt     # Trained neural network model (generated after train.py)
│   ├── encoder.pkl               # One-Hot Encoder for categorical features (generated after scrub.py)
│   └── scaler_task.pkl           # StandardScaler for task numerical features (generated after scrub.py)
├── templates/
│   ├── index.html                # User interface for submitting tasks
│   └── results.html              # Displays the recommended translators
├── app.py                        # Flask web application entry point
├── final_dataset.csv             # Raw translator data
├── general.csv                   # Raw task data
├── requirements.txt              # Python dependencies
├── top_20_translators.csv        # Intermediate file: top N similar translators (from inference.py)
├── top_SAT_translators.csv       # Final output: SAT-filtered translators (from sat4_comentado.py)
├── last_query.csv                # Intermediate file: stores the last submitted query (from app.py)
└── last_query_SAT.csv            # Intermediate file: stores the last submitted query for SAT solver (from inference.py)
```

## 4\. Setup and Installation

### Prerequisites

You need Python 3 and `pip` (Python package installer) installed on your system.

To verify your Python and pip installations, open your terminal or command prompt and run:

```bash
python3 --version
pip3 --version
```

If these commands return versions (e.g., `Python 3.9.12`, `pip 21.3.1`), you're good to go. If not, please install Python 3 from [python.org](https://www.python.org/downloads/).

### Environment Setup (Linux/macOS)

1.  **Navigate to the project directory**:
    First, change your current directory to the root of this repository where `app.py` and `requirements.txt` are located.

    ```bash
    cd /path/to/your/project
    ls # To confirm you are in the right directory and see the project files
    ```

2.  **Create a virtual environment**:
    It's highly recommended to use a virtual environment to manage project dependencies. This isolates the project's packages from your system's global Python packages.

    ```bash
    python3 -m venv .venv
    ```

    This command creates a new directory named `.venv` (you can choose any name, but `.venv` is common) within your project.

3.  **Activate the virtual environment**:

    ```bash
    source .venv/bin/activate
    ```

    You should see `(.venv)` or similar in your terminal prompt, indicating the environment is active.

### Environment Setup (Windows)

1.  **Navigate to the project directory**:
    Open your Command Prompt or PowerShell and navigate to the project's root directory.

    ```cmd
    cd C:\path\to\your\project
    dir # To confirm you are in the right directory and see the project files
    ```

2.  **Create a virtual environment**:

    ```cmd
    python -m venv .venv
    ```

3.  **Activate the virtual environment**:

    ```cmd
    .venv\Scripts\activate
    ```

    Your prompt should change to include `(.venv)`.

### Install Dependencies

With your virtual environment activated, install all required Python packages:

```bash
pip install -r requirements.txt
```

This command will install the following libraries:

  * `Flask`
  * `seaborn`
  * `torch`
  * `torchvision`
  * `pandas`
  * `numpy`
  * `scikit-learn`
  * `matplotlib`
  * `joblib`
  * `pytorch-metric-learning`
  * `faiss-cpu` (Note: `z3` is also listed in your requirements, `z3-solver` is the correct package name for Python. Ensure your `requirements.txt` uses `z3-solver` if you encounter issues.)

### Download and add general.csv
Due to its size, the general dataset cannot be uploaded here. To run the model, it is necessary to download the file "Final data for the Project.xlsx" from the Virtual Campus, and save only the file named "Data" as a .csv file with the name "general.csv", and attach it into the main branch of this repository, with all the other datasets.

## 5\. Running the Application

1.  **Generate necessary model files**:
    Before running the Flask app, you need to preprocess your data and train the deep learning model.

    First, ensure your virtual environment is activated (as shown in **Environment Setup** above).

    ```bash
    python models/scrub.py
    python models/train.py
    ```

    These scripts will generate `encoder.pkl`, `scaler_task.pkl`, and `best_triplet_model.pt` in the `models/` directory. These files are essential for the `inference.py` script.

2.  **Start the Flask development server**:
    From the project's root directory (where `app.py` is located), with your virtual environment still active:

    ```bash
    python app.py
    # or python3 app.py (depending on your system's setup)
    ```

3.  **Access the application**:
    Open your web browser and go to:
    [suspicious link removed]

    You can now submit a task query through the web interface.

## 6\. Core Components

### `models/scrub.py`

This script handles the **initial data loading and preprocessing** for both translator and task datasets. It transforms raw data into a numerical format suitable for machine learning models. It also generates essential pre-trained objects like `encoder.pkl` (for one-hot encoding categorical features) and `scaler_task.pkl` (for normalizing numerical features), which are crucial for consistent preprocessing during inference.

### `models/train.py`

This script is responsible for **training the triplet neural network model**. It leverages the preprocessed data from `scrub.py` to learn robust embeddings. The network is trained using a triplet loss, which aims to bring embeddings of tasks assigned to the same translator closer together, while pushing embeddings of tasks assigned to different translators further apart. The trained model state is saved as `best_triplet_model.pt`.

### `model/inference.py`

This is the **main inference script**. Given a new task query (read from `last_query.csv`), it preprocesses the query using the saved `encoder.pkl` and `scaler_task.pkl`, then generates an embedding for the query using the `best_triplet_model.pt`. It then finds the top 20 most similar translators based on their embeddings and saves this intermediate list to `top_20_translators.csv`. Crucially, it then calls the `models/sat4_comentado.py` script to apply further constraints.

### `models/sat4_comentado.py`

This script acts as a **constraint satisfaction solver**. It takes the top 20 translator recommendations from `top_20_translators.csv` and the specific task requirements from `last_query_SAT.csv` (passed by `inference.py`). It applies a series of both **hard constraints** (e.g., must support language pair) and **soft constraints** (e.g., preferred sector experience, quality, cost, experience). Translators failing hard constraints are discarded, while those failing soft constraints incur a penalty. Finally, it sorts the suitable translators by their penalty score and outputs the refined list to `top_SAT_translators.csv`.

## 7\. Data Files

  * `final_dataset.csv`: Contains the raw, comprehensive data about the translators, including their skills, experience, languages, and performance metrics.
  * `general.csv`: Contains raw data about past translation tasks, including task types, language pairs, sectors, and which translator was assigned.
  * `translators.csv`: Contains the raw, comprehensive data about the schedules of the translators, including their starting and ending hours of a working day, and their working days during the week.
  * `translators_costs.csv`: Contains raw data about language pairs that each translator domain, as well as their usual hourly rates.

## 8\. Support Files

  * `requirements.txt`: Lists all Python libraries and their versions required to run this project.
  * `top_20_translators.csv`: An intermediate file generated by `inference.py`, containing the initial top 20 translator recommendations based on embedding similarity.
  * `top_SAT_translators.csv`: The final output file, generated by `sat4_comentado.py`, containing the SAT solver's refined list of suitable translators, ranked by their penalty score.
  * `last_query.csv`: An intermediate file created by `app.py` to store the task query submitted via the web interface, which `inference.py` then reads.
  * `last_query_SAT.csv`: An intermediate file created by `inference.py` to store the task query's details, which `sat4_comentado.py` then reads for constraint checking.

## 9\. UI Files (Web Interface)

  * `templates/index.html`: The main page of the web application where users can input the details of a new translation task.
  * `templates/results.html`: Displays the recommended translators after the inference and SAT solver processes have completed. 

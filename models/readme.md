

## Project Overview

This project implements a system for recommending suitable translators for a given task. It leverages a combination of a deep learning model (specifically, a triplet neural network for embedding tasks) and a SAT (Satisfiability) solver for applying hard and soft constraints.

The workflow generally involves:

1.  **Data Preprocessing**: Cleaning, transforming, and normalizing raw translator and task data.
2.  **Model Training**: Training a neural network to learn embeddings that represent the similarity between tasks and translators.
3.  **Inference**: Given a new task, the system embeds it and finds the most similar translators based on the learned embeddings.
4.  **Constraint Satisfaction**: A SAT solver then filters and ranks these recommended translators based on a set of defined hard and soft constraints (e.g., language pairs, cost, quality, availability).

-----

## File Descriptions

### `models/scrub.py`

This script handles the **initial data loading and preprocessing** for both translator and task datasets. It's responsible for transforming raw data into a numerical format suitable for machine learning models.

**Key functionalities:**

  * **Data Loading**: Reads `final_dataset.csv` (for translators) and `general.csv` (for tasks).
  * **Feature Engineering**:
      * `explode_list_column`: Converts list-like columns (e.g., `source_languages`, `target_languages`, `working_days`) into one-hot encoded features.
      * `explode_dict_column`: Converts dictionary-like columns (e.g., `task_type_counts`, `industry_sector_counts`) into numerical features, representing counts for each category.
  * **Categorical Encoding**: Uses `OneHotEncoder` from `sklearn.preprocessing` to handle categorical features in the task dataset. The fitted encoder is saved as `encoder.pkl` for later use during inference.
  * **Numerical Scaling**: Applies `StandardScaler` to numerical features in both task and translator datasets. The task scaler is saved as `scaler_task.pkl`.
  * **Data Preparation for Training**: Prepares `X_frequent`, `X_rare`, and `y_frequent` which are used by the training script. This includes:
      * Identifying and separating "frequent" translators (those with multiple tasks) from "rare" translators (those with only one task).
      * Mapping rare translator tasks to their nearest frequent translator for better training stability.
  * **Outputs**:
      * `encoder.pkl`: Trained OneHotEncoder for task categorical features.
      * `scaler_task.pkl`: Trained StandardScaler for task numerical features.
      * Exports processed data (`original_X`, `original_y`, `X_frequent`, `X_rare`, `y_frequent`) for use in `train.py` and `inference.py`.

-----

### `models/train.py`

This script is responsible for **training the triplet neural network model**. It takes the preprocessed data from `scrub.py` and learns embeddings that minimize the distance between tasks assigned to the same translator while maximizing the distance between tasks assigned to different translators.

**Key functionalities:**

  * **Metric Learning Setup**: Defines the core components for metric learning:
      * `distance`: Uses `CosineSimilarity` to measure the similarity between embeddings.
      * `mining_func`: Implements `TripletMarginMiner` with "semihard" triplet mining to select informative triplets for training.
      * `loss_func`: Uses `TripletMarginLoss` to optimize the embedding space.
      * `accuracy_calculator`: Configures various evaluation metrics like precision@1, mean average precision, etc.
  * **Neural Network (`EmbeddingNet`)**: Defines the architecture of the embedding network, a simple feed-forward neural network with Batch Normalization and ReLU activations, outputting a 64-dimensional embedding. The output is L2-normalized.
  * **Dataset Class (`TranslatorTaskDataset`)**: A custom PyTorch `Dataset` for handling the task features (`X`) and their corresponding translator labels (`labels`).
  * **Rare Translator Mapping**: Continues the process initiated in `scrub.py` by using `NearestNeighbors` to map samples from rare translators to the closest frequent translator based on their feature space. This is done to ensure there are enough examples per class for triplet mining.
  * **Training Loop**:The training loop iteratively refines a neural network's embeddings over multiple epochs by minimizing a triplet loss, which pulls similar data points closer and pushes dissimilar ones apart. At each epoch, it evaluates the model's performance on a test set, saving the model's state if a new best precision at 1 is achieved.
  * **Outputs**: Saves the trained model's state dictionary as `best_triplet_model.pt`.

-----

### `model/inference.py`

This is the **main inference script** that takes a new task query, processes it, retrieves the top translator recommendations, and then passes them to the SAT solver for final filtering.

**Key functionalities:**

  * **Load Pre-trained Assets**: Loads the trained `best_triplet_model.pt`, `encoder.pkl`, and `scaler_task.pkl` for preprocessing and embedding new task queries. It also loads the initial translator dataset (`final_dataset.csv`).
  * **Model and Dataset Definition**: Re-uses the `EmbeddingNet` and `TranslatorTaskDataset` classes defined in `train.py`.
  * **Embedding Generation**:
      * `get_all_embeddings`: Generates embeddings for all translators present in the `original_dataset` (which includes all translators, unlike the training subset).
  * **Query Preprocessing**:
      * `preprocess_query_task`: Applies the same OneHotEncoder used during training to the new task query.
      * `normalize_query_task`: Applies the same StandardScaler used during training to the preprocessed query.
      * `embed_query_task`: Feeds the preprocessed and normalized query through the loaded `EmbeddingNet` to obtain its embedding.
  * **Translator Retrieval (`retrieve_top_k`)**:
      * Uses `NearestNeighbors` with "cosine" metric to find the `k` most similar translators to the query embedding in the learned embedding space.
      * It intelligently increases the search limit (`current_k`) to ensure it finds `k` *unique* translators, handling cases where multiple tasks might be assigned to the same translator.
  * **Display Translator Information (`display_translator`)**: Prints detailed statistics for the top recommended translators.
  * **Dynamic Query Input**: Reads the latest task query from `last_query.csv`.
  * **Output**:
      * Saves the raw query to `last_query_SAT.csv`.
      * Saves the detailed information of the top 20 recommended translators (before SAT solver filtering) to `top_20_translators.csv`.
      * **Calls `subprocess.run(["python", "models/sat4_comentado.py"])`**: This is a crucial step where the control is passed to the SAT solver script to apply further constraints.


-----

### `model/inference2.py`
This is a modified file adapted so it can compute additional metrics after the SAT filtering. Minimal changes, it also stores the name of the original translator that was assigned to a specific existent task (ground truth). Notice this file is not designed to be used with the User Interface, as it has not been tested and was only used for diagnostics. To run the system use inference.py.

----

### `models/sat4_comentado.py`

This script acts as a **constraint satisfaction solver** that refines the list of recommended translators generated by `inference.py`. It applies both hard (must-have) and soft (preferable) constraints to find the most suitable translators for a given task.

**Key functionalities:**

  * **Task and Translator Data Loading**:
      * Reads the specific task requirements from `last_query_SAT.csv` (the query saved by `inference.py`).
      * Loads the top 20 candidate translators from `top_20_translators.csv`.
  * **`build_task` and `build_translator`**: Helper functions to structure the task and translator data into dictionaries for easier access and constraint checking.
  * **`evaluate_translator`**: This is the core logic for constraint evaluation:
      * **Hard Constraints**: Checks for essential requirements such as matching source and target languages. If any hard constraint is violated, the translator is deemed "unsuitable."
      * **Soft Constraints**: Checks for desirable but not strictly mandatory criteria, such as sector match, minimum experience, task type experience, cost, and quality. Each violation of a soft constraint adds to a `penalty` score.
      * Maintains a `violation_counter` to track how often each constraint is violated across all evaluated translators.
  * **Filtering and Sorting**:
      * Separates translators into `valid_translators` (those who passed all hard constraints) and `invalid_translators`.
      * Sorts the `valid_translators` by their accumulated `penalty` score (lower penalty is better).
  * **Output**:
      * Prints summaries of suitable and unsuitable translators, including their penalty scores and reasons for unsuitability.
      * Prints a summary of all constraint violations.
      * **Exports results to CSV**: The `export_sat_results` function saves a final CSV file named `top_SAT_translators.csv`. This file includes all 20 initial candidates from `inference.py`, augmented with `SAT_valid` (boolean indicating if they passed hard constraints), `SAT_penalty` (their penalty score for soft constraints), and `SAT_reasons` (a list of violated constraints).

-----

### `model/sat5.py`
This is a modified file adapted so it can compute additional metrics after the SAT filtering. Notice this file is not designed to be used with the User Interface, as it has not been tested and was only used for diagnostics. To run the system use sat4_comentado.py.
**Key functionalities:**
* **Additional diagnostic metrics (not present in sat4_comentado.py)**:
 * Constraint Violation Statistics computes and prints:
    *  Total number of translators evaluated.
    *  Total number of constraint violations.
    *  Average number of violations per translator.
    *  Percentage of translators with at least one violation.
    *  Average number of violations per constraint.

* **Original Translator Comparison**:
   * Checks if the original assigned translator appears in the top 20 recommended by the model.
   * Verifies whether the original translator passes all hard constraints of the SAT solver.
   * Compares the original translator's penalty score against the best candidate.
   * Prints whether the original translator is among the most suitable based on constraint satisfaction and penalty.

* **Name Normalization for Matching**:
   * Implements accent-insensitive, lowercase string normalization to robustly compare translator names across datasets.

* **Output**:
   * Full evaluation reports printed to the console for both valid and invalid translators.
   * Prints detailed summaries of constraint violations and diagnostic metrics.
   * Exports results to CSV with the same enriched format as sat4_comentado.py, including:
   * SAT_valid: Whether the translator passed hard constraints.
   * SAT_penalty: Soft constraint penalty score.
   * SAT_reasons: Specific violated constraints.

----

## How to Run

1.  **Ensure all dependencies are installed**:

      * `pandas`
      * `numpy`
      * `scikit-learn`
      * `torch`
      * `pytorch-metric-learning`
      * `joblib`
      * `z3-solver`
      * `matplotlib` (for `scrub.py`, if used for visualization, though not explicitly in the snippet)
      * `seaborn` (for `scrub.py`, if used for visualization)

    You can usually install these via pip:
    `pip install pandas numpy scikit-learn torch pytorch-metric-learning joblib z3-solver`

2.  **Prepare your data**: Make sure `final_dataset.csv` and `general.csv` are in the parent directory of the `models` folder, or adjust the `BASE_DIR` paths accordingly in `scrub.py` and `inference.py`.

3.  **Run the preprocessing script**:

    ```bash
    python models/scrub.py
    ```

    This will generate `encoder.pkl` and `scaler_task.pkl` in the `models` directory.

4.  **Run the training script**:

    ```bash
    python models/train.py
    ```

    This will train the model and save `best_triplet_model.pt` in the `models` directory. (Note: Ensure your `train.py` has a full training loop implemented if it's not just for defining classes).

5.  **Simulate a task query**: Create a `last_query.csv` file in the same directory as `inference.py` (i.e., the project root) with the task details. For example:

    ```csv
    source_language,target_language,task_type,sector,average_cost_per_hour,average_quality_evaluation,experience
    English,Spanish,Translation,Technology,25,4.5,5
    ```

6.  **Run the inference script**:

    ```bash
    python model/inference.py
    ```

    This will read the query, find top translators, save `top_20_translators.csv`, and then automatically execute `models/sat4_comentado.py`.

7.  **Check results**: The final filtered and ranked translators, along with their SAT solver validity and penalty scores, will be saved in `top_SAT_translators.csv`.

-----

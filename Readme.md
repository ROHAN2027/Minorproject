# G2P2C — Glucose Control Simulation & Training Guide

Welcome! This project uses **G2P2C** (a Deep Reinforcement Learning controller) inside the **SimGlucose** Type-1 Diabetes simulator, along with a **Streamlit web console** (`simulation_app.py`) where you can plan meals, scan food photos for carbs, simulate blood glucose, and evaluate insulin controllers.

This guide is written step-by-step so anyone—even on their very first day—can set up, run, train, evaluate, and extend the project.

---

## 1. Codebase Structure

```text
G2P2C/
├── simulation_app.py          # Main Streamlit web app (run simulations, view charts, batch eval)
├── kaggle_train_g2p2c.py      # Script to train G2P2C models locally or on Kaggle GPU
├── food_vision.py             # Groq Vision AI pipeline to estimate carbs from food photos
├── food_database.py           # Nutrition lookup & fuzzy matching (Indian + Western foods)
├── indb.xlsx                  # INDB nutrition Excel database used by food_vision.py
├── requirements.txt           # Python dependencies (pinned for Python 3.13 / .venv)
├── example.env                # Template for your .env configuration file
├── .env                       # Your local config (created from example.env; git-ignored)
│
├── agents/                    # Controller / RL agent implementations
│   ├── g2p2c/
│   │   ├── g2p2c.py           # Main G2P2C PPO + Auxiliary + MCTS planning training loop
│   │   ├── models.py          # ActorCritic, FeatureExtractor (LSTM), GlucoseModel, ActionModule
│   │   ├── parameters.py      # G2P2C hyperparameter defaults (set_args)
│   │   ├── worker.py          # Simulation worker for training & testing rollouts
│   │   └── core.py            # AuxiliaryBuffer, Memory, BGPredBuffer
│   └── std_bb/
│       └── BBController.py    # Standard Basal-Bolus baseline controller
│
├── environments/
│   └── simglucose/            # Bundled UVa/Padova Type-1 Diabetes simulator source
│
├── utils/                     # Simulation helpers & RL environment wrappers
│   ├── core.py                # Environment creation (get_env, get_patient_env), risk_index, logging
│   ├── options.py             # CLI options & reads MAIN_PATH from .env (via python-decouple)
│   ├── pumpAction.py          # Insulin pump wrapper & action scaling (exponential, normal, etc.)
│   ├── statespace.py          # Builds rolling CGM/insulin/meal state vectors for the agent
│   ├── reward_func.py         # Reward shaping functions
│   ├── reward_normalizer.py   # Running reward normalization
│   ├── extended_scenario.py   # Custom & random meal scenario generators
│   └── extended_T1DSimEnv.py  # Extended SimGlucose Gym environment
│
└── trained_weights/           # Trained .pth Actor/Critic weights (git-ignored)
    ├── README.md              # Weight naming & patient ID reference
    ├── g2p2c_adult_002_Actor.pth
    ├── g2p2c_adult_002_Critic.pth
    └── ...                    # Plus resume_checkpoint/ created during training
```

---

## 2. Step-by-Step Setup (For Beginners)

### Step 1: Open a Terminal in `G2P2C`
Open **PowerShell** (Windows) or **Terminal** (macOS/Linux) and navigate into the `G2P2C` folder:

```powershell
cd "C:\path\to\minnor project\G2P2C"
```

### Step 2: Create & Activate a Virtual Environment (`.venv`)
> **Note:** The dependencies in `requirements.txt` are verified with **Python 3.13.5** in `.venv` (if you already have `.venv` in the parent folder, just activate it).

**Windows (PowerShell):**
```powershell
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
```
> **Tip:** If PowerShell blocks `Activate.ps1` with an execution policy error, run:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**macOS / Linux:**
```bash
python3 -m venv ../.venv
source ../.venv/bin/activate
```

### Step 3: Install Required Packages
With `(.venv)` active, install everything from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

### Step 4: Create Your `.env` File
Copy `example.env` to `.env` inside `G2P2C/`:

**Windows (PowerShell):**
```powershell
Copy-Item example.env .env
```
**macOS / Linux:**
```bash
cp example.env .env
```

Now open `G2P2C/.env` in any text editor and set:
1. `MAIN_PATH` — the **full absolute path** to your `G2P2C` folder (for example: `C:\Users\YourName\Desktop\minnor project\G2P2C`).
2. `GROQ_API_KEY` *(optional)* — only needed if you want to use the **Food Vision** photo-to-carbs feature in `simulation_app.py` or `food_vision.py`. You can create a key at [console.groq.com](https://console.groq.com/).

---

## 3. How to Run the Web App (`simulation_app.py`)

Make sure your `.venv` is active and you are inside `G2P2C/`:

```powershell
streamlit run simulation_app.py
```

Your browser will open at `http://localhost:8501`. Inside the app you can:
1. **Pick a Subject** (e.g., `Adult #002`) — only patients that have both `_Actor.pth` and `_Critic.pth` files in `trained_weights/` appear in the dropdown.
2. **Choose a Simulation Horizon** (`30 Hours (+6h Post-Dinner) [Recommended]` is selected by default so dinner has time to settle; `Auto-Extend` runs until recovery or 36h max).
3. **Set Scenario Preset, Meal Variation & Seed**:
   - Choose `Custom Meal Protocol` or one of the built-in 30h report presets (`Normal Meal` or `Meal Variation ±25%`).
   - Adjust **Random Meal Variation (±%)** (`0%` to `50%`) and **Random Seed**.
4. **Configure Meals** (Breakfast, Lunch, Dinner) in two ways:
   - **Manual Entry:** Pick foods from `food_database.py` (Indian & Western dishes) and quantities, or enter total carbs directly.
   - **Scan Photo (AI Food Vision):** Upload a photo, use your webcam, or scan the **Phone QR Bridge** (connects your phone on the same Wi-Fi network via `?mobile_snap=1`) to detect food items and carbs automatically using Groq Vision + `indb.xlsx` + `food_database.py`. Supports `.jpg`, `.jpeg`, `.png`, `.webp`, and `.heic`.
5. Click **Run Simulation** to view:
   - Interactive **Glucose Trace** (`mg/dL`, with `70–180 mg/dL` target band) and **Insulin Delivery** (`U/min`) charts.
   - **Clinical Metrics:** `Mean Blood Glucose`, `Time In Range (TIR 70–180)`, `TAR (>180)`, `TBR (<70)`, `CV (%)`, `LBGI`, `HBGI`, `Risk Index (RI)`, and **Meal Recovery Times**.
6. *(Optional)* Open **Batch Evaluate All Available Adult Patients (Report Table)** at the bottom to run all trained subjects in `trained_weights/` at once and download `.csv` tables.

### Testing Food Vision Standalone
You can also test photo-to-carb detection from the terminal (requires `GROQ_API_KEY` in `.env`):
```powershell
python food_vision.py path\to\food_photo.jpg
```

---

## 4. How to Train Your Own Model (`kaggle_train_g2p2c.py`)

You can train a G2P2C model for any adult patient (`adult#001` through `adult#010`) using `kaggle_train_g2p2c.py`.

### Patient ID Table
| Patient | `--patient_id` | Saved Weight Filenames |
|---|---|---|
| `adult#001` | `20` | `g2p2c_adult_001_Actor.pth` / `g2p2c_adult_001_Critic.pth` |
| `adult#002` | `21` | `g2p2c_adult_002_Actor.pth` / `g2p2c_adult_002_Critic.pth` |
| `adult#003` | `22` | `g2p2c_adult_003_Actor.pth` / `g2p2c_adult_003_Critic.pth` |
| ... | ... | ... |
| `adult#010` | `29` | `g2p2c_adult_010_Actor.pth` / `g2p2c_adult_010_Critic.pth` |

> **Important Note about `.env`:** `kaggle_train_g2p2c.py` rewrites `G2P2C/.env` with `MAIN_PATH=...` when it starts. If you already added `GROQ_API_KEY` to `.env`, back it up or re-add `GROQ_API_KEY` after running training.

### Option A: Quick Local Test (Fast Sanity Check)
Runs a short debug training (`4,000` interactions + `3` validation trials) on CPU to verify the pipeline works:

```powershell
python kaggle_train_g2p2c.py --patient_id 20 --device cpu --debug 1
```

### Option B: Full Training (Local GPU or Kaggle)
Full training runs `800,000` interactions + `500` validation trials (recommended on GPU; note that SimGlucose steps run on CPU so training still takes time):

```powershell
python kaggle_train_g2p2c.py --patient_id 20 --device cuda --debug 0
```

During training, a resume checkpoint (`Actor.pth`, `Critic.pth`, `state.json`) is saved every 5 rollouts in `trained_weights/resume_checkpoint/`. To **resume** from that checkpoint if interrupted:
```powershell
python kaggle_train_g2p2c.py --patient_id 20 --device cuda --debug 0 --resume 1
```

Training logs and intermediate checkpoints go to `results/g2p2c_adult_<num>_seed<seed>/`, and the final weights are copied automatically to `trained_weights/g2p2c_adult_<num>_Actor.pth` and `_Critic.pth`.

### Option C: Training on Kaggle
1. Upload the `G2P2C/` folder as a Kaggle Dataset (or clone your repository into `/kaggle/working/`).
2. Enable **GPU** in the Kaggle notebook settings and install dependencies from `requirements.txt` (if not already present).
3. Run:
   ```bash
   python kaggle_train_g2p2c.py --patient_id 20 --device cuda --debug 0
   ```
4. When finished, download your weights from `/kaggle/working/trained_weights/`.

---

## 5. How to Load & Evaluate Your Trained Model

### Method 1: Evaluate in the Web App (Recommended)
1. Copy both weight files into `G2P2C/trained_weights/` using the exact naming convention:
   ```text
   trained_weights/
   ├── g2p2c_adult_001_Actor.pth
   └── g2p2c_adult_001_Critic.pth
   ```
2. Run `streamlit run simulation_app.py`.
3. Select your patient in the **Subject** dropdown for single-patient charts/metrics, or use **Batch Evaluate All Available Adult Patients** to generate a full summary CSV.

### Method 2: Load & Evaluate in Python
You can also evaluate a trained model directly from a Python script inside `G2P2C/` using the helper functions in `simulation_app.py` (note: `meal_amounts` and `meal_times_minutes` must be **6-element lists** `[breakfast, snack1, lunch, snack2, dinner, snack3]`):

```python
from simulation_app import (
    create_sim_args,
    load_model,
    run_simulation,
    compute_clinical_metrics,
)

# 1. Build simulation arguments for adult#002 (patient_id=21)
args = create_sim_args(
    patient_id=21,
    meal_amounts=[60, 0, 50, 0, 70, 0],          # [B, snack1, L, snack2, D, snack3] in grams
    meal_times_minutes=[450, 0, 840, 0, 1200, 0], # 07:30, -, 14:00, -, 20:00, -
    duration_hours=30.0,
    meal_variance_pct=0.0,                        # 0 = fixed meals, 25 = ±25% random
)

# 2. Load Actor & Critic weights
policy = load_model(
    actor_path="trained_weights/g2p2c_adult_002_Actor.pth",
    critic_path="trained_weights/g2p2c_adult_002_Critic.pth",
    _args=args,
    device="cpu",
)

# 3. Run simulation and print clinical metrics
sim_data = run_simulation(policy, args, device="cpu", seed=100, duration_hours=30.0)
metrics = compute_clinical_metrics(sim_data["glucose"])
print(metrics["numeric"])
```
> **Note:** Importing `simulation_app` in a standalone Python script may print harmless Streamlit `missing ScriptRunContext` warnings in the terminal because `simulation_app.py` sets Streamlit page config at module import time.
> Also, G2P2C saves full PyTorch modules (`torch.save(self.Actor, ...)`), so `ActorCritic` in `agents/g2p2c/models.py` loads them with `weights_only=False`.

---

## 6. How to Add a New Controller in `simulation_app.py`

Right now, `simulation_app.py` only exposes `🤖 G2P2C (AI)` in the **Controller** dropdown. Follow these steps to add your own controller (for example, `BasalBolusController` from `agents/std_bb/BBController.py`, a PID controller, or another RL model):

### Step 1: Create or Import Your Controller
Place your controller in `agents/` (for example, `agents/my_controller/controller.py`).
There are two kinds of controllers:
- **RL controllers** (like `G2P2C` / `ActorCritic`): `get_action(cur_state, feat)` returns a normalized action in `[-1, 1]`, which is converted to insulin rate (`U/min`) via `pump.action(agent_action=..., ...)`.
- **Direct / clinical controllers** (like `BasalBolusController` in `agents/std_bb/BBController.py`): directly output insulin rate in `U/min` (bypass `pump.action(...)`). Note that if you use the built-in `BasalBolusController`, you must also set `args.sampling_rate = 5` on `args` and call `controller.get_action(meal=meal_carbs, glucose=state.CGM)`.

### Step 2: Add It to the Controller Dropdown
In `simulation_app.py`, locate the `Controller` selectbox inside `main()` (around line 1513) and add your option:

```python
controller = st.selectbox(
    'Controller',
    ['🤖 G2P2C (AI)', '💉 Basal-Bolus (Baseline)', '⚡ My Controller'],
    label_visibility='collapsed'
)
```

### Step 3: Load & Run Your Controller
1. **In `main()` (around lines 1883–1895):** Only call `load_model(...)` when `controller == '🤖 G2P2C (AI)'`. For a custom controller, instantiate your controller object instead and pass both `controller` and `policy` (or your controller instance) into `run_simulation(...)`.
2. **In `run_simulation(...)` (around lines 1052–1062):** Update the action selection inside the simulation loop:
   ```python
   if controller_name == '🤖 G2P2C (AI)':
       with torch.no_grad():
           policy_step = policy.get_action(cur_state, feat)
       selected_action = policy_step['action'][0]
       rl_action, pump_action = pump.action(
           agent_action=selected_action,
           prev_state=init_state, prev_info=None
       )
   else:
       # Example for a direct controller returning U/min:
       # (Track previous state/info or pass current CGM & meal carbs)
       pump_action = my_controller.get_action(...)
   ```
   *(Note: before the loop starts, `run_simulation()` currently runs `args.calibration` steps using `std_basal`; keep that calibration block as-is unless your controller calibrates differently.)*
3. **In `_run_batch_for_protocol(...)` (around line 2113, optional):** If you want your new controller to work with the **Batch Evaluate All Available Adult Patients** buttons too, mirror the same `if/else` controller logic there.

---

## 7. Common Issues & Fixes

- **`MAIN_PATH` errors or `decouple.UndefinedValueError`:** Make sure `.env` exists inside `G2P2C/` (copied from `example.env`) and `MAIN_PATH` points to your exact `G2P2C` folder path.
- **No subjects appear in the Subject dropdown:** Check `G2P2C/trained_weights/` for matching file pairs named `g2p2c_adult_XXX_Actor.pth` and `g2p2c_adult_XXX_Critic.pth`.
- **Food Vision says `GROQ_API_KEY not found`:** Add `GROQ_API_KEY=gsk_...` to `G2P2C/.env` and restart Streamlit. (Remember `kaggle_train_g2p2c.py` overwrites `.env`, so re-add the key if you ran training.)
- **PowerShell refuses to activate `.venv`:** Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once in PowerShell.
- **`IndexError` when calling `create_sim_args` manually:** Always pass **6-element** lists for `meal_amounts` and `meal_times_minutes` (e.g., `[60, 0, 50, 0, 70, 0]`).
- **`gym` `Cannot re-register id: simglucose-...` error:** Always pass a fresh unique `env_id` (as `simulation_app.py` does with `uuid.uuid4()`) if calling `utils.core.get_env` multiple times in one process.

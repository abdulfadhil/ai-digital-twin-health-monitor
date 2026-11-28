# AI Driven Digital Twin Health Monitor

A health monitoring prototype for patient profiles, disease risk estimates and simulations that explore alternative inputs.

**Author:** Abdul Fadhil M.<br>
**Project period:** January to March 2026<br>
**Academic submission:** April 2026

This is an academic software project, not a medical device. It must not be used for diagnosis, treatment or clinical decisions.

## Features

* Collects patient measurements, lifestyle details and medical history.
* Stores a digital profile of a patient's current health data and snapshots.
* Estimates heart disease, diabetes and stroke risk with three scikit-learn models.
* Calculates a health score defined by the application and displays recommendations based on rules.
* Runs alternative input scenarios and Monte Carlo simulations.
* Creates dashboard and simulation charts.
* Processes patient records from CSV files.
* Provides a Flask web application with patient accounts and simulated sensor readings through Socket.IO.

The server sensor feed uses simulated data. The browser includes an experimental Web Bluetooth path for selected standard services. No commercial device has been validated.

## Screenshots

The following screenshots demonstrate the application's interface using a demonstration environment. They do not contain real patient data.

### Application Interface

**Login**

![Login](Documentation/Images/Application%20Login.png)

**Dashboard**

![Dashboard](Documentation/Images/Patient%20Dashboard.png)

**IoT Devices**

![IoT Devices](Documentation/Images/Connected%20IoT%20Devices.png)

**Log Today's Data**

![Log Today's Data](Documentation/Images/Daily%20Health%20Data%20Entry.png)

**Risk Analysis**

![Risk Analysis](Documentation/Images/Health%20Risk%20Analysis.png)

**Recommendations**

![Recommendations](Documentation/Images/Health%20Recommendations.png)

**What-If Simulator**

![What-If Simulator](Documentation/Images/What%20If%20Scenario%20Simulator.png)

**History**

![History](Documentation/Images/Patient%20Health%20History.png)

## Project structure

* `data/` contains dataset loading and sample data utilities.
* `models/` contains model training code and saved model files.
* `modules/` contains patient data, prediction, digital twin and simulation logic.
* `utils/` contains shared helpers.
* `tests/` contains automated tests.
* `Documentation/Images/` contains application screenshots.
* `.github/workflows/` contains the automated test workflow.
* `main.py` starts the terminal application.
* `realtime_runner.py` processes patient records from a CSV file.
* `server.py` starts the Flask and Socket.IO application.
* `health_monitor_app.html` contains the patient and administrator interface.
* `dashboard.html` contains the standalone dashboard.
* `config.py` contains application settings.
* `requirements.txt` lists Python dependencies.
* `SECURITY.md` explains security and privacy limits.

## Setup

Use Python 3.13 for the saved model files. The CI workflow also checks Python 3.11, 3.12 and 3.13.

### Create a virtual environment

Run these commands in Windows PowerShell from the project folder.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Start the web application

The application uses SQLite by default and creates the database when it starts.

Set a session secret and administrator password in the current PowerShell session.

```powershell
$env:SECRET_KEY = (python -c "import secrets; print(secrets.token_hex(32))")
$env:ADMIN_USERNAME = "admin"
$env:ADMIN_PASSWORD = "choose-a-strong-local-password"
python server.py
```

Open http://127.0.0.1:5000. Administrator login remains disabled until `ADMIN_PASSWORD` is configured.

The browser loads the Socket.IO client from a CDN. An internet connection is required for that library.

To use MySQL instead of SQLite, set `DATABASE_URL` to a valid SQLAlchemy connection string before starting the server. The database and user must already exist.

### Start the terminal application

```powershell
python main.py
```

### Process a CSV file

```powershell
python realtime_runner.py --input path\to\patients.csv
```

The CSV file must contain the feature columns expected by `DataCollector.from_dict()`.

## Tests

Run the tests from the project folder.

```powershell
python -m unittest discover -s tests -v
```

The tests cover patient data validation, digital twin cloning, prediction output ranges, simulations, dataset validation, CSV processing and frontend integration contracts. The Flask API and Socket.IO tests cover authentication, patient record authorization, password storage and simulated sensor events. Those tests require the dependencies in `requirements.txt`. The test module is skipped when those dependencies are unavailable.

Automated tests do not replace browser testing or physical device testing. Passing software tests does not establish clinical validity or model accuracy.

## Model and data limits

* The saved models were serialized with scikit-learn 1.7.2. This version is pinned in `requirements.txt`.
* The original training datasets and a reproducible evaluation report for the supplied model files are not included.
* Disease datasets are handled separately. An unmeasured diagnosis is unknown, not a negative diagnosis. Training CSV files must contain the exact feature columns and binary outcome for that disease.
* The included data generators create synthetic examples for development. They are not real patient data and do not establish model performance.
* Model probabilities come from the supplied classifiers. They have not been established as calibrated clinical risk estimates.
* The digital twin is a software representation of patient profile data, not a validated physiological simulation.
* Monte Carlo analysis varies input values. It is not a validated disease progression model.
* Backend sensor readings are simulated. Browser Bluetooth support is experimental.

## Security and privacy

Read [SECURITY.md](SECURITY.md) before running the application. Use sample data only. This project has not undergone a professional security assessment. Do not expose it to the public internet or enter real patient information.

## Ownership

This release identifies Abdul Fadhil M. as the project author, based on the author's confirmation. No open source licence is included. Reuse and redistribution are not granted by this repository.

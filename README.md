# AI Driven Digital Twin Health Monitor

[![Tests](https://github.com/abdulfadhil/ai-digital-twin-health-monitor/actions/workflows/tests.yml/badge.svg)](https://github.com/abdulfadhil/ai-digital-twin-health-monitor/actions/workflows/tests.yml)

A healthcare monitoring project developed in March 2026 using Python and machine learning. It combines disease risk prediction, patient health tracking, simulated IoT monitoring, and digital twin concepts in a web application.

## Problem Statement

Health information is often spread across different records and monitoring tools. Tracking health changes and understanding potential risks can therefore be difficult.

## Solution

This project brings health information and machine learning predictions into one dashboard. It uses separate models to estimate the risk of heart disease, diabetes, and stroke. Users can track health measurements, maintain patient profiles, monitor simulated device readings, and explore what-if scenarios to see how changes in health inputs affect predictions.

## Features

- **Disease risk prediction:** Estimates heart disease, diabetes, and stroke risk using saved machine learning models.
- **Patient health tracking:** Maintains patient profiles and health measurements.
- **Digital twin snapshots:** Supports patient-specific health state tracking.
- **Simulated IoT monitoring:** Displays simulated device readings; physical-device integration is experimental.
- **What-if simulation:** Explores how changes in health inputs affect model predictions.
- **Data visualisation:** Presents health information through dashboard views and charts.

## Screenshots

### Patient Dashboard

![Patient Dashboard](Documentation/Images/Patient%20Dashboard.png)

### What-If Scenario Simulator

![What-If Scenario Simulator](Documentation/Images/What%20If%20Scenario%20Simulator.png)

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Scikit-learn | Machine learning |
| Flask | Web application |
| Flask-SocketIO | Real-time communication |
| Flask-SQLAlchemy | Database integration |
| SQLite / MySQL | Data storage |
| NumPy and Pandas | Data processing |
| Matplotlib | Data visualisation |
| Imbalanced-learn | Handling imbalanced datasets |
| HTML, CSS, JavaScript | Frontend |

## Getting Started

### Requirements

- Python 3.13
- Git
- A web browser

### 1. Clone the repository

```bash
git clone https://github.com/abdulfadhil/ai-digital-twin-health-monitor.git
cd ai-digital-twin-health-monitor
```

### 2. Create a virtual environment

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

From the project root directory, run:

```bash
python server.py
```

Open the application in your browser:

http://127.0.0.1:5000

The main application runs through `server.py`. The project also includes `main.py` for command-line execution and `realtime_runner.py` for CSV-based batch processing. `dashboard.html` can be opened separately in a browser.

## Project Structure

```text
ai-digital-twin-health-monitor/
├── data/
├── models/
│   └── saved/
├── modules/
├── tests/
├── utils/
├── Documentation/
│   └── Images/
├── config.py
├── dashboard.html
├── health_monitor_app.html
├── main.py
├── realtime_runner.py
├── server.py
├── requirements.txt
├── verify_windows.ps1
├── .gitignore
├── LICENSE
└── README.md
```

## Limitations

This is an academic prototype. Model predictions are not clinically validated or medical diagnoses. Device readings are simulated, Bluetooth support is experimental, and the digital twin is not a validated physiological simulator. The original training datasets and a separate model evaluation report are not included in this repository.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

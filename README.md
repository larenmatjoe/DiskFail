# DiskFail: Disk Health Monitoring & Failure Prediction

DiskFail is a full-stack system for monitoring disk health, extracting SMART data, and predicting disk failures using machine learning. It consists of three main components:

- **Client**: Extracts disk health data using the `smartctl` tool.
- **Server**: Provides a machine learning API for disk failure prediction.
- **WebUI**: A modern frontend dashboard for visualization and management.

![webui dark](https://codeberg.org/larenmat/diskfail/raw/branch/main/media/webui.png)
![webui light](https://codeberg.org/larenmat/diskfail/raw/branch/main/media/webui-light.png)
![webui compact](https://codeberg.org/larenmat/diskfail/raw/branch/main/media/webui-compact.png)

---

## Features

- **SMART Data Extraction**: Collects disk health metrics from local devices.
- **ML-Based Failure Prediction**: Predicts disk failures using trained models.
- **REST API**: Server exposes endpoints for prediction and data ingestion.
- **Frontend Dashboard**: Visualizes disk status, predictions, and historical trends.
- **Extensible Pipeline**: Modular ML pipeline for training, tuning, and inference.

---

## Architecture

```
Client (Python) <--> Server (Python ML API) <--> WebUI (Next.js/React)
```

- **Client**: Runs on monitored machines, extracts SMART data, sends to server.
- **Server**: Receives data, preprocesses, predicts failures, stores results.
- **WebUI**: Connects to server API, displays disk health and predictions.

![architecture](https://codeberg.org/larenmat/diskfail/raw/branch/main/media/architecture.png)
---

## Installation

### Prerequisites

- Python 3.8+
- Node.js 18+ (for WebUI)
- `smartmontools` (for SMART data extraction)
- Recommended: Linux environment

### Clone the repository

```bash
git clone https://codeberg.org/larenmat/diskfail.git
cd diskfail
```

### Python Dependencies

```bash
pip install -r requirements.txt
```

or
```bash
sudo apt install python3-numpy python3-pandas python3-scikit-learn python3-requests
```

### WebUI Dependencies

```bash
cd src/webui
npm install
```

---

## Usage

### 1. SMART Client

Extract disk health data and send to server:

```bash
python src/client/client.py --list           # List available devices
python src/client/client.py --device /dev/sda # Get SMART data for device
```

### 2. ML Server

Start the prediction API:

```bash
python src/server/server.py
```

### 3. WebUI Dashboard

Run the frontend locally:

```bash
cd src/webui
npm run dev
```
Visit [http://localhost:3000](http://localhost:3000) in your browser.

---

## Dependencies

- Python: `pandas`, `numpy`, `scikit-learn`, `joblib`, `requests`
- WebUI: See `src/webui/package.json` for full list (React, Next.js, Radix UI, TailwindCSS, etc.)

---

## Project Structure

```
diskfail/
  ├── requirements.txt
  ├── src/
      ├── client/      # SMART data extraction
      ├── server/      # ML API & pipeline
      └── webui/       # Frontend dashboard
```

---

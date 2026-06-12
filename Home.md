# EquipSense: Intelligent Predictive Maintenance Assistant for Industrial Equipment


## Project Overview

EquipSense is an audio-based predictive maintenance system designed to detect abnormal pump behavior from machine sound recordings. The system uses machine learning, anomaly detection, maintenance report retrieval, and a Streamlit web application to help identify whether a pump sound is normal or abnormal and provide actionable maintenance recommendations.

### Problem Statement

Industrial machines such as pumps, motors, and other rotating euipment often operate continuously in warehouses and manufacturing environments, making them vulnerable to gradual mechanical degradation over time. Early-stage issues such as bearing wear, misalignment, cavitation, and loose mounting often appear first as subtle acoustic changes before they become visually noticeable or lead to serious system failure.

Traditional maintenance strategies are typically based on scheduled inspections, which can result in unplanned downtime, higher maintenance costs, reduced operational efficiency, and increased safety risks. So, there is growing need for intelligent system that can detect early warning signs and provide actionable insights.

### Proposed Solution

EquipSense, an intelligent predictive maintenance assistant that uses audio-based machine learning to detect anomalies and integrates machine-specific maintenance history with LLM to generate context-aware repair recommendations. EquipSense provides an end-to-end system with:

* Early fault detection
* Context-aware diagnosis
* Recommended repair actions
* Urgency assessment for maintenance

### Objectives

1. To develop an audio-based machine learning model capable of classifying machine conditions as normal or abnormal.
2. To detect abnormal acoustic patterns that may indicate potential mechanical issues in industrial equipment.
3. To integrate machine-specific maintenance history to support contextual maintenance reasoning and generate practical maintenance recommendations based on prediction results and historical records.

### Application Scope

The current implementation is validated using industrial pump audio data. However, the overall framework is intended to be adaptable to industrial equipment with rotating, repetitive, or mechanically active components. This includes equipment such as electric motors, compressors, conveyor systems, HVAC and ventilation units, and other manufacturing machinery. The system is designed to identify abnormal acoustic patterns associated with common mechanical issues in rotating industrial machinery.

### Technology Stack

| Component | Technology Used |
|---|---|
| Programming Language | Python |
| Web Application | Streamlit |
| Audio Processing | Librosa |
| Machine Learning | Scikit-learn |
| Supervised Model | Random Forest Classifier |
| Anomaly Detection | IsolationForest |
| Retrieval System | TF-IDF, Cosine Similarity |
| Recommendation | Gemini LLM, Rule-Based Fallback |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Streamlit Charts |
| Dataset | MIMII Industrial Machine Sound Dataset |

## Poster

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/7c516565-1731-49d3-96d4-dccee1da475c" 
    alt="Capstone Poster" 
    width="700"
  />
</p>

## System Architecture

EquipSense is designed as a modular application where each part of the system has a clear responsibility.

### System Workflow

The proposed system follows a multi-stage architecture that transforms raw machine audio into actionable maintenance recommendations. The workflow consists of six major components: audio processing, machine learning based condition detection, maintenance history integration, LLM based recommendation generation and decision logic.

### Input Sources

| Input Type | Description |
|---|---|
| File Upload | Upload a single `.wav` file |
| Dataset Clip | Select from labelled local dataset |
| Live Record | Record audio using browser microphone |
| Batch Upload | Analyze multiple `.wav` files |
| Session History | Review previously analyzed clips |

### Output

For each audio clip, the system displays:

- Prediction: Normal or Abnormal.
- Risk level: Normal, Warning, or Critical.
- Confidence score or anomaly score.
- Similar past maintenance reports.
- Maintenance recommendation.
- Waveform visualization.
- Log-Mel spectrogram.
- Session history entry.

### System Architecture Diagram

```text
                ┌──────────────────────┐
                │      WAV Audio        │
                └──────────┬───────────┘
                           │
                           v
                ┌──────────────────────┐
                │  Feature Extraction   │
                │     74-Dim Vector     │
                └──────────┬───────────┘
                           │
                           v
                ┌──────────────────────┐
                │    StandardScaler     │
                └──────────┬───────────┘
                           │
             ┌─────────────┴─────────────┐
             v                           v
┌────────────────────────┐   ┌────────────────────────┐
│ Random Forest Model    │   │ IsolationForest Model   │
│ Supervised Prediction  │   │ Anomaly Detection       │
└────────────┬───────────┘   └────────────┬───────────┘
             │                            │
             └─────────────┬──────────────┘
                           v
                ┌──────────────────────┐
                │  Risk Level Output    │
                └──────────┬───────────┘
                           │
                           v
                ┌──────────────────────┐
                │ TF-IDF Report Search  │
                └──────────┬───────────┘
                           │
                           v
                ┌──────────────────────┐
                │ Recommendation System │
                └──────────┬───────────┘
                           │
                           v
                ┌──────────────────────┐
                │   Streamlit Web App   │
                └──────────────────────┘
```

## Data Pipeline 

### Dataset

EquipSense uses the MIMII industrial machine sound dataset https://zenodo.org/records/3384388. The dataset is made available by Hitachi,Ltd under Creative Commons Attribution Share Alike 4.0 International (CC BY-SA 4.0) license. The project utilizes a publicly available industrial pump audio dataset consisting over 12,000 labeled audio samples categorized into normal and abnormal operating conditions across multiple machines.

### Audio Processing

Audio is loaded using `librosa`. Each audio signal is converted into a set of representative acoustic features that capture both frequency and time-domain characteristics of machine behavior.

```python
audio, sr = librosa.load(path, sr=16000, duration=5)
```

This means:

- Audio is resampled to 16 kHz.
- Only the first 5 seconds are used.
- Longer clips are truncated.
- Shorter clips are loaded as available.

### Feature Extraction

Each audio clip is converted into a 74-dimensional feature vector.

| Feature Block | Summary Statistics | Output Dimensions |
|---|---|---|
| MFCC | Mean and standard deviation | 40 |
| Chroma | Mean and standard deviation | 24 |
| Spectral Centroid | Mean and standard deviation | 2 |
| Spectral Bandwidth | Mean and standard deviation | 2 |
| Spectral Rolloff | Mean and standard deviation | 2 |
| Zero Crossing Rate | Mean and standard deviation | 2 |
| RMS Energy | Mean and standard deviation | 2 |
| Total |  | 74 |

### Why These Features Are Useful

- **MFCC (Mel-Frequency Cepstral Coefficients):** Captures the overall sound texture of the machine.
- **Chroma:** Captures tonal and harmonic patterns.
- **Spectral Centroid:** Indicates where the center of sound energy is located.
- **Spectral Bandwidth:** Measures how spread out the frequency content is.
- **Spectral Rolloff:** Helps identify high-frequency sound changes.
- **Zero Crossing Rate:** Useful for detecting noisy or rough sounds.
- **RMS Energy:** Captures loudness and intensity changes.

### Scaling

Features are scaled using `StandardScaler` before being passed into the models. 

## Machine Learning Models

EquipSense includes two machine learning models because real-world predictive maintenance can have different data availability situations.

### Model 1: Supervised Random Forest Classifier

The supervised model is used when labelled normal and abnormal examples are available.The model predicts whether the pump audio clip is normal or abnormal.

### Model Artifact

```text
models/pump_audio_classifier_groupaware.pkl
```

### Scaler Artifact

```text
models/pump_audio_scaler_groupaware.pkl
```

### Decision Rule

```python
prob_abnormal = model.predict_proba(features_scaled)[0, 1]
prediction = "Abnormal" if prob_abnormal >= threshold else "Normal"
```

The default threshold is `0.50`, but it can be changed in the Streamlit sidebar.

### Risk Band

| Abnormal Probability | Risk Level |
|---|---|
| Less than 0.30 | Normal |
| 0.30 to 0.59 | Warning |
| 0.60 or higher | Critical |

### Supervised Model Results

| Metric | Value |
|---|---|
| Accuracy | 0.895 |
| ROC-AUC | 0.821 |
| PR-AUC | 0.616 |

### Model 2: IsolationForest Anomaly Detector

The anomaly detector is useful when only normal machine recordings are available.The model identifies whether a pump sound is unusual compared to normal pump behavior.

### Model Artifact

```text
models/pump_audio_anomaly_model.joblib
```

### Scaler Artifact

```text
models/audio_scaler_anomaly.joblib
```

### Threshold Artifact

```text
models/pump_thresholds_anomaly.joblib
```

### Anomaly Score

IsolationForest returns higher values for normal points. SafeSight converts this into an anomaly score:

```python
score = -model.decision_function(features_scaled)[0]
```

Higher score means more anomalous.

### Thresholds

| Threshold | Percentile | Value |
|---|---|---|
| Warning | 90.0 | -0.0209 |
| Critical | 97.5 | 0.0067 |

### Anomaly Model Results

| Metric | Value |
|---|---|
| Test Samples | 3,067 |
| Normal Samples | 2,713 |
| Abnormal Samples | 354 |
| ROC-AUC | 0.638 |
| PR-AUC | 0.176 |

## Evaluation Results

### Test Split Summary

| Quantity | Value |
|---|---|
| Total Samples | 3,067 |
| Normal Samples | 2,713 |
| Abnormal Samples | 354 |
| Normal Percentage | 88.5% |
| Abnormal Percentage | 11.5% |

The dataset is imbalanced because most machine sounds are normal. This is realistic for predictive maintenance.

### Supervised Model Evaluation

| Metric | Value |
|---|---|
| Accuracy | 0.895 |
| ROC-AUC | 0.821 |
| PR-AUC | 0.616 |

### Anomaly Detector Evaluation

| Metric | Value |
|---|---|
| ROC-AUC | 0.638 |
| PR-AUC | 0.176 |
| Normal Risk Count | 2,655 |
| Warning Risk Count | 309 |
| Critical Risk Count | 103 |

### Per-Pump Performance

| Pump | Samples | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| pump1 | 1,149 | 0.729 | 0.250 |
| pump3 | 1,918 | 0.576 | 0.146 |

### Per-Machine Performance

| Machine | Samples | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| pump1_id_00 | 1,149 | 0.729 | 0.250 |
| pump3_id_02 | 1,116 | 0.601 | 0.133 |
| pump3_id_04 | 802 | 0.545 | 0.165 |

### Key Interpretation

- The supervised model performs better than the anomaly detector.
- The anomaly detector is still useful when labelled abnormal data is unavailable.
- PR-AUC is important because abnormal samples are the minority class.
- Performance varies by machine group.
- Some machines require machine-specific calibration.


## Maintenance History Integration

To support more context-aware reasoning, the system incorporates machine-specific maintenance history. This enables the system to connect the current audio prediction with relevant prior maintenance events, previously observed issues and earlier repair actions.

### Reports Dataset

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/fe4bd474-c193-48ed-bd30-0afae2851f5e" 
    alt="Normal Audio Sample" 
    width="400"
  />
  &nbsp;&nbsp;
  <img 
    src="https://github.com/user-attachments/assets/a2d621da-2bee-4480-9ca2-1d0d01afcef9" 
    alt="Abnormal Audio Sample" 
    width="400"
  />
</p>

The report is based on simulation of realistic maintenance history. The system uses:

```text
reports/synthetic_maintenance_reports.csv
```

### Report Columns

| Column | Description |
|---|---|
| `report_id` | Unique maintenance report ID |
| `pump` | Pump group |
| `machine_id` | Machine ID |
| `date` | Report date |
| `issue_type` | Maintenance issue |
| `technician_notes` | Observed symptoms |
| `repair_action` | Recommended or completed action |
| `downtime_hours` | Downtime caused by the issue |
| `severity` | Severity level |

### Retrieval Method

The retrieval system uses:

- TF-IDF vectorization
- Cosine similarity
- Pump and machine filtering

### Retrieval Process

1. Load maintenance reports.
2. Create text representation for each report.
3. Build a TF-IDF matrix.
4. Create a query from model prediction and risk result.
5. Filter by pump and machine ID.
6. Return top-k most similar reports.

### LLM-Based Recommendation System

The structured maintenance context, along with the machine learning prediction is provided to large language model using Google Gemini API. The LLM generates a technician-oriented recommendation that includes:
* probable cause of the abnormal condition
* recommended repair
* initial inspection steps
* urgency level for maintenance response

### Example Recommendation

```text
1. Most likely issue: Bearing wear
2. Evidence from history: Similar reports mention grinding noise and increased vibration.
3. Recommended fix: Inspect and replace worn bearings. Check lubrication level.
4. First inspection step: Listen near the bearing housing and check for abnormal vibration.
5. Urgency: High
```

## Web Application

EquipSense includes a Streamlit web app that makes the machine learning pipeline interactive and easy to demonstrate.

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/7f29e198-c66f-4214-a2d4-c15d86164d00" 
    alt="Original Audio Sample" 
    width="1200"
  />
</p>

### Sidebar Controls

| Control | Purpose |
|---|---|
| Inference Mode | Choose Supervised or Anomaly |
| Supervised Threshold | Adjust abnormal probability threshold |
| Pump Group | Select pump group |
| Machine ID | Select machine ID |
| Reports to Retrieve | Choose number of similar reports |
| Use Gemini | Enable or disable LLM recommendation |
| Gemini API Key | Enter API key if needed |

### Upload Tab

The Upload tab allows users to upload a single `.wav` file.

The app then:

1. Plays the audio.
2. Extracts features.
3. Runs inference.
4. Retrieves similar reports.
5. Generates a recommendation.
6. Displays waveform and spectrogram.

### Dataset Tab

The Dataset tab allows users to evaluate labelled clips.

It supports:

- Dataset count summary
- Machine filtering
- Ground-truth label filtering
- Single-clip testing
- Batch evaluation
- Accuracy, precision, recall, and F1-score
- CSV export

### Live Record Tab

The Live Record tab allows users to record audio from the browser microphone.

### Batch Tab

The Batch tab allows users to upload and analyze multiple `.wav` files.

The result table includes:

- File name
- Prediction
- Risk level
- Score
- Confidence
- Top retrieved issue

### Session History Tab

Each analysis is saved in session history.

The session history includes:

- Timestamp
- Source
- Pump
- Machine ID
- Mode
- Prediction
- Risk
- Score
- Confidence

### Results

These results were tested and evaluated using audio samples from the MIMII dataset.

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/ddf49576-b10e-4e20-b073-879c707460cd" 
    alt="Normal Audio Sample" 
    width="1200"
  />
</p>

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/892463ed-18e6-41f5-9191-cab2967e1a73" 
    alt="Critical Audio Sample" 
    width="1200"
  />
</p>

These audio samples were collected from equipment within campus facilities and used to test the trained model. The system successfully predicted the equipment condition from these real-world samples.

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/629ccc56-cb3d-402c-ba91-9b2741ab932d" 
    alt="Original Critical Audio Sample" 
    width="1200"
  />
</p>

<p align="center">
  <img 
    src="https://github.com/user-attachments/assets/5bf0daff-8e28-40bf-b062-12d7c32691f4" 
    alt="Original Normal Audio Sample" 
    width="1200"
  />
</p>

## Future Improvements 

1. Use Real Maintenance Reports: Replace synthetic reports with real maintenance logs from a CMMS system.

2. Add Time-Aware Features: Current features use mean and standard deviation. Future versions could include:
- Delta MFCC
- Delta-delta MFCC
- Rolling window features
- Time-series features
- Log-Mel spectrogram CNN features

3. Train Deep Learning Models: Possible future models:
- CNN on spectrograms
- CRNN
- Audio transformer
- Autoencoder anomaly detector

4. Add Per-Machine Calibration: A future version could allow technicians to record healthy machine audio and recalibrate thresholds for that specific machine.

5. Add Streaming Inference: Instead of analyzing fixed 5-second clips, the system could support continuous monitoring with sliding windows.

6. Build Fleet Dashboard: A fleet dashboard could show:
- Pump ID
- Latest prediction
- Current risk level
- Last critical alert
- Recent anomaly trend
- Last maintenance action

7. Add Work Order Integration: The app could integrate with:
- CMMS platforms
- Email alerts
- Work order systems
- Technician assignment workflows

## Team

* Sadiksha Chitrakar
* Nischal Subedi
* Kalam Uddin

## Repository

```text
https://github.com/sadikshachitrakar/EquipSense.git
```

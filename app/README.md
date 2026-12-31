# Crime Detection System - Exploring Sequential Modeling for Real-Time Multiclass Crime Detection 

This repository contains the Dash web application of Crime Detection System in which the users upload the desired CCTV videos or surveillance videos in the app and it will differentiate into four main classifications are as shown below: 

- ✅ Normal  
- ⚠️ Robbery  
- ⚠️ Fighting  
- ⚠️ Shooting 

The system integrates a deep learning model (ResNet50 + LSTM) with a modern Dash web interface to provide real-time crime detection and visualization.

## Features

- Upload and analyze surveillance videos
- Color-coded detection results
- Modern UI design with multi-page navigation
- Real-time inference using PyTorch
- Confidence score display

## Model Architecture

| Component | Description |
|----------|-------------|
| ResNet50 | Extracts spatial features from each video frame |
| LSTM | Learns temporal patterns from frame sequences |
| Softmax | Produces class probabilities |

### Output Classes

0 → Normal
1 → Fighting
2 → Robbery
3 → Shooting

## Installation and Set Up Instructions

First of all, download the folder "SheDetects Crime" which contains the essential files for app implementation. The structure of the folder is shown below.

```bash

model/
   resnet50_lstm_partial_best.pth

uploads/

app.py
README.md

```
1. The folder, "model" contains the file of the trained resnet50_lstm model.

2. The "uploads" folder will temporarily save the videos that the users upload for analysis.

3. The "app.py" file is the main file in which Dash web application will be run on browser.

4. A "README.md" file will contain all the necessary installations, set up instructions, and the manual guide to run the web application.


### Set up Virtual Environment 

Call a new terminal/powershell in the project folder and prompt the code given below to set up a new virtual environment.

Create Virtual Environment:
```bash
python -m venv venv
```

Activation: On Windows
```bash
.venv\Scripts\activate
```

Activation: On Mac/Linux
```bash
source venv/bin/activate
```

### Install required libraries in the venv
Run these codes step by step in the terminal to run the napplication. 

```bash

pip install dash
pip install torch torchvision torchaudio
pip install opencv-python
pip install pillow
pip install numpy
pip install tqdm
pip install psutil
pip install GPUtil

```

If OpenCV causes issues, run the following code instead:

```bash
pip install opencv-python-headless
```

## Running the app.py

Within the project directory, enter the prompt as given below to run the application: 

```bash
python app.py
```
Then you will be able to see the following link as shown below. By following the link, you will be directed to the browser that shows the interface of the web application.

```bash
Dash is running on http://127.0.0.1:8050/
``` 

Once you wish to stop running the app, press "Ctrl+C" in the terminal to end. 

## Usage of the web application:

When the user enters the link provided, the home page will be firstly introduced with the introductory statements and the option, "Start Detection" to upload video for analysis will be displayed. 

Step 1: Click "Start Detection" button.

Step 2: Click or drag a video into the upload video box, and click "Analyze Video". 

Step 3: After some time, the classification result will be given whether it is "Normal", "Fighting", "Robbery" or "Shooting" along with their confidence percentage. 

## Conclusion: 

Upon using this web application, users will be able to protect their assets securely and be priorly notified of the dangers that they could encountered by various crimes nowadays. Although there exists some rooms for improvements in real-life crime detection, this web application can be used conveniently by everyone due to its simple structure and clear statements.   
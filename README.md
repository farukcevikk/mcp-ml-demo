# MCP ML Demo

A local ML workflow demonstrating **Model Context Protocol (MCP)** with an Iris
classification model. Train a scikit-learn classifier, inspect its evaluation
results, and make predictions through the official Python MCP SDK over stdio.

The demo requires no API key or LLM account. Internet access is needed to install
dependencies; training and inference then run locally using the Iris dataset
bundled with scikit-learn.

| MCP primitive | Exposed name | Purpose |
| --- | --- | --- |
| Resource | `model://metadata` | Read model information, ordered features, classes, and test metrics as JSON. |
| Tool | `predict` | Run inference and return a species, its probability, and probabilities for all classes. |
| Tool | `get_model_metrics` | Fetch the latest saved evaluation results. |
| Prompt | `analyze_prediction` | Render instructions for explaining an actual prediction. |

The client explicitly selects the tools to call and prints the rendered prompt.
It does not call an LLM or generate an explanation.

## Architecture

```text
train.py
  |-- bundled Iris data (150 flowers, 4 measurements in cm)
  |-- stratified split: 120 training / 30 test samples, seed 42
  |-- StandardScaler -> LogisticRegression
  `-- saves model.joblib + metrics.json
                    ^
                    | reads local artifacts
                 server.py  (official mcp SDK / FastMCP)
                    ^
                    | MCP messages over stdin/stdout
                    | no HTTP listener or API key
                 client.py  (official MCP client SDK)
                    `-- discovery, resource read, tool calls, prompt retrieval
```

## Project structure

```text
README.md          Project overview, setup, usage, and sample output
requirements.txt   Three pinned direct dependencies and one compatibility pin
.gitignore         Excludes virtualenv, caches, and generated artifacts
train.py           Train, evaluate, and save the model and metrics
server.py          One MCP resource, two tools, and one prompt
client.py          Standalone MCP demo; starts and stops the server itself
```

`model.joblib` and `metrics.json` are generated locally by training and are not
committed. Metrics include accuracy, macro F1, a confusion matrix, feature names,
class names, split sizes, seed, and the scikit-learn version. Retraining overwrites
both files. Scaling is fitted only on training data.

## Setup and installation

Use **Python 3.11 or newer** (3.12 recommended). The demo has been checked on
Python 3.12 and 3.14. Open a terminal in this repository's directory.

### 1. Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of
`python` in the commands below; activation is optional.

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The project pins the official SDK to `mcp==1.26.0`, which provides the
`mcp.server.fastmcp.FastMCP` interface. It does not need the separate `fastmcp`
package or the MCP CLI extras. A `pydantic-settings` compatibility pin avoids a
settings warning in FastMCP 1.x; pip resolves the remaining transitive dependencies.

## Run

### Train the model

```bash
python train.py
```

### Run the MCP client

```bash
python client.py
```

**One terminal is enough.** The client launches `server.py` using the same Python
interpreter, initializes an MCP session, runs all five steps, and shuts down the
subprocess. Do not start a second server. Running `python server.py` directly
waits for MCP input; it is not an interactive terminal application.

### Try another flower

```bash
python client.py --features 6.7 3.0 5.2 2.3
```

Feature order is **sepal length, sepal width, petal length, petal width**, all in
centimeters. Both the CLI and server reject nonpositive or nonfinite values.
These checks enforce numeric validity, not whether a measurement is realistic
or within the training distribution.

## Sample terminal output

The default run produces output like the following. The long prediction JSON
inside the prompt is abbreviated here for readability; the actual client prints
the complete JSON. Last-digit probabilities can vary by numerical environment.

```text
$ python train.py
Trained: StandardScaler + LogisticRegression
Split: 120 train / 30 test (stratified, seed=42)
Test accuracy: 93.33%
Macro F1: 0.9333
Saved: model.joblib and metrics.json

$ python client.py
[1/5] MCP discovery
  Resources: model://metadata
  Tools: predict, get_model_metrics
  Prompts: analyze_prediction

[2/5] Read model://metadata
  Model: StandardScaler + LogisticRegression
  Features (cm): sepal_length, sepal_width, petal_length, petal_width
  Classes: setosa, versicolor, virginica

[3/5] Call predict
  Input: {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
  Prediction: setosa
  Probability: 98.08%
  Class probabilities: setosa=98.08%, versicolor=1.92%, virginica=0.00%

[4/5] Call get_model_metrics
  Test accuracy: 93.33% (30 test samples)
  Macro F1: 0.9333
  Confusion matrix (class order above): [[10, 0, 0], [0, 9, 1], [0, 1, 9]]

[5/5] Get analyze_prediction prompt
Explain this Iris classifier result to a beginner in 3 short sentences.
Prediction result (JSON): {...complete prediction result...}
Name the predicted species and its model probability.
Describe the four input measurements in centimeters; do not invent feature importance or causal explanations.
Use get_model_metrics to check holdout accuracy and test sample count.
Distinguish holdout accuracy from this prediction's probability; neither guarantees correctness for a new flower.

Done. Prompt rendered locally; no LLM was called.
```

Confusion matrix rows are true labels and columns are predicted labels, in the
reported class order. Accuracy is measured on just 30 held-out flowers; a model's
per-flower probability is a separate quantity and is not guaranteed to be
calibrated.

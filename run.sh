#!/bin/bash
# Get the directory of the script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Activate virtual environment
if [ -d "$DIR/.venv" ]; then
    source "$DIR/.venv/bin/activate"
else
    echo "Virtual environment not found. Creating one..."
    python3 -m venv "$DIR/.venv"
    source "$DIR/.venv/bin/activate"
    pip install -r "$DIR/requirements.txt"
fi

# Avoid Metal conflict between MLX and ONNXRuntime
export ONNX_PROVIDER=CPUExecutionProvider

# Run the script passed as argument, or default to bot.py
SCRIPT=${1:-bot.py}
python "$DIR/$SCRIPT"

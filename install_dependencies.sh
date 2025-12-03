#!/usr/bin/env bash
# Install system and Python dependencies plus MobileNetSSD model files.
# Run on Raspberry Pi with network access.

set -euo pipefail

echo "[1/4] Updating package list..."
sudo apt update

echo "[2/4] Installing system packages..."
sudo apt install -y \
  python3 python3-pip python3-venv python3-opencv \
  python3-rpi.gpio python3-numpy git curl

echo "[3/4] Creating virtual environment (~/pir-env)..."
python3 -m venv ~/pir-env
source ~/pir-env/bin/activate
pip install --upgrade pip
pip install opencv-python numpy gpiozero pigpio

echo "[4/4] Downloading MobileNetSSD model files..."
MODEL_DIR=~/models/mobilenetssd
mkdir -p "$MODEL_DIR"
curl -L -o "$MODEL_DIR/MobileNetSSD_deploy.prototxt" \
  https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/MobileNetSSD_deploy.prototxt
curl -L -o "$MODEL_DIR/MobileNetSSD_deploy.caffemodel" \
  https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel

echo "Done. Activate env with: source ~/pir-env/bin/activate"
echo "Run script: sudo ~/pir-env/bin/python pir_mobilenet_monitor.py \\"
echo "    --prototxt $MODEL_DIR/MobileNetSSD_deploy.prototxt \\"
echo "    --weights $MODEL_DIR/MobileNetSSD_deploy.caffemodel"

#!/bin/bash
# setup_ec2.sh
# Sets up an Ubuntu EC2 instance for Smart Campus Watch deployment.
#
# Usage:
#   chmod +x deploy/aws/setup_ec2.sh
#   ./deploy/aws/setup_ec2.sh

set -e

echo "🔧 Updating system packages..."
sudo apt-get update -y
sudo apt-get upgrade -y

echo "🔧 Installing system dependencies..."
sudo apt-get install -y \
    python3-pip python3-venv \
    libgl1-mesa-glx libglib2.0-0 \
    git unzip ffmpeg

echo "📦 Cloning repository..."
if [ ! -d "smart-campus-watch" ]; then
    git clone <YOUR_REPO_URL> smart-campus-watch
fi
cd smart-campus-watch

echo "🐍 Setting up Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "📦 Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "📁 Creating output directories..."
mkdir -p outputs/logs outputs/alerts outputs/clips models

echo "✅ Setup complete!"
echo "   Activate the environment with: source venv/bin/activate"
echo "   Run the dashboard with: streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0"
echo ""
echo "   ⚠️  Remember to open port 8501 in your EC2 security group to access the dashboard externally."

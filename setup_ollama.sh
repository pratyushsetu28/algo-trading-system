#!/bin/bash
# Setup Ollama with Mixtral 8x7B (best quality model for trading)

echo "================================================"
echo "Setting up Ollama with Mixtral 8x7B"
echo "================================================"
echo ""
echo "This will:"
echo "  1. Install Ollama (free, local AI)"
echo "  2. Download Mixtral 8x7B model (~26GB)"
echo "  3. Start Ollama service"
echo ""
echo "Note: Mixtral 8x7B needs ~24GB RAM for best results"
echo ""

# Check if Ollama is installed
if command -v ollama &> /dev/null; then
    echo "✓ Ollama is already installed"
else
    echo "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
    echo "✓ Ollama installed"
fi

# Start Ollama service in background
echo ""
echo "Starting Ollama service..."
ollama serve &> /dev/null &
sleep 2

# Check if running
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "✓ Ollama service is running"
else
    echo "Starting Ollama..."
    ollama serve &
    sleep 3
fi

# Pull the best model
echo ""
echo "Downloading Mixtral 8x7B model (this may take 10-30 minutes)..."
ollama pull mixtral:8x7b

echo ""
echo "================================================"
echo "Setup Complete!"
echo "================================================"
echo ""
echo "To start the trading dashboard:"
echo "  cd /Users/pratyush.kumar/algo_trading_system"
echo "  python3 manage.py runserver 8080"
echo ""
echo "Then open: http://localhost:8080"
echo ""

#!/bin/bash
# Quick startup script for BookMatch

echo "🚀 Starting BookMatch..."
echo ""

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "Installing streamlit..."
    pip install streamlit requests
fi

# Navigate to app directory
cd "$(dirname "$0")"

# Run streamlit
echo "Opening app at http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop"
echo ""

streamlit run main.py

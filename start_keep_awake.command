#!/bin/bash
# Double-click this in Finder (or run in Terminal) to keep the Mac awake while Streamlit runs.
# Plug into power for best results. Closed-lid sleep still stops the app unless you use clamshell + power.
cd "$(dirname "$0")"
echo "Starting AI Stock Investor (caffeinate keeps CPU awake while this runs)..."
echo "Open: http://127.0.0.1:8501"
exec caffeinate -dims streamlit run app.py --server.address 127.0.0.1 --server.port 8501

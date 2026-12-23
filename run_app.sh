#!/usr/bin/env bash
set -e

sudo apt-get update
sudo apt-get install -y fonts-nanum
rm -rf ~/.cache/matplotlib
python -m streamlit run app.py

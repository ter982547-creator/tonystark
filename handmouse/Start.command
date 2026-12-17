#!/bin/zsh
cd "${0:A:h}"
.venv/bin/python -u mouse.py 2>&1 | tee "$HOME/Library/Logs/HandMouse.log"

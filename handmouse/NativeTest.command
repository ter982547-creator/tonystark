#!/bin/zsh
cd "${0:A:h}"
.venv/bin/python test_native.py > "$HOME/Library/Logs/HandMouseTest.log" 2>&1

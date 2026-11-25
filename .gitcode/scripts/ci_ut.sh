#!/bin/bash
set -e # 命令执行失败时异常退出
pip config --user set global.index https://mirrors.huaweicloud.com/repository/pypi
pip config --user set global.index-url https://mirrors.huaweicloud.com/repository/pypi/simple
pip config --user set global.trusted-host mirrors.huaweicloud.com
python3 -m pip install -r requirements.txt
python3 -m pip install . --no-build-isolation
cd example
python3 engram_demo_v1.py

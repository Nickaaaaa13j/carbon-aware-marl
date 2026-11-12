"""設定の読み込みと共通ユーティリティ。"""
import os
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
# 別の拠点の組でデータを作るときは環境変数で保存先と設定ファイルを切り替える(既定は従来どおり)
#   SITES_CONFIG=config/sites_v2.yaml DATA_RAW=raw_v2 DATA_PROCESSED=processed_v2
RAW = ROOT / "data" / os.environ.get("DATA_RAW", "raw")
PROCESSED = ROOT / "data" / os.environ.get("DATA_PROCESSED", "processed")


def load_config(path=None):
    """環境変数 DATA_YEAR があれば year をその値で上書きする(例: 2024年のデータを取るとき)。"""
    with open(path or ROOT / os.environ.get("SITES_CONFIG", "config/sites.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("DATA_YEAR"):
        cfg["year"] = int(os.environ["DATA_YEAR"])
    return cfg


def hourly_index(year):
    """その年のUTC 1時間ステップの時刻列(平年8,760、閏年8,784)。"""
    return pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz="UTC")


def get_json(url, params, timeout=180, retries=4):
    """タイムアウトや一時的なエラーのときは待ってから再試行する(2, 4, 8秒)。"""
    import time
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError) as e:
            if i == retries - 1:
                raise
            print(f"  再試行 {i + 1}/{retries - 1}: {type(e).__name__}")
            time.sleep(2 ** (i + 1))

"""全データを取得して env を作る: python -m src.data.fetch_all"""
from . import build_env, fetch_eia, fetch_usgs, fetch_weather

if __name__ == "__main__":
    for m in (fetch_weather, fetch_usgs, fetch_eia, build_env):
        print(f"== {m.__name__}")
        m.main()

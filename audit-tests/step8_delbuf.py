import pytest,os
@pytest.fixture(autouse=True)
def _d():
    import server as s
    if os.environ.get("DEL"):
        try: os.remove(s.OUTER_MOMENTUM_FILE)
        except OSError: pass
    elif os.environ.get("SHOW"): print("buffer file before test:",s.OUTER_MOMENTUM_FILE.exists() and __import__("numpy").fromfile(s.OUTER_MOMENTUM_FILE,"f4")[:3])
    yield

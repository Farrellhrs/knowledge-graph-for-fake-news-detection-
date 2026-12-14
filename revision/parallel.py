"""Thread-pool map that stops promptly on Ctrl+C.

A plain `with ThreadPoolExecutor() as pool: pool.map(...)` keeps running every
queued task after Ctrl+C (the context manager waits for the whole queue), so an
interrupted stage would not actually stop. Here pending tasks are cancelled; only
the few requests already in flight finish (bounded by their HTTP timeouts).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm


def threaded_map(fn, items, workers, desc=None, ordered=True):
    pool = ThreadPoolExecutor(workers)
    futures = [pool.submit(fn, x) for x in items]
    try:
        for f in tqdm(futures if ordered else as_completed(futures), total=len(futures), desc=desc):
            yield f.result()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)

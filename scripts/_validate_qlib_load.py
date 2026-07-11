import time
import sys

def main():
    from evoalpha.data.qlib_adapter import check_qlib_available, DataConfig, load_splits

    ok, msg = check_qlib_available("~/.qlib/qlib_data/cn_data")
    print("check_qlib_available:", ok, msg)
    if not ok:
        sys.exit(1)

    import qlib
    from qlib.config import C
    C["kernels"] = 1

    t0 = time.time()
    cfg = DataConfig(horizon=1)
    splits = load_splits(cfg, use_cache=True)
    for name in ("train", "valid", "test"):
        p = getattr(splits, name)
        T, N, F = p.X.shape
        print(f"{name}: T={T}, N={N}, F={F}, y={p.y.shape}, dates={p.dates.min()}..{p.dates.max()}")
    print(f"load_splits OK in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

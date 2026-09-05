import pandas as pd


def merge_rank():
    cases = ["case39", "case39s", "case68", "case68s"]
    for case in cases:
        df1 = pd.read_csv(f"{case}-bus_rank.txt")
        df2 = pd.read_csv(f"{case}-bus_rank-linear.txt")
        df1.columns = ["bus_sim", "F_sim"]
        df2.columns = ["bus_lin", "F_lin"]
        df = pd.concat([df1, df2], axis=1)
        df.to_csv(f"{case}-rank.txt", index=False, float_format="{:.4e}".format)


if __name__ == "__main__":
    merge_rank()

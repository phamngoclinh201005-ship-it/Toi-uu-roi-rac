import pandas as pd


def load_distance_matrix(path="data/matrixkc.csv"):
    """Đọc ma trận khoảng cách (km). File dùng dấu phẩy thập phân."""
    df = pd.read_csv(path, index_col=0, decimal=",")
    names = list(df.index)          # v1..v19
    c = df.to_numpy(dtype=float)    # c[i][j]: từ i đến j
    return names, c


def load_time_matrix(path="data/matrixtime.csv"):
    """Đọc ma trận thời gian di chuyển (phút), dấu chấm thập phân."""
    df = pd.read_csv(path, index_col=0)
    return list(df.index), df.to_numpy(dtype=float)


def load_museums(path="data/museums.csv"):
    """Thông tin từng bảo tàng: tên, thời gian tham quan (phút), điểm hấp dẫn."""
    return pd.read_csv(path)

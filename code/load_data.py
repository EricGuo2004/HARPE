import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import h5py
import random
import warnings
import sys
from pathlib import Path
warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))
from dataset_generic import resolve_dataset_mat_path, load_mat_views_labels

# 需要h5py读取
ALL_data = dict(
    Caltech101_7 = {1: 'Caltech101_7', 'N': 1400, 'K': 7, 'V': 5, 'n_input': [1984, 512, 928, 254, 40]},
    HandWritten = {1: 'HandWritten', 'N': 2000, 'K': 10, 'V': 6, 'n_input': [216, 76, 64, 6, 240, 47]},
    YouTubeFace10_4Views = {1: 'YouTubeFace10_4Views', 'N': 38654, 'K': 10, 'V':4, 'n_input': [944,576,512,640]},
    EMNIST_digits_4Views = {1: 'EMNIST_digits_4Views', 'N': 280000, 'K': 10, 'V': 4, 'n_input': [944,576,512,640]},
    Animal = {1: "animal", "N": 10158, "K": 50, "V": 2, "n_input": [4096, 4096]},
    Leaves100 = {1: "100leaves", "N": 1600, "K": 100, "V": 3, "n_input": [64, 64, 64]},
    ALOI_100 = {1: "ALOI_100_7", "N": 10800, "K": 100, "V": 4, "n_input": [77, 13, 64, 125]},
    Reuters_21578 = {1: "Reuters_21578", "N": 1500, "K": 6, "V": 5, "n_input": [21531, 24892, 34251, 15506, 11547]},
    Digit4k = {1: "Digit4k", "N": 4000, "K": 4, "V": 2, "n_input": [30, 30]},
    Sources3 = {1: "3sources", "N": 169, "K": 6, "V": 3, "n_input": [3068, 3631, 3560]},
    HDigit = {1: "Hdigit", "N": 10000, "K": 10, "V": 2, "n_input": [784, 256]},
    Mfeat = {1: "Mfeat", "N": 2000, "K": 10, "V": 6, "n_input": [216, 76, 64, 6, 240, 47]},
    ORL = {1: "ORL", "N": 400, "K": 40, "V": 3, "n_input": [4096, 3304, 6750]},
    PIE_face_10 = {1: "PIE_face_10", "N": 680, "K": 68, "V": 3, "n_input": [484, 256, 279]},
    UCI_Digit6 = {1: "UCI_Digit6", "N": 2000, "K": 10, "V": 6, "n_input": [216, 76, 64, 240, 47, 6]},
)

# 与 imvc_new/Dataset 中六个 .mat 一致，编号 0–5 供 test.py / main.py --i_d 使用
IMVC_NEW_DATASET_ORDER = (
    "Animal",
    "Leaves100",
    "ALOI_100",
    "Reuters_21578",
    "Digit4k",
    "Sources3",
)

ALL_data.update({
    "Animal": {1: "animal", "N": 10158, "K": 50, "V": 2, "n_input": [4096, 4096]},
    "Leaves100": {1: "100leaves", "N": 1600, "K": 100, "V": 3, "n_input": [64, 64, 64]},
    "ALOI_100": {1: "ALOI_100_7", "N": 10800, "K": 100, "V": 4, "n_input": [77, 13, 64, 125]},
    "Reuters_21578": {1: "Reuters_21578", "N": 1500, "K": 6, "V": 5, "n_input": [21531, 24892, 34251, 15506, 11547]},
    "Digit4k": {1: "Digit4k", "N": 4000, "K": 4, "V": 2, "n_input": [30, 30]},
    "Sources3": {1: "3sources", "N": 169, "K": 6, "V": 3, "n_input": [3068, 3631, 3560]},
    "News20": {1: "20newsgroups", "N": 500, "K": 5, "V": 3, "n_input": [2000, 2000, 2000]},
    "ACM3025": {1: "ACM3025", "N": 3025, "K": 3, "V": 1, "n_input": [1870]},
    "AWA": {1: "AWA_73", "N": 10158, "K": 50, "V": 7, "n_input": [2688, 2000, 2000, 2000, 2000, 4096, 4096]},
    "BBC": {1: "BBC", "N": 685, "K": 5, "V": 4, "n_input": [4659, 4633, 4665, 4684]},
    "BBCSport": {1: "bbcsport", "N": 544, "K": 5, "V": 2, "n_input": [3183, 3203]},
    "BBCSport_2View1": {1: "bbcsport_2view1", "N": 544, "K": 5, "V": 2, "n_input": [3183, 3203]},
    "Caltech101_20": {1: "Caltech101-20", "N": 2386, "K": 20, "V": 6, "n_input": [48, 40, 254, 1984, 512, 928]},
    "Caltech101_7_6Views": {1: "Caltech101-7", "N": 1474, "K": 7, "V": 6, "n_input": [48, 40, 254, 1984, 512, 928]},
    "CiteSeer": {1: "CiteSeer", "N": 0, "K": 0, "V": 0, "n_input": []},
    "COIL100": {1: "COIL100", "N": 7200, "K": 100, "V": 1, "n_input": [1024]},
    "COIL20": {1: "COIL20", "N": 1440, "K": 20, "V": 3, "n_input": [1024, 3304, 6750]},
    "CUB_GoogLeNet_Doc2Vec_C10": {1: "cub_googlenet_doc2vec_c10", "N": 600, "K": 10, "V": 2, "n_input": [1024, 300]},
    "EMNIST_digits_4Views": {1: "EMNIST_digits_4Views_v73", "N": 280000, "K": 10, "V": 4, "n_input": [944, 576, 512, 640]},
    "ESP_Game": {1: "esp_game", "N": 11032, "K": 7, "V": 2, "n_input": [100, 100]},
    "Flower17": {1: "flower17", "N": 1360, "K": 17, "V": 7, "n_input": [1360, 1360, 1360, 1360, 1360, 1360, 1360]},
    "Food_101": {1: "Food-101", "N": 86796, "K": 101, "V": 3, "n_input": [768, 512, 512]},
    "HandWritten": {1: "handwritten1031_v73", "N": 2000, "K": 10, "V": 6, "n_input": [240, 76, 216, 47, 64, 6]},
    "HDigit": {1: "Hdigit", "N": 10000, "K": 10, "V": 2, "n_input": [784, 256]},
    "LandUse_21": {1: "LandUse_21_v73", "N": 2100, "K": 21, "V": 3, "n_input": [20, 59, 40]},
    "Mfeat": {1: "Mfeat", "N": 2000, "K": 10, "V": 6, "n_input": [216, 76, 64, 6, 240, 47]},
    "MNIST_3Views": {1: "MNIST", "N": 10000, "K": 10, "V": 3, "n_input": [30, 9, 30]},
    "MSRC_v6": {1: "MSRC-v6", "N": 210, "K": 7, "V": 6, "n_input": [1302, 48, 512, 100, 256, 210]},
    "MSRC": {1: "MSRC", "N": 210, "K": 7, "V": 5, "n_input": [24, 576, 512, 256, 254]},
    "MSRC_v1": {1: "MSRC_v1", "N": 210, "K": 7, "V": 5, "n_input": [24, 576, 512, 256, 254]},
    "NUS_WIDE": {1: "NUS_WIDE", "N": 2000, "K": 31, "V": 5, "n_input": [65, 226, 145, 74, 129]},
    "ORL": {1: "ORL", "N": 400, "K": 40, "V": 3, "n_input": [4096, 3304, 6750]},
    "PIE_face_10": {1: "PIE_face_10", "N": 680, "K": 68, "V": 3, "n_input": [484, 256, 279]},
    "Prokaryotic": {1: "prokaryotic", "N": 551, "K": 4, "V": 1, "n_input": [438]},
    "Reuters": {1: "Reuters", "N": 0, "K": 0, "V": 0, "n_input": []},
    "Scene_15": {1: "Scene_15_v73", "N": 4485, "K": 15, "V": 3, "n_input": [20, 59, 40]},
    "ThreeRing": {1: "ThreeRing", "N": 300, "K": 3, "V": 2, "n_input": [2, 2]},
    "TwoMoon": {1: "TwoMoon", "N": 200, "K": 2, "V": 2, "n_input": [2, 2]},
    "UCI_Digit6": {1: "UCI_Digit6", "N": 2000, "K": 10, "V": 6, "n_input": [216, 76, 64, 240, 47, 6]},
    "USPS": {1: "USPS", "N": 9298, "K": 10, "V": 1, "n_input": [256]},
    "VGGFace2_50": {1: "VGGFace2-50", "N": 34027, "K": 50, "V": 4, "n_input": [944, 576, 512, 640]},
    "WebKB": {1: "WebKB", "N": 203, "K": 4, "V": 3, "n_input": [1703, 230, 230]},
    "WikipediaArticles": {1: "WikipediaArticles", "N": 693, "K": 10, "V": 2, "n_input": [128, 10]},
    "Yale": {1: "yale", "N": 165, "K": 15, "V": 3, "n_input": [4096, 3304, 6750]},
    "YaleB": {1: "YaleB", "N": 650, "K": 10, "V": 3, "n_input": [2500, 3304, 6750]},
    "Youtube": {1: "Youtube", "N": 2000, "K": 10, "V": 6, "n_input": [2000, 1024, 64, 512, 64, 647]},
    "YouTubeFace10_4Views": {1: "YTF10_4", "N": 38654, "K": 10, "V": 4, "n_input": [944, 576, 512, 640]},
})

IMVC_NEW_DATASET_ORDER = tuple(ALL_data.keys())

path = './Dataset/'


def get_mask(view_num, alldata_len, missing_rate):
    '''生成缺失矩阵：
    view_num为视图数
    alldata_len为数据长度
    missing_rate为缺失率
    return 缺失矩阵 alldata_len*view_num大小的0和1矩阵
    '''
    missindex = np.ones((alldata_len, view_num))
    b=((10 - 10*missing_rate)/10) * alldata_len
    miss_begin = int(b)  # 缺失开始的索引
    for i in range(miss_begin, alldata_len):
        missdata = np.random.randint(0, high=view_num,
                                     size=view_num - 1)
        missindex[i, missdata] = 0

    return missindex


def Form_Incomplete_Data(missrate=0.5, X = [], Y = []):
    np.random.seed(1)
    size = len(Y[0])
    view_num = len(X)
    index = [i for i in range(size)]
    np.random.shuffle(index)
    for v in range(view_num):
        X[v] = X[v][index]
        Y[v] = Y[v][index]

    ##########################获取缺失矩阵###########################################
    missindex = get_mask(view_num, size, missrate)

    index_complete = []
    index_partial = []
    for i in range(view_num):
        index_complete.append([])
        index_partial.append([])
    for i in range(missindex.shape[0]):
        for j in range(view_num):
            if missindex[i, j] == 1:
                index_complete[j].append(i)
            else:
                index_partial[j].append(i)

    filled_index_com = []
    for i in range(view_num):
        filled_index_com.append([])
    max_len = 0
    for v in range(view_num):
        if max_len < len(index_complete[v]):
            max_len = len(index_complete[v])
    for v in range(view_num):
        if len(index_complete[v]) < max_len:
            diff_len = max_len - len(index_complete[v])
            diff_value = random.sample(index_complete[v], diff_len)
            filled_index_com[v] = index_complete[v] + diff_value
        elif len(index_complete[v]) == max_len:
            filled_index_com[v] = index_complete[v]

    filled_X_complete = []
    filled_Y_complete = []
    for i in range(view_num):
        filled_X_complete.append([])
        filled_Y_complete.append([])
        filled_X_complete[i] = X[i][filled_index_com[i]]
        filled_Y_complete[i] = Y[i][filled_index_com[i]]
    for v in range(view_num):
        X[v] = torch.from_numpy(X[v])
        filled_X_complete[v] = torch.from_numpy(filled_X_complete[v])

    return X, Y, missindex, filled_X_complete, filled_Y_complete, index_complete, index_partial


def load_data(dataset, missrate):
    mat_path = resolve_dataset_mat_path(dataset[1], search_dirs=[ROOT_DIR / "Dataset", ROOT_DIR / "_tmp_mvdata", Path(path)])
    X, Label = load_mat_views_labels(mat_path)
    Y = [Label for _ in range(len(X))]
    X, Y, missindex, X_com, Y_com, index_com, index_incom = Form_Incomplete_Data(missrate=missrate, X=X, Y=Y)

    return X, Y, missindex, X_com, Y_com, index_com, index_incom




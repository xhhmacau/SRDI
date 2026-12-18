# Running the model

This repository implements [Shift-Resilient Diffusive Imputation for Variable Subset Forecasting](https://doi.org/10.1145/3774904.3792511) (SRDI, WWW 2026) 

## Requirements

The code uses Python, PyTorch, and NumPy. We tested it with Python 3.13 and PyTorch 2.8.0 on Linux with CUDA 12.8. 

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r requirements.txt
```

## Data Preparation

### Multivariate time series datasets

Download Solar and Traffic datasets from https://github.com/laiguokun/multivariate-time-series-data. Uncompress them and move them to the data folder.

Download the METR-LA dataset from [Google Drive](https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) or [Baidu Yun](https://pan.baidu.com/s/14Yy9isAIZYdU__OYEQGa_g) provided by [Li et al.](https://github.com/liyaguang/DCRNN.git). Move them into the data folder. (Optinally - download the adjacency matrix for META-LA from [here](https://github.com/nnzhan/MTGNN/blob/master/data/sensor_graph/adj_mx.pkl) and put it as ./data/sensor_graph/adj_mx.pkl , as shown below):

```
wget https://github.com/nnzhan/MTGNN/blob/master/data/sensor_graph/adj_mx.pkl
mkdir data/sensor_graph
mv adj_mx.pkl data/sensor_graph/
```



Download the ECG5000 dataset from [time series classification](http://www.timeseriesclassification.com/description.php?Dataset=ECG5000).

```
# Create data directories
mkdir -p data/{METR-LA,SOLAR,TRAFFIC,ECG}

# for any dataset, run the following command
python generate_training_data.py --ds_name {0} --output_dir data/{1} --dataset_filename data/{2}
```



Here
{0} is for the dataset: metr-la, solar, traffic, ECG
{1} is the directory where to save the train, valid, test splits. These are created from the first command
{2} the raw data filename (the downloaded file), such as - ECG_data.csv, metr-la.hd5, solar.txt, traffic.txt

## Training

Use `run.py` to train and evaluate SRDI on ECG5000. The following example uses MTGNN as the backbone.

```bash
python3 run.py --backbone MTGNN
```

We also provide four example Bash scripts, one for each backbone.

| Backbone | Command |
| --- | --- |
| MTGNN | `bash scripts/ECG5000/MTGNN.sh` |
| ASTGCN | `bash scripts/ECG5000/ASTGCN.sh` |
| MSTGCN | `bash scripts/ECG5000/MSTGCN.sh` |
| T-GCN | `bash scripts/ECG5000/TGCN.sh` |

Each script contains the full configuration for one run with seed 101. To select a GPU, set `CUDA_VISIBLE_DEVICES` before the command.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/ECG5000/MTGNN.sh
```

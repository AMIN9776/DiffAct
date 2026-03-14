# [DiffAct](https://finspire13.github.io/DiffAct-Project-Page/)

Code for [Diffusion Action Segmentation](https://arxiv.org/abs/2303.17959) (ICCV 2023).



## Setup

* Recommended Environment: Python 3.9.2, Cuda 11.4, PyTorch 1.10.0
* Install dependencies: `pip3 install -r requirements.txt`

## Data

* Download features of 50salads, GTEA and Breakfast provided by [MS-TCN]() and [ASFormer](https://github.com/ChinaYi/ASFormer): [[Link1]](https://mega.nz/#!O6wXlSTS!wcEoDT4Ctq5HRq_hV-aWeVF1_JB3cacQBQqOLjCIbc8) [[Link2]](https://zenodo.org/record/3625992#.Xiv9jGhKhPY)
* Unzip the data, rename it to "datasets" and put into the current directory
```
DiffAct/
├── datasets
│   ├── 50salads
│   │   ├── features
│   │   ├── groundTruth
│   │   ├── mapping.txt
│   │   └── splits
│   ├── breakfast
│   │   ├── features
│   │   ├── groundTruth
│   │   ├── mapping.txt
│   │   └── splits
│   └── gtea
│       ├── features
│       ├── groundTruth
│       ├── mapping.txt
│       └── splits
├── main.py
├── model.py
└── ...
```

## Run

* Generate config files by `python3 default_configs.py`
* Simply run `python3 main.py --config configs/some_config.json --device gpu_id`
* Trained models and logs will be saved in the `result` folder

## Embryo phase 1 (time-only action segmentation)

Phase 1 uses **only the time sequence** (no visual features) to predict embryo stage sequences. Diffusion and evaluation are applied **only on valid frames** (after the last "starting" and before the first "ending" frame).

**Data:** Expects embryo data under a root directory with:
* `monotone_TLIs/<patient>_monotone.csv` — frame_number, time (hours), class, and 18 monotonic one-hot columns
* `splits/training_set.json` and `splits/validation_set.json` — patient ID lists

**Config:** Edit `configs/embryo_time_only.json` and set `root_data_dir` to your embryo data root.

**Run:**
```bash
python main_embryo.py --config configs/embryo_time_only.json --device 0
```
Checkpoints and TensorBoard logs go to `result_embryo/embryo_time_only/`. Predictions are written to `result_embryo/embryo_time_only/prediction/`.

## Trained Models 

* We provide some trained models in the `trained_models` folder

## Citation

```
@inproceedings{liu2023diffusion,
  title={Diffusion Action Segmentation},
  author={Liu, Daochang and Li, Qiyue and Dinh, Anh-Dung and Jiang, Tingting and Shah, Mubarak and Xu, Chang},
  booktitle={International Conference on Computer Vision (ICCV)},
  year={2023}
}
```

## License
MIT

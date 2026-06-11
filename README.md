# Dependencies

Install safetensors, pandas, and scikit-learn with pip.

```sh
pip install safetensors pandas scikit-learn
```

Download the target and suspect models from [HuggingFace](https://huggingface.co/SprintML/tml26_task2/tree/main).

Download CIFAR-100 python version from https://www.cs.toronto.edu/~kriz/cifar.html
and extract it.

# Configuration
In [knockoff.py](./knockoff.py), change the `checkpoint_path` variable
to the path to your target model checkpoint.

In [knockoff.py](./knockoff.py), change the `data_root` variable
to the path of the directory that contains the cifar-100-python directory.

In [knockoff.py](./knockoff.py), replace
`/home/atml_team045/tml26_task2/suspect_models` with the path to your suspect model checkpoints.

In [knockoff.py](./knockoff.py), replace
`/home/atml_team045/tml26_task2/progress.txt` with a suitable path to a progress indicator
file in an existing directory.


In [submission.py](./submission.py), set `API_KEY` to your API key
and `FILE_PATH` to the directory in which [knockoff.py](./knockoff.py) will be executed.

# Detection

Run

```sh
python knockoff.py
```

To submit the csv file, run

```sh
python submission.py
```
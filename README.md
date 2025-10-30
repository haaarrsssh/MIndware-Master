## MindWare

An efficient end-to-end AutoML system for tabular machine learning. MindWare automates feature engineering, model selection, hyperparameter optimization, and ensembling with practical defaults and scalable search strategies.

– Python >= 3.6 (3.7 recommended) • MIT License • `pip install mindware`

### Features
- **End-to-end automation**: feature engineering, model selection, HPO, and ensemble building.
- **Search space decomposition**: accelerates optimization on large spaces.
- **Ensembling strategies**: ensemble selection, stacking, blending, bagging.
- **Meta-learning and transfer**: warm-starting and knowledge reuse.
- **Flexible evaluators**: holdout and cross-validation; custom metrics supported.
- **Simple API and CLI**: quick start with a few lines of code or a single command.

### Installation
Use a fresh environment (recommended: conda):

```bash
conda create -n mindware python=3.7 -y
conda activate mindware
pip install --upgrade pip setuptools

# Install from PyPI
pip install mindware

# Or install from source
git clone https://github.com/thomas-young-2013/mindware.git
cd mindware
cat requirements/main.txt | xargs -n 1 -L 1 pip install
python setup.py install
```

Troubleshooting and advanced setup (e.g., `pyrfr`, macOS OpenMP) are covered in the docs:
- English: `docs/en/installation/installation_guide.md`

### Quick Start (Python API)

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from mindware.utils.data_manager import DataManager
from mindware.estimators import Classifier

# Prepare data
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=1, stratify=y
)

# Wrap data
dm = DataManager(X_train, y_train)
train_data = dm.get_data_node(X_train, y_train)
test_data = dm.get_data_node(X_test, y_test)

# Run AutoML
clf = Classifier(
    time_limit=60,                 # time budget in seconds
    output_dir='./outputs',
    ensemble_method='ensemble_selection',
    evaluation='holdout',
    metric='acc',
    n_jobs=1
)
clf.fit(train_data)
pred = clf.predict(test_data)
print('Accuracy:', accuracy_score(test_data.data[1], pred))
```

### Command Line Interface
After installation, a `mindware` CLI is available. The default command runs a small demo on Iris:

```bash
mindware
```

### Examples
Browse runnable scripts in `examples/` for common workflows:
- `examples/ci_examples/example_cv.py` – cross-validation
- `examples/ci_examples/example_stacking.py` – stacking ensemble
- `examples/ci_examples/example_blending.py` – blending ensemble
- `examples/rgs_exp.py`, `examples/cls_exp.py` – regression/classification experiments

### Documentation
- English docs live inside `docs/en/` (quick start, installation, examples). Build with Sphinx if needed (`docs/en/Makefile`).

### Contributing
Contributions are welcome. See `CONTRIBUTING.md`. Please open issues for bugs, questions, or feature requests.

### Project Owner
Harsh Tyagi

### License
This project is licensed under the MIT License. See `LICENSE`.

### Citation
If you use MindWare in your research, please cite the project. A BibTeX entry will be provided in the docs.



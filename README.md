*This project has been created as part of the 42 curriculum by bkaras-g.*

# Machine Learning Piscine

## Description

Linear regression built from scratch with NumPy, following the 42 Machine Learning Bootcamp. No machine learning library is used: predictions, loss functions, gradients and gradient descent are all written by hand, first with loops, then with vectorised operations.

| Module | Topic | Contents |
|---|---|---|
| `m00` | Stepping into machine learning | `Matrix` class (in progress), predictions, plots, loss function (iterative and vectorised), other metrics |
| `m01` | Univariate linear regression | Gradient (iterative and vectorised), gradient descent, `MyLinearRegression` class, z-score and min-max normalisation |
| `m02` | Multivariate linear regression | The same steps with several features, up to a multivariate `MyLinearRegression` class |

**Status:** work in progress. `m00/ex01` is not done, `m01/ex04` (a plot of the loss function) is unfinished and stops with an error, and `m02` goes up to exercise 06.

## Instructions

You need Python 3 with NumPy, pandas and Matplotlib.

```bash
git clone https://github.com/Komorebi-32/Machine-Learning-Piscine.git
cd Machine-Learning-Piscine
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib
```

Most exercises have a `test.py`. Run it from the folder of the exercise, because the modules import each other with relative paths:

```bash
cd m01/ex03
python3 test.py
```

`m02/ex06` trains a model on the price of spacecraft (`spacecraft_data.csv`) and plots the predictions:

```bash
cd m02/ex06
python3 multivariate_linear_model.py
```

## Resources

- [Machine Learning Specialization, Andrew Ng](https://www.coursera.org/specializations/machine-learning-introduction)
- [NumPy: broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [Gradient descent](https://en.wikipedia.org/wiki/Gradient_descent)
- Subjects (PDF): [module 00](m00/module05.pdf), [module 01](m01/module06.pdf), [module 02](m02/module07.pdf)

### How AI was used

This README was drafted with Claude (Anthropic) from the source code and the subject.

<!-- TODO (bkaras-g): the 42 subject asks how AI was used, for which tasks and which parts. Complete this section before merging. -->
